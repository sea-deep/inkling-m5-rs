use crate::api_types::{
    ApiError, anthropic_to_openai, apply_repetition_guard, apply_structured_constraints,
    calibrate_temperature, extract_tool_names, filter_tools_by_choice, normalize_openai_messages,
    parse_stop_sequences, responses_to_openai, strip_json_fences,
};
use crate::parser::{
    OutputParser, ParseEvent, ParsedToolCall, ParsedToolFunction, RepeatLoopGuard,
};
use crate::telemetry::take_snapshot;
use crate::worker::{WorkerClient, WorkerEvent, WorkerRequest};
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tower_http::cors::CorsLayer;
use uuid::Uuid;

#[derive(Clone)]
pub struct AppState {
    pub worker: Arc<WorkerClient>,
    pub model_id: String,
    pub default_effort: String,
    pub repeat_guard: bool,
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn err_resp(err: ApiError) -> Response {
    let status = StatusCode::from_u16(err.status).unwrap_or(StatusCode::BAD_REQUEST);
    (
        status,
        Json(json!({
            "error": {
                "message": err.message,
                "type": err.etype,
            }
        })),
    )
        .into_response()
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses_endpoint))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

async fn health(State(st): State<AppState>) -> Json<Value> {
    let snap = take_snapshot();
    Json(json!({
        "status": "ok",
        "engine": "inkling-m5-rs",
        "model": st.model_id,
        "mpp": st.worker.ready.mpp,
        "kv_mode": st.worker.ready.kv_mode,
        "active_gb": st.worker.ready.active_gb,
        "thermal_state": snap.thermal_label,
        "swap_used_mb": snap.swap_used_mb,
        "memory_pressure": snap.memory_pressure,
    }))
}

fn parse_model_context_override(model: Option<&str>) -> Option<usize> {
    let m = model?.trim().to_lowercase();
    for (suffix, ctx) in [
        ("-16k", 16384),
        ("-32k", 32768),
        ("-64k", 65536),
        ("-128k", 131072),
        ("-256k", 262144),
    ] {
        if m.ends_with(suffix) {
            return Some(ctx);
        }
    }
    None
}

async fn list_models(State(st): State<AppState>) -> Json<Value> {
    let ts = unix_ts();
    let ids = [
        st.model_id.clone(),
        format!("{}-16k", st.model_id),
        format!("{}-32k", st.model_id),
        format!("{}-64k", st.model_id),
        format!("{}-128k", st.model_id),
    ];
    let data: Vec<Value> = ids
        .into_iter()
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "created": ts,
                "owned_by": "inkling-m5-rs"
            })
        })
        .collect();
    Json(json!({
        "object": "list",
        "data": data
    }))
}

struct PreparedJob {
    req: WorkerRequest,
    tool_names: HashSet<String>,
    stops: Vec<String>,
    json_mode: bool,
    stream: bool,
    include_usage: bool,
}

fn prepare_openai_job(st: &AppState, oai: &Map<String, Value>) -> Result<PreparedJob, ApiError> {
    let raw_msgs = oai
        .get("messages")
        .ok_or_else(|| ApiError::bad_request("messages is required"))?;
    let mut messages = normalize_openai_messages(raw_msgs)?;
    if st.repeat_guard {
        apply_repetition_guard(&mut messages);
    }
    let raw_tools = oai.get("tools").and_then(|v| v.as_array()).cloned();
    let tools = filter_tools_by_choice(raw_tools, oai.get("tool_choice"));
    let json_mode = apply_structured_constraints(oai, &mut messages, tools.as_deref());
    let tool_names = extract_tool_names(tools.as_deref());
    let stops = parse_stop_sequences(oai);

    let effort = oai
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_lowercase())
        .unwrap_or_else(|| st.default_effort.clone());

    let max_tokens = oai
        .get("max_completion_tokens")
        .or_else(|| oai.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(4096) as usize;

    let raw_temp = oai
        .get("temperature")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let temp = calibrate_temperature(raw_temp, tools.is_some() || json_mode);
    let top_p = oai.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0);
    let top_k = oai.get("top_k").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let cache_prompt = oai
        .get("cache_prompt")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let strict_context = oai
        .get("strict_context")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let stream = oai.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = oai
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let context_limit = parse_model_context_override(oai.get("model").and_then(|v| v.as_str()));
    let max_thinking_tokens = oai
        .get("max_thinking_tokens")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);

    Ok(PreparedJob {
        req: WorkerRequest {
            id: Uuid::new_v4().simple().to_string(),
            messages,
            tools,
            reasoning_effort: Some(effort),
            context_limit,
            max_thinking_tokens,
            max_tokens,
            temperature: temp,
            top_p,
            top_k,
            cache_prompt,
            strict_context,
        },
        tool_names,
        stops,
        json_mode,
        stream,
        include_usage,
    })
}

struct StopMatcher {
    stops: Vec<String>,
    max_hold: usize,
    pending: String,
    pub triggered: bool,
}

impl StopMatcher {
    fn new(stops: Vec<String>) -> Self {
        let max_hold = stops
            .iter()
            .map(|s| s.len())
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        Self {
            stops,
            max_hold,
            pending: String::new(),
            triggered: false,
        }
    }

    fn push(&mut self, piece: &str) -> String {
        if self.triggered || piece.is_empty() {
            return String::new();
        }
        if self.stops.is_empty() {
            return piece.to_string();
        }
        self.pending.push_str(piece);
        let mut earliest: Option<usize> = None;
        for s in &self.stops {
            if let Some(pos) = self.pending.find(s) {
                earliest = Some(match earliest {
                    Some(cur) => cur.min(pos),
                    None => pos,
                });
            }
        }
        if let Some(cut) = earliest {
            self.triggered = true;
            let emit = self.pending[..cut].to_string();
            self.pending.clear();
            return emit;
        }
        if self.pending.len() <= self.max_hold {
            return String::new();
        }
        let mut split = self.pending.len() - self.max_hold;
        while split > 0 && !self.pending.is_char_boundary(split) {
            split -= 1;
        }
        if split == 0 {
            return String::new();
        }
        let emit = self.pending[..split].to_string();
        self.pending.drain(..split);
        emit
    }

    fn flush(&mut self) -> String {
        if self.triggered {
            self.pending.clear();
            return String::new();
        }
        std::mem::take(&mut self.pending)
    }
}

struct CollectedOutput {
    reasoning: String,
    content: String,
    tool_calls: Vec<(String, String, String)>,
    finish_reason: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: usize,
}

async fn collect_worker_output(
    worker: &WorkerClient,
    req: WorkerRequest,
    tool_names: HashSet<String>,
    stops: Vec<String>,
    json_mode: bool,
) -> Result<CollectedOutput, ApiError> {
    let ws = worker.submit(req).await.map_err(|e| ApiError {
        status: 500,
        message: e.to_string(),
        etype: "server_error".to_string(),
    })?;
    let rid = ws.rid;
    let mut rx = ws.rx;
    let _permit = ws._permit;
    let mut parser = OutputParser::new(worker.ready.special_ids.clone(), tool_names);
    let mut stop_matcher = StopMatcher::new(stops);
    let mut loop_guard = RepeatLoopGuard::new();
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut finish = "stop".to_string();
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut cached_tokens = 0usize;

    while let Some(ev) = rx.recv().await {
        match ev {
            WorkerEvent::Meta {
                prompt_tokens: pt,
                cached_tokens: cached,
                ..
            } => {
                prompt_tokens = pt;
                cached_tokens = cached;
            }
            WorkerEvent::Tokenized { .. } => {}
            WorkerEvent::Tokens(pairs) => {
                for (tid, piece) in pairs {
                    completion_tokens += 1;
                    for pe in parser.feed(tid, &piece) {
                        match pe {
                            ParseEvent::Reasoning(s) => {
                                if loop_guard.push(&s) {
                                    break;
                                }
                                reasoning.push_str(&s);
                            }
                            ParseEvent::Content(s) => {
                                if loop_guard.push(&s) {
                                    break;
                                }
                                let safe = stop_matcher.push(&s);
                                content.push_str(&safe);
                                if stop_matcher.triggered {
                                    break;
                                }
                            }
                            ParseEvent::Tool(id, name, args) => {
                                tool_calls.push((id, name, args));
                            }
                        }
                    }
                    if parser.done || stop_matcher.triggered || loop_guard.tripped {
                        worker.cancel(&rid).await;
                        if parser.finish_reason == "tool_calls" {
                            finish = "tool_calls".to_string();
                        }
                        content.push_str(&stop_matcher.flush());
                        if json_mode {
                            content = strip_json_fences(&content);
                        }
                        return Ok(CollectedOutput {
                            reasoning,
                            content,
                            tool_calls,
                            finish_reason: finish,
                            prompt_tokens,
                            completion_tokens,
                            cached_tokens,
                        });
                    }
                }
            }
            WorkerEvent::Done {
                finish_reason,
                prompt_tokens: pt,
                completion_tokens: ct,
                cached_tokens: cached,
                ..
            } => {
                prompt_tokens = pt;
                completion_tokens = ct;
                cached_tokens = cached;
                finish = if parser.finish_reason == "tool_calls" {
                    "tool_calls".to_string()
                } else {
                    finish_reason
                };
                break;
            }
            WorkerEvent::Error { status, message } => {
                return Err(ApiError {
                    status,
                    message,
                    etype: "server_error".to_string(),
                });
            }
        }
    }
    content.push_str(&stop_matcher.flush());
    if json_mode {
        content = strip_json_fences(&content);
    }
    Ok(CollectedOutput {
        reasoning,
        content,
        tool_calls,
        finish_reason: finish,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
    })
}

async fn chat_completions(
    State(st): State<AppState>,
    Json(body): Json<Value>,
) -> Response {
    let Some(obj) = body.as_object() else {
        return err_resp(ApiError::bad_request("request body must be JSON object"));
    };
    let job = match prepare_openai_job(&st, obj) {
        Ok(j) => j,
        Err(e) => return err_resp(e),
    };
    run_openai_chat(st, job).await
}

async fn run_openai_chat(st: AppState, job: PreparedJob) -> Response {
    let model_id = st.model_id.clone();

    if !job.stream {
        let out = match collect_worker_output(
            &st.worker,
            job.req,
            job.tool_names,
            job.stops,
            job.json_mode,
        )
        .await
        {
            Ok(o) => o,
            Err(e) => return err_resp(e),
        };
        let tool_calls: Vec<ParsedToolCall> = out
            .tool_calls
            .into_iter()
            .map(|(id, name, args)| ParsedToolCall {
                id,
                kind: "function".to_string(),
                function: ParsedToolFunction {
                    name,
                    arguments: args,
                },
            })
            .collect();
        let mut msg = Map::new();
        msg.insert("role".into(), Value::String("assistant".into()));
        if out.content.is_empty() && !tool_calls.is_empty() {
            msg.insert("content".into(), Value::Null);
        } else {
            msg.insert("content".into(), Value::String(out.content));
        }
        if !out.reasoning.is_empty() {
            msg.insert("reasoning_content".into(), Value::String(out.reasoning));
        }
        if !tool_calls.is_empty() {
            msg.insert(
                "tool_calls".into(),
                serde_json::to_value(&tool_calls).unwrap_or(Value::Null),
            );
        }

        return Json(json!({
            "id": format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..24]),
            "object": "chat.completion",
            "created": unix_ts(),
            "model": model_id,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg),
                "finish_reason": out.finish_reason,
            }],
            "usage": {
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
                "total_tokens": out.prompt_tokens + out.completion_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": out.cached_tokens
                }
            }
        }))
        .into_response();
    }

    let ws = match st.worker.submit(job.req).await {
        Ok(r) => r,
        Err(e) => {
            return err_resp(ApiError {
                status: 500,
                message: e.to_string(),
                etype: "server_error".to_string(),
            });
        }
    };
    let rid = ws.rid;
    let mut rx = ws.rx;
    let permit = ws._permit;
    let mut parser = OutputParser::new(st.worker.ready.special_ids.clone(), job.tool_names);
    let mut stop_matcher = StopMatcher::new(job.stops);
    let mut loop_guard = RepeatLoopGuard::new();
    let (sse_tx, sse_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let worker_ref = Arc::clone(&st.worker);
    let cmpl_id = format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..24]);
    let created = unix_ts();
    let include_usage = job.include_usage;

    tokio::spawn(async move {
        let _permit = permit;
        let mut sent_role = false;
        let mut tool_idx = 0usize;
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut finish = "stop".to_string();

        while let Some(ev) = rx.recv().await {
            if sse_tx.is_closed() {
                worker_ref.cancel(&rid).await;
                return;
            }
            match ev {
                WorkerEvent::Meta {
                    prompt_tokens: pt,
                    cached_tokens: cached,
                    ..
                } => {
                    prompt_tokens = pt;
                    cached_tokens = cached;
                }
                WorkerEvent::Tokenized { .. } => {}
                WorkerEvent::Tokens(pairs) => {
                    for (tid, piece) in pairs {
                        completion_tokens += 1;
                        for pe in parser.feed(tid, &piece) {
                            let mut delta = Map::new();
                            let has_payload = match pe {
                                ParseEvent::Reasoning(s) => {
                                    if loop_guard.push(&s) {
                                        false
                                    } else {
                                        delta.insert("reasoning_content".into(), Value::String(s));
                                        true
                                    }
                                }
                                ParseEvent::Content(s) => {
                                    if loop_guard.push(&s) {
                                        false
                                    } else {
                                        let safe = stop_matcher.push(&s);
                                        if safe.is_empty() {
                                            false
                                        } else {
                                            delta.insert("content".into(), Value::String(safe));
                                            true
                                        }
                                    }
                                }
                                ParseEvent::Tool(id, name, args) => {
                                    delta.insert(
                                        "tool_calls".into(),
                                        json!([{
                                            "index": tool_idx,
                                            "id": id,
                                            "type": "function",
                                            "function": {"name": name, "arguments": args}
                                        }]),
                                    );
                                    tool_idx += 1;
                                    true
                                }
                            };
                            if has_payload {
                                if !sent_role {
                                    delta.insert("role".into(), Value::String("assistant".into()));
                                    sent_role = true;
                                }
                                let chunk = json!({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": Value::Null}]
                                });
                                let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
                            }
                        }
                        if parser.done || stop_matcher.triggered || loop_guard.tripped {
                            worker_ref.cancel(&rid).await;
                            if parser.finish_reason == "tool_calls" {
                                finish = "tool_calls".to_string();
                            }
                            let tail = stop_matcher.flush();
                            if !tail.is_empty() {
                                let mut d = Map::new();
                                if !sent_role {
                                    d.insert("role".into(), Value::String("assistant".into()));
                                }
                                d.insert("content".into(), Value::String(tail));
                                let chunk = json!({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_id,
                                    "choices": [{"index": 0, "delta": Value::Object(d), "finish_reason": Value::Null}]
                                });
                                let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
                            }
                            let mut final_chunk = json!({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]
                            });
                            if include_usage {
                                final_chunk.as_object_mut().unwrap().insert(
                                    "usage".into(),
                                    json!({
                                        "prompt_tokens": prompt_tokens,
                                        "completion_tokens": completion_tokens,
                                        "total_tokens": prompt_tokens + completion_tokens,
                                        "prompt_tokens_details": {"cached_tokens": cached_tokens}
                                    }),
                                );
                            }
                            let _ = sse_tx.send(Ok(Event::default().data(final_chunk.to_string())));
                            let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                            return;
                        }
                    }
                }
                WorkerEvent::Done {
                    finish_reason,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    cached_tokens: cached,
                    ..
                } => {
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    cached_tokens = cached;
                    finish = if parser.finish_reason == "tool_calls" {
                        "tool_calls".to_string()
                    } else {
                        finish_reason
                    };
                    break;
                }
                WorkerEvent::Error { message, .. } => {
                    let _ = sse_tx.send(Ok(
                        Event::default().data(json!({"error": {"message": message}}).to_string()),
                    ));
                    return;
                }
            }
        }
        let tail = stop_matcher.flush();
        if !tail.is_empty() {
            let mut d = Map::new();
            if !sent_role {
                d.insert("role".into(), Value::String("assistant".into()));
            }
            d.insert("content".into(), Value::String(tail));
            let chunk = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": Value::Object(d), "finish_reason": Value::Null}]
            });
            let _ = sse_tx.send(Ok(Event::default().data(chunk.to_string())));
        }
        let mut final_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]
        });
        if include_usage {
            final_chunk.as_object_mut().unwrap().insert(
                "usage".into(),
                json!({
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens}
                }),
            );
        }
        let _ = sse_tx.send(Ok(Event::default().data(final_chunk.to_string())));
        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
    });

    Sse::new(UnboundedReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

async fn responses_endpoint(State(st): State<AppState>, Json(body): Json<Value>) -> Response {
    let oai = match responses_to_openai(&body) {
        Ok(m) => m,
        Err(e) => return err_resp(e),
    };
    let job = match prepare_openai_job(&st, &oai) {
        Ok(j) => j,
        Err(e) => return err_resp(e),
    };
    if job.stream {
        return run_openai_chat(st, job).await;
    }
    let out = match collect_worker_output(
        &st.worker,
        job.req,
        job.tool_names,
        job.stops,
        job.json_mode,
    )
    .await
    {
        Ok(o) => o,
        Err(e) => return err_resp(e),
    };
    let mut output = Vec::new();
    if !out.reasoning.is_empty() {
        output.push(json!({
            "id": format!("rs_{}", &Uuid::new_v4().simple().to_string()[..24]),
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": out.reasoning}],
        }));
    }
    if !out.content.is_empty() || out.tool_calls.is_empty() {
        output.push(json!({
            "id": format!("msg_{}", &Uuid::new_v4().simple().to_string()[..24]),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": out.content, "annotations": []}],
        }));
    }
    for (id, name, args) in out.tool_calls {
        output.push(json!({
            "id": format!("fc_{}", &Uuid::new_v4().simple().to_string()[..24]),
            "type": "function_call",
            "status": "completed",
            "call_id": id,
            "name": name,
            "arguments": args,
        }));
    }
    Json(json!({
        "id": format!("resp_{}", &Uuid::new_v4().simple().to_string()[..24]),
        "object": "response",
        "created_at": unix_ts(),
        "status": "completed",
        "model": st.model_id,
        "output": output,
        "usage": {
            "input_tokens": out.prompt_tokens,
            "output_tokens": out.completion_tokens,
            "total_tokens": out.prompt_tokens + out.completion_tokens,
            "input_tokens_details": {"cached_tokens": out.cached_tokens}
        }
    }))
    .into_response()
}

async fn anthropic_count_tokens(
    State(st): State<AppState>,
    Json(body): Json<Value>,
) -> Json<Value> {
    if let Ok(oai) = anthropic_to_openai(&body)
        && let Ok(job) = prepare_openai_job(&st, &oai)
        && let Ok(exact) = st
            .worker
            .count_tokens(job.req.messages, job.req.tools, job.req.reasoning_effort)
            .await
    {
        return Json(json!({ "input_tokens": exact }));
    }
    let serialized = serde_json::to_string(&body).unwrap_or_default();
    let est = (serialized.len() / 4).max(1);
    Json(json!({ "input_tokens": est }))
}

async fn anthropic_messages(State(st): State<AppState>, Json(body): Json<Value>) -> Response {
    let oai = match anthropic_to_openai(&body) {
        Ok(m) => m,
        Err(e) => return err_resp(e),
    };
    let job = match prepare_openai_job(&st, &oai) {
        Ok(j) => j,
        Err(e) => return err_resp(e),
    };
    let model_id = st.model_id.clone();

    if !job.stream {
        let out = match collect_worker_output(
            &st.worker,
            job.req,
            job.tool_names,
            job.stops,
            job.json_mode,
        )
        .await
        {
            Ok(o) => o,
            Err(e) => return err_resp(e),
        };
        let mut blocks = Vec::new();
        if !out.reasoning.is_empty() {
            blocks.push(json!({"type": "thinking", "thinking": out.reasoning}));
        }
        if !out.content.is_empty() || (blocks.is_empty() && out.tool_calls.is_empty()) {
            blocks.push(json!({"type": "text", "text": out.content}));
        }
        for (id, name, args) in out.tool_calls {
            let inp: Value = serde_json::from_str(&args).unwrap_or_else(|_| json!({}));
            blocks.push(json!({"type": "tool_use", "id": id, "name": name, "input": inp}));
        }
        let stop_reason = match out.finish_reason.as_str() {
            "tool_calls" => "tool_use",
            "length" => "max_tokens",
            _ => "end_turn",
        };
        return Json(json!({
            "id": format!("msg_{}", &Uuid::new_v4().simple().to_string()[..24]),
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": out.prompt_tokens,
                "output_tokens": out.completion_tokens,
                "cache_read_input_tokens": out.cached_tokens
            }
        }))
        .into_response();
    }

    let ws = match st.worker.submit(job.req).await {
        Ok(r) => r,
        Err(e) => {
            return err_resp(ApiError {
                status: 500,
                message: e.to_string(),
                etype: "server_error".to_string(),
            });
        }
    };
    let rid = ws.rid;
    let mut rx = ws.rx;
    let permit = ws._permit;
    let mut parser = OutputParser::new(st.worker.ready.special_ids.clone(), job.tool_names);
    let mut stop_matcher = StopMatcher::new(job.stops);
    let mut loop_guard = RepeatLoopGuard::new();
    let (sse_tx, sse_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let worker_ref = Arc::clone(&st.worker);
    let msg_id = format!("msg_{}", &Uuid::new_v4().simple().to_string()[..24]);

    tokio::spawn(async move {
        let _permit = permit;
        let mut msg_started = false;
        let mut cur_kind: Option<&'static str> = None;
        let mut block_idx = 0usize;
        let mut completion_tokens = 0usize;
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut finish = "end_turn";

        fn maybe_send_msg_start(
            msg_started: &mut bool,
            sse_tx: &tokio::sync::mpsc::UnboundedSender<Result<Event, Infallible>>,
            msg_id: &str,
            model_id: &str,
            prompt_tokens: usize,
            cached_tokens: usize,
        ) {
            if *msg_started {
                return;
            }
            *msg_started = true;
            let start_ev = json!({
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model_id,
                    "stop_reason": Value::Null,
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": 0,
                        "cache_read_input_tokens": cached_tokens
                    }
                }
            });
            let _ = sse_tx.send(Ok(
                Event::default().event("message_start").data(start_ev.to_string()),
            ));
        }

        while let Some(ev) = rx.recv().await {
            if sse_tx.is_closed() {
                worker_ref.cancel(&rid).await;
                return;
            }
            match ev {
                WorkerEvent::Meta {
                    prompt_tokens: pt,
                    cached_tokens: cached,
                    ..
                } => {
                    prompt_tokens = pt;
                    cached_tokens = cached;
                    maybe_send_msg_start(
                        &mut msg_started,
                        &sse_tx,
                        &msg_id,
                        &model_id,
                        prompt_tokens,
                        cached_tokens,
                    );
                }
                WorkerEvent::Tokenized { .. } => {}
                WorkerEvent::Tokens(pairs) => {
                    maybe_send_msg_start(
                        &mut msg_started,
                        &sse_tx,
                        &msg_id,
                        &model_id,
                        prompt_tokens,
                        cached_tokens,
                    );
                    for (tid, piece) in pairs {
                        completion_tokens += 1;
                        for pe in parser.feed(tid, &piece) {
                            match pe {
                                ParseEvent::Reasoning(s) => {
                                    if loop_guard.push(&s) {
                                        break;
                                    }
                                    if cur_kind != Some("thinking") {
                                        if cur_kind.is_some() {
                                            let _ = sse_tx.send(Ok(Event::default()
                                                .event("content_block_stop")
                                                .data(json!({"type":"content_block_stop","index":block_idx}).to_string())));
                                            block_idx += 1;
                                        }
                                        cur_kind = Some("thinking");
                                        let _ = sse_tx.send(Ok(Event::default()
                                            .event("content_block_start")
                                            .data(json!({"type":"content_block_start","index":block_idx,"content_block":{"type":"thinking","thinking":""}}).to_string())));
                                    }
                                    let _ = sse_tx.send(Ok(Event::default()
                                        .event("content_block_delta")
                                        .data(json!({"type":"content_block_delta","index":block_idx,"delta":{"type":"thinking_delta","thinking":s}}).to_string())));
                                }
                                ParseEvent::Content(s) => {
                                    if loop_guard.push(&s) {
                                        break;
                                    }
                                    let safe = stop_matcher.push(&s);
                                    if !safe.is_empty() {
                                        if cur_kind != Some("text") {
                                            if cur_kind.is_some() {
                                                let _ = sse_tx.send(Ok(Event::default()
                                                    .event("content_block_stop")
                                                    .data(json!({"type":"content_block_stop","index":block_idx}).to_string())));
                                                block_idx += 1;
                                            }
                                            cur_kind = Some("text");
                                            let _ = sse_tx.send(Ok(Event::default()
                                                .event("content_block_start")
                                                .data(json!({"type":"content_block_start","index":block_idx,"content_block":{"type":"text","text":""}}).to_string())));
                                        }
                                        let _ = sse_tx.send(Ok(Event::default()
                                            .event("content_block_delta")
                                            .data(json!({"type":"content_block_delta","index":block_idx,"delta":{"type":"text_delta","text":safe}}).to_string())));
                                    }
                                }
                                ParseEvent::Tool(id, name, args) => {
                                    if cur_kind.is_some() {
                                        let _ = sse_tx.send(Ok(Event::default()
                                            .event("content_block_stop")
                                            .data(json!({"type":"content_block_stop","index":block_idx}).to_string())));
                                        block_idx += 1;
                                    }
                                    cur_kind = None;
                                    let _ = sse_tx.send(Ok(Event::default()
                                        .event("content_block_start")
                                        .data(json!({"type":"content_block_start","index":block_idx,"content_block":{"type":"tool_use","id":id,"name":name,"input":{}}}).to_string())));
                                    let _ = sse_tx.send(Ok(Event::default()
                                        .event("content_block_delta")
                                        .data(json!({"type":"content_block_delta","index":block_idx,"delta":{"type":"input_json_delta","partial_json":args}}).to_string())));
                                    let _ = sse_tx.send(Ok(Event::default()
                                        .event("content_block_stop")
                                        .data(json!({"type":"content_block_stop","index":block_idx}).to_string())));
                                    block_idx += 1;
                                }
                            }
                        }
                        if parser.done || stop_matcher.triggered || loop_guard.tripped {
                            worker_ref.cancel(&rid).await;
                            if parser.finish_reason == "tool_calls" {
                                finish = "tool_use";
                            }
                            break;
                        }
                    }
                    if parser.done || stop_matcher.triggered || loop_guard.tripped {
                        break;
                    }
                }
                WorkerEvent::Done {
                    finish_reason,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    cached_tokens: cached,
                    ..
                } => {
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    cached_tokens = cached;
                    maybe_send_msg_start(
                        &mut msg_started,
                        &sse_tx,
                        &msg_id,
                        &model_id,
                        prompt_tokens,
                        cached_tokens,
                    );
                    finish = if parser.finish_reason == "tool_calls" {
                        "tool_use"
                    } else if finish_reason == "length" {
                        "max_tokens"
                    } else {
                        "end_turn"
                    };
                    break;
                }
                WorkerEvent::Error { message, .. } => {
                    let _ = sse_tx.send(Ok(Event::default()
                        .event("error")
                        .data(json!({"type":"error","error":{"type":"api_error","message":message}}).to_string())));
                    return;
                }
            }
        }
        maybe_send_msg_start(
            &mut msg_started,
            &sse_tx,
            &msg_id,
            &model_id,
            prompt_tokens,
            cached_tokens,
        );
        let tail = stop_matcher.flush();
        if !tail.is_empty() {
            if cur_kind != Some("text") {
                if cur_kind.is_some() {
                    let _ = sse_tx.send(Ok(Event::default()
                        .event("content_block_stop")
                        .data(json!({"type":"content_block_stop","index":block_idx}).to_string())));
                    block_idx += 1;
                }
                cur_kind = Some("text");
                let _ = sse_tx.send(Ok(Event::default()
                    .event("content_block_start")
                    .data(json!({"type":"content_block_start","index":block_idx,"content_block":{"type":"text","text":""}}).to_string())));
            }
            let _ = sse_tx.send(Ok(Event::default()
                .event("content_block_delta")
                .data(json!({"type":"content_block_delta","index":block_idx,"delta":{"type":"text_delta","text":tail}}).to_string())));
        }
        if cur_kind.is_some() {
            let _ = sse_tx.send(Ok(Event::default()
                .event("content_block_stop")
                .data(json!({"type":"content_block_stop","index":block_idx}).to_string())));
        }
        let _ = sse_tx.send(Ok(Event::default()
            .event("message_delta")
            .data(json!({
                "type":"message_delta",
                "delta":{"stop_reason":finish,"stop_sequence":Value::Null},
                "usage":{"input_tokens":prompt_tokens,"output_tokens":completion_tokens,"cache_read_input_tokens":cached_tokens}
            }).to_string())));
        let _ = sse_tx.send(Ok(Event::default()
            .event("message_stop")
            .data(json!({"type":"message_stop"}).to_string())));
    });

    Sse::new(UnboundedReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_matcher_holds_and_trims_cleanly() {
        let mut sm = StopMatcher::new(vec!["DONE".to_string()]);
        assert_eq!(sm.push("hello "), "hel");
        assert_eq!(sm.push("world DO"), "lo world");
        assert_eq!(sm.push("NE trailing"), " ");
        assert!(sm.triggered);
        assert_eq!(sm.flush(), "");

        // UTF-8 safe hold boundary + flush without trigger
        let mut sm_utf8 = StopMatcher::new(vec!["STOP".to_string()]);
        let out = format!("{}{}", sm_utf8.push("hi 🚀"), sm_utf8.flush());
        assert_eq!(out, "hi 🚀");
        assert!(!sm_utf8.triggered);
    }
}
