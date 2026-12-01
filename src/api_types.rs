use serde_json::{Map, Value, json};
use std::collections::HashSet;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub message: String,
    pub etype: String,
}

impl ApiError {
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: msg.into(),
            etype: "invalid_request_error".to_string(),
        }
    }
}

pub fn extract_text_content(content: &Value) -> String {
    match content {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(obj) = item.as_object() {
                    let t = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if matches!(t, "text" | "input_text" | "output_text") {
                        if let Some(txt) = obj.get("text").and_then(|v| v.as_str()) {
                            out.push_str(txt);
                        }
                    } else if matches!(t, "image_url" | "image" | "input_image") {
                        out.push_str("[image omitted: text-only M5 runtime]");
                    }
                }
            }
            out
        }
        other => other.to_string(),
    }
}

fn parse_tool_args_object(raw_args: Option<&Value>) -> Value {
    match raw_args {
        None | Some(Value::Null) => json!({}),
        Some(Value::Object(m)) => Value::Object(m.clone()),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                json!({})
            } else if let Ok(Value::Object(m)) = serde_json::from_str::<Value>(trimmed) {
                Value::Object(m)
            } else if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                json!({ "input": v })
            } else {
                json!({ "input": s })
            }
        }
        Some(other) => json!({ "input": other }),
    }
}

pub fn normalize_openai_messages(raw: &Value) -> Result<Vec<Value>, ApiError> {
    let arr = raw
        .as_array()
        .ok_or_else(|| ApiError::bad_request("messages must be a non-empty list"))?;
    if arr.is_empty() {
        return Err(ApiError::bad_request("messages must be a non-empty list"));
    }
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item
            .as_object()
            .ok_or_else(|| ApiError::bad_request("each message must be an object"))?;
        let raw_role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let role = if raw_role == "developer" { "system" } else { raw_role };

        let mut norm = Map::new();
        norm.insert("role".to_string(), Value::String(role.to_string()));
        let content_txt = obj.get("content").map(extract_text_content).unwrap_or_default();
        norm.insert("content".to_string(), Value::String(content_txt));

        if role == "assistant" {
            if let Some(rc) = obj
                .get("reasoning_content")
                .or_else(|| obj.get("reasoning"))
                .or_else(|| obj.get("reasoning_text"))
                .and_then(|v| v.as_str())
                && !rc.trim().is_empty() {
                    norm.insert("reasoning_content".to_string(), Value::String(rc.to_string()));
                }
            if let Some(raw_calls) = obj.get("tool_calls")
                && !raw_calls.is_null() {
                    let calls_arr = raw_calls
                        .as_array()
                        .ok_or_else(|| ApiError::bad_request("tool_calls must be an array"))?;
                    let mut clean_calls = Vec::with_capacity(calls_arr.len());
                    for tc in calls_arr {
                        let tc_obj = tc.as_object().ok_or_else(|| {
                            ApiError::bad_request("each tool call must be an object")
                        })?;
                        let fn_obj = tc_obj
                            .get("function")
                            .and_then(|v| v.as_object())
                            .ok_or_else(|| {
                                ApiError::bad_request("each tool call requires a function object")
                            })?;
                        let name = fn_obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let args_obj = parse_tool_args_object(fn_obj.get("arguments"));
                        clean_calls.push(json!({
                            "id": tc_obj.get("id").cloned().unwrap_or(Value::Null),
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": args_obj,
                            }
                        }));
                    }
                    if !clean_calls.is_empty() {
                        norm.insert("tool_calls".to_string(), Value::Array(clean_calls));
                    }
                }
        } else if role == "tool" {
            if let Some(tid) = obj.get("tool_call_id") {
                norm.insert("tool_call_id".to_string(), tid.clone());
            }
            if let Some(name) = obj.get("name") {
                norm.insert("name".to_string(), name.clone());
            }
        }

        out.push(Value::Object(norm));
    }
    Ok(out)
}

fn canonical_tool_sig(args: &Value) -> String {
    let parsed = match args {
        Value::String(s) if !s.trim().is_empty() => {
            serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone()))
        }
        other => other.clone(),
    };
    let raw = serde_json::to_string(&parsed).unwrap_or_default();
    let stripped_digits: String = raw.chars().filter(|c| !c.is_ascii_digit()).collect();
    stripped_digits
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Detect stuck agent tool-call loops (3+ identical repeats or A-B-A-B oscillation) and append a transient tail nudge.
pub fn apply_repetition_guard(messages: &mut Vec<Value>) {
    const MIN_STREAK: usize = 3;
    const MAX_RESULT_CHARS: usize = 240;
    if messages.len() < 2 * MIN_STREAK {
        return;
    }
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut i = messages.len() - 1;
    while i >= 1 && pairs.len() < 6 {
        let m_tool = &messages[i];
        let m_asst = &messages[i - 1];
        if m_tool.get("role").and_then(|v| v.as_str()) != Some("tool")
            || m_asst.get("role").and_then(|v| v.as_str()) != Some("assistant")
        {
            break;
        }
        let Some(calls) = m_asst.get("tool_calls").and_then(|v| v.as_array()) else {
            break;
        };
        if calls.len() != 1 {
            break;
        }
        let res_len = m_tool
            .get("content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .len();
        if res_len > MAX_RESULT_CHARS {
            break;
        }
        let fn_obj = calls[0].get("function").and_then(|v| v.as_object());
        let name = fn_obj
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if name.is_empty() {
            break;
        }
        let sig = canonical_tool_sig(
            fn_obj
                .and_then(|f| f.get("arguments"))
                .unwrap_or(&Value::Null),
        );
        pairs.push((name.to_string(), sig));
        if i < 2 {
            break;
        }
        i -= 2;
    }

    if pairs.len() >= MIN_STREAK && pairs[1..MIN_STREAK].iter().all(|p| p == &pairs[0]) {
        let name = &pairs[0].0;
        let streak = pairs.iter().take_while(|p| *p == &pairs[0]).count();
        messages.push(json!({
            "role": "user",
            "content": format!("You have made nearly the same {name} call {streak} times in a row. Change strategy or give your final answer.")
        }));
    } else if pairs.len() >= 4
        && pairs[0] == pairs[2]
        && pairs[1] == pairs[3]
        && pairs[0] != pairs[1]
    {
        messages.push(json!({
            "role": "user",
            "content": format!("You are alternating between {} and {} without making progress. Pick a different action or answer directly.", pairs[1].0, pairs[0].0)
        }));
    }
}

pub fn parse_stop_sequences(req: &Map<String, Value>) -> Vec<String> {
    let mut stops = Vec::new();
    match req.get("stop").or_else(|| req.get("stop_sequences")) {
        Some(Value::String(s)) if !s.is_empty() => stops.push(s.clone()),
        Some(Value::Array(arr)) => {
            for item in arr.iter().take(16) {
                if let Some(s) = item.as_str()
                    && !s.is_empty() {
                        stops.push(s.to_string());
                    }
            }
        }
        _ => {}
    }
    stops
}

fn tool_def_name(tool: &Value) -> &str {
    tool.get("function")
        .and_then(|f| f.get("name"))
        .and_then(|v| v.as_str())
        .or_else(|| tool.get("name").and_then(|v| v.as_str()))
        .unwrap_or("")
}

/// Filter declared tools according to OpenAI or Anthropic `tool_choice` and sort deterministically for KV prefix stability.
pub fn filter_tools_by_choice(
    tools: Option<Vec<Value>>,
    choice: Option<&Value>,
) -> Option<Vec<Value>> {
    let mut tools = tools?;
    tools.sort_by(|a, b| tool_def_name(a).cmp(tool_def_name(b)));
    match choice {
        Some(Value::String(s)) if s.eq_ignore_ascii_case("none") => None,
        Some(Value::Object(obj)) => {
            let t = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if t.eq_ignore_ascii_case("none") {
                return None;
            }
            let target_name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .or_else(|| obj.get("name").and_then(|v| v.as_str()));
            if let Some(name) = target_name {
                let filtered: Vec<Value> = tools
                    .into_iter()
                    .filter(|tool| tool_def_name(tool) == name)
                    .collect();
                if filtered.is_empty() { None } else { Some(filtered) }
            } else {
                Some(tools)
            }
        }
        _ => Some(tools),
    }
}

fn append_tail_constraint(messages: &mut Vec<Value>, note: String) {
    if let Some(last) = messages.last_mut()
        && let Some(obj) = last.as_object_mut()
        && obj.get("role").and_then(|v| v.as_str()) == Some("user")
    {
        let existing = obj.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let merged = if existing.is_empty() {
            note
        } else {
            format!("{existing}\n\n{note}")
        };
        obj.insert("content".into(), Value::String(merged));
        return;
    }
    messages.push(json!({"role": "user", "content": note}));
}

/// Inject tail-only structured JSON (`response_format`) and required tool-use constraints without invalidating leading KV prefixes.
pub fn apply_structured_constraints(
    oai: &Map<String, Value>,
    messages: &mut Vec<Value>,
    tools: Option<&[Value]>,
) -> bool {
    let mut json_mode = false;
    if let Some(rf) = oai.get("response_format").and_then(|v| v.as_object()) {
        let rtype = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if rtype == "json_object" {
            json_mode = true;
            append_tail_constraint(
                messages,
                "Respond with a single valid JSON object only. Do not include markdown fences or commentary.".to_string(),
            );
        } else if rtype == "json_schema" {
            json_mode = true;
            let schema_val = rf
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .unwrap_or(&Value::Null);
            let compact = serde_json::to_string(schema_val).unwrap_or_else(|_| "{}".to_string());
            append_tail_constraint(
                messages,
                format!(
                    "Respond with a single valid JSON object conforming strictly to this JSON Schema without markdown fences: {compact}"
                ),
            );
        }
    }

    let tool_required = match oai.get("tool_choice") {
        Some(Value::String(s)) => s.eq_ignore_ascii_case("required"),
        Some(Value::Object(obj)) => {
            let t = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            t.eq_ignore_ascii_case("any") || t.eq_ignore_ascii_case("tool") || obj.get("function").is_some()
        }
        _ => false,
    };
    if tool_required && tools.is_some_and(|t| !t.is_empty()) {
        append_tail_constraint(
            messages,
            "You must invoke one of the declared tools in your response.".to_string(),
        );
    }
    json_mode
}

/// Keep near-greedy structured/tool coding calls at 0.0 so DSpark 4-bit speculative verification stays enabled.
pub fn calibrate_temperature(raw_temp: f64, structured: bool) -> f64 {
    if !raw_temp.is_finite() || raw_temp <= 0.05 {
        return 0.0;
    }
    if structured && raw_temp <= 0.25 {
        return 0.0;
    }
    raw_temp
}

pub fn strip_json_fences(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(after) = trimmed.strip_prefix("```") {
        let body = after.find('\n').map(|n| &after[n + 1..]).unwrap_or(after);
        return body.strip_suffix("```").unwrap_or(body).trim().to_string();
    }
    trimmed.to_string()
}

pub fn extract_tool_names(tools: Option<&[Value]>) -> HashSet<String> {
    let mut names = HashSet::new();
    if let Some(tools) = tools {
        for t in tools {
            if let Some(name) = t
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
            {
                names.insert(name.to_string());
            } else if let Some(name) = t.get("name").and_then(|n| n.as_str()) {
                names.insert(name.to_string());
            }
        }
    }
    names
}

pub fn anthropic_to_openai(req: &Value) -> Result<Map<String, Value>, ApiError> {
    let obj = req
        .as_object()
        .ok_or_else(|| ApiError::bad_request("request body must be a JSON object"))?;
    let raw_msgs = obj
        .get("messages")
        .and_then(|v| v.as_array())
        .ok_or_else(|| ApiError::bad_request("messages must be a non-empty list"))?;
    if raw_msgs.is_empty() {
        return Err(ApiError::bad_request("messages must be a non-empty list"));
    }
    let mut out_msgs = Vec::new();
    if let Some(sys) = obj.get("system") {
        let sys_txt = extract_text_content(sys);
        if !sys_txt.is_empty() {
            out_msgs.push(json!({"role": "system", "content": sys_txt}));
        }
    }
    for m in raw_msgs {
        let mobj = m
            .as_object()
            .ok_or_else(|| ApiError::bad_request("each message must be an object"))?;
        let role = mobj.get("role").and_then(|v| v.as_str()).unwrap_or("");
        if role == "system" {
            let sys_txt = extract_text_content(mobj.get("content").unwrap_or(&Value::Null));
            if !sys_txt.is_empty() {
                out_msgs.push(json!({"role": "system", "content": sys_txt}));
            }
            continue;
        }
        if role != "user" && role != "assistant" {
            return Err(ApiError::bad_request(format!(
                "unsupported Anthropic role: {role}"
            )));
        }
        let content = mobj.get("content").unwrap_or(&Value::Null);
        if content.is_string() || content.is_null() {
            out_msgs.push(json!({"role": role, "content": content.as_str().unwrap_or("")}));
            continue;
        }
        let blocks = content
            .as_array()
            .ok_or_else(|| ApiError::bad_request("message content must be string or array"))?;
        if role == "assistant" {
            let mut texts = String::new();
            let mut thinks = Vec::new();
            let mut calls = Vec::new();
            for blk in blocks {
                let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match btype {
                    "text" => texts.push_str(blk.get("text").and_then(|v| v.as_str()).unwrap_or("")),
                    "thinking" => thinks.push(
                        blk.get("thinking")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                    ),
                    "tool_use" => {
                        let name = blk
                            .get("name")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| ApiError::bad_request("tool_use requires name"))?;
                        let inp = blk.get("input").cloned().unwrap_or_else(|| json!({}));
                        let id = blk
                            .get("id")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| {
                                format!("call_{}", &Uuid::new_v4().simple().to_string()[..24])
                            });
                        calls.push(json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": serde_json::to_string(&inp).unwrap_or_else(|_| "{}".to_string())
                            }
                        }));
                    }
                    _ => {}
                }
            }
            let mut am = Map::new();
            am.insert("role".into(), Value::String("assistant".into()));
            am.insert("content".into(), Value::String(texts));
            if !thinks.is_empty() {
                am.insert("reasoning_content".into(), Value::String(thinks.join("\n\n")));
            }
            if !calls.is_empty() {
                am.insert("tool_calls".into(), Value::Array(calls));
            }
            out_msgs.push(Value::Object(am));
        } else {
            let mut user_parts = String::new();
            for blk in blocks {
                let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match btype {
                    "tool_result" => {
                        if !user_parts.is_empty() {
                            out_msgs.push(json!({"role": "user", "content": std::mem::take(&mut user_parts)}));
                        }
                        let tid = blk.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("");
                        let txt = extract_text_content(blk.get("content").unwrap_or(&Value::Null));
                        out_msgs.push(json!({"role": "tool", "tool_call_id": tid, "content": txt}));
                    }
                    "text" => user_parts.push_str(blk.get("text").and_then(|v| v.as_str()).unwrap_or("")),
                    "image" => user_parts.push_str("[image omitted: text-only M5 runtime]"),
                    _ => {}
                }
            }
            if !user_parts.is_empty()
                || out_msgs
                    .last()
                    .and_then(|v| v.get("role"))
                    .and_then(|v| v.as_str())
                    != Some("tool")
            {
                out_msgs.push(json!({"role": "user", "content": user_parts}));
            }
        }
    }

    let mut oai = Map::new();
    oai.insert("messages".into(), Value::Array(out_msgs));
    for key in [
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stream",
        "cache_prompt",
        "max_thinking_tokens",
        "tool_choice",
    ] {
        if let Some(v) = obj.get(key) {
            oai.insert(key.into(), v.clone());
        }
    }
    if let Some(stops) = obj.get("stop_sequences") {
        oai.insert("stop".into(), stops.clone());
    }
    if let Some(effort) = obj
        .get("reasoning_effort")
        .or_else(|| obj.get("output_config").and_then(|c| c.get("effort")))
    {
        oai.insert("reasoning_effort".into(), effort.clone());
    } else if let Some(thinking) = obj.get("thinking").and_then(|v| v.as_object()) {
        match thinking.get("type").and_then(|v| v.as_str()) {
            Some("disabled") => {
                oai.insert("reasoning_effort".into(), Value::String("none".into()));
            }
            Some("adaptive") => {
                oai.entry("reasoning_effort".to_string())
                    .or_insert_with(|| Value::String("low".into()));
            }
            Some("enabled") => {
                let budget = thinking
                    .get("budget_tokens")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(2048);
                let eff = if budget <= 0 {
                    "none"
                } else if budget <= 1024 {
                    "low"
                } else if budget <= 4096 {
                    "medium"
                } else {
                    "high"
                };
                oai.insert("reasoning_effort".into(), Value::String(eff.into()));
            }
            _ => {}
        }
    }
    if let Some(tools) = obj.get("tools").and_then(|v| v.as_array()) {
        let mut oai_tools = Vec::with_capacity(tools.len());
        for t in tools {
            let name = t
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| ApiError::bad_request("each Anthropic tool requires name"))?;
            let mut fn_obj = Map::new();
            fn_obj.insert("name".into(), Value::String(name.into()));
            if let Some(desc) = t.get("description") {
                fn_obj.insert("description".into(), desc.clone());
            }
            if let Some(schema) = t.get("input_schema") {
                fn_obj.insert("parameters".into(), schema.clone());
            }
            oai_tools.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
        }
        oai.insert("tools".into(), Value::Array(oai_tools));
    }
    Ok(oai)
}

pub fn responses_to_openai(req: &Value) -> Result<Map<String, Value>, ApiError> {
    let obj = req
        .as_object()
        .ok_or_else(|| ApiError::bad_request("request body must be a JSON object"))?;
    let mut out_msgs = Vec::new();
    if let Some(instr) = obj.get("instructions").and_then(|v| v.as_str())
        && !instr.is_empty() {
            out_msgs.push(json!({"role": "system", "content": instr}));
        }
    match obj.get("input").unwrap_or(&Value::Null) {
        Value::String(s) => out_msgs.push(json!({"role": "user", "content": s})),
        Value::Array(items) => {
            for item in items {
                if let Some(s) = item.as_str() {
                    out_msgs.push(json!({"role": "user", "content": s}));
                    continue;
                }
                let itype = item.get("type").and_then(|v| v.as_str()).unwrap_or("message");
                match itype {
                    "function_call" => {
                        let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let args = item.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                        let cid = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                        out_msgs.push(json!({
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": args}}]
                        }));
                    }
                    "function_call_output" => {
                        let cid = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                        let out_txt = extract_text_content(item.get("output").unwrap_or(&Value::Null));
                        out_msgs.push(json!({"role": "tool", "tool_call_id": cid, "content": out_txt}));
                    }
                    _ => {
                        let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                        let txt = extract_text_content(item.get("content").unwrap_or(&Value::Null));
                        out_msgs.push(json!({"role": role, "content": txt}));
                    }
                }
            }
        }
        _ => return Err(ApiError::bad_request("input must be string or array")),
    }
    let mut oai = Map::new();
    oai.insert("messages".into(), Value::Array(out_msgs));
    if let Some(m) = obj.get("max_output_tokens") {
        oai.insert("max_tokens".into(), m.clone());
    }
    for key in ["temperature", "top_p", "stream", "cache_prompt", "tool_choice", "stop", "strict_context"] {
        if let Some(v) = obj.get(key) {
            oai.insert(key.into(), v.clone());
        }
    }
    if let Some(fmt) = obj.get("text").and_then(|t| t.get("format")) {
        oai.insert("response_format".into(), fmt.clone());
    }
    if let Some(eff) = obj.get("reasoning").and_then(|r| r.get("effort")) {
        oai.insert("reasoning_effort".into(), eff.clone());
    }
    if let Some(tools) = obj.get("tools").and_then(|v| v.as_array()) {
        let mut oai_tools = Vec::new();
        for t in tools {
            if t.get("type").and_then(|v| v.as_str()) == Some("function") {
                if t.get("function").is_some() {
                    oai_tools.push(t.clone());
                } else if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
                    let mut fn_obj = Map::new();
                    fn_obj.insert("name".into(), Value::String(name.into()));
                    if let Some(d) = t.get("description") {
                        fn_obj.insert("description".into(), d.clone());
                    }
                    if let Some(p) = t.get("parameters") {
                        fn_obj.insert("parameters".into(), p.clone());
                    }
                    oai_tools.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
                }
            }
        }
        if !oai_tools.is_empty() {
            oai.insert("tools".into(), Value::Array(oai_tools));
        }
    }
    Ok(oai)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_developer_role_and_tool_call_argument_strings() {
        let msgs = json!([
            {"role": "developer", "content": "Be concise."},
            {
                "role": "assistant",
                "content": "",
                "reasoning": "checking cwd",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
        ]);
        let out = normalize_openai_messages(&msgs).unwrap();
        assert_eq!(out[0]["role"].as_str(), Some("system"));
        assert_eq!(out[1]["reasoning_content"].as_str(), Some("checking cwd"));
        assert!(out[1]["tool_calls"][0]["function"]["arguments"].is_object());
        assert_eq!(
            out[1]["tool_calls"][0]["function"]["arguments"]["command"].as_str(),
            Some("ls")
        );
    }

    #[test]
    fn filters_tools_and_parses_stop_sequences() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "bash"}}),
            json!({"type": "function", "function": {"name": "read"}}),
        ];
        assert!(filter_tools_by_choice(Some(tools.clone()), Some(&json!("none"))).is_none());
        let picked = filter_tools_by_choice(
            Some(tools),
            Some(&json!({"type": "function", "function": {"name": "read"}})),
        )
        .unwrap();
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0]["function"]["name"].as_str(), Some("read"));

        let req = serde_json::from_str::<Map<String, Value>>(r#"{"stop":["\nUser:","DONE"]}"#).unwrap();
        assert_eq!(parse_stop_sequences(&req), vec!["\nUser:", "DONE"]);
    }

    #[test]
    fn sorts_tools_snaps_temp_and_injects_structured_constraints() {
        let tools = vec![
            json!({"type": "function", "function": {"name": "write"}}),
            json!({"type": "function", "function": {"name": "bash"}}),
        ];
        let sorted = filter_tools_by_choice(Some(tools), None).unwrap();
        assert_eq!(sorted[0]["function"]["name"].as_str(), Some("bash"));
        assert_eq!(sorted[1]["function"]["name"].as_str(), Some("write"));

        let oai: Map<String, Value> = serde_json::from_value(json!({
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": {"type": "object", "required": ["ok"]}}
            },
            "tool_choice": "required"
        }))
        .unwrap();
        let mut msgs = vec![json!({"role": "user", "content": "check status"})];
        assert!(apply_structured_constraints(&oai, &mut msgs, Some(&sorted)));
        let txt = msgs[0]["content"].as_str().unwrap();
        assert!(txt.contains("JSON Schema"));
        assert!(txt.contains("declared tools"));
        assert_eq!(calibrate_temperature(0.2, true), 0.0);
        assert_eq!(calibrate_temperature(0.7, false), 0.7);
        assert_eq!(strip_json_fences("```json\n{\"ok\":true}\n```"), "{\"ok\":true}");
    }
}
