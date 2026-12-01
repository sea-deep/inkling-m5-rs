use crate::parser::{OutputParser, ParseEvent};
use crate::worker::{WorkerClient, WorkerEvent, WorkerRequest};
use anyhow::Result;
use futures::StreamExt;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;
use uuid::Uuid;

pub async fn run_http_chat_repl(base_url: &str, effort: String, max_tokens: usize) -> Result<()> {
    let client = reqwest::Client::new();
    let mut history: Vec<Value> = Vec::new();
    let stdin = io::stdin();
    println!(
        "Inkling 2 Mini M5 Rust REPL (connected to running daemon at {base_url} — 0 duplicate RAM). Type 'exit' or '/clear'."
    );

    loop {
        print!("\n> ");
        io::stdout().flush()?;
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        let prompt = line.trim();
        if prompt.is_empty() {
            continue;
        }
        if prompt == "exit" || prompt == "quit" {
            break;
        }
        if prompt == "/clear" {
            history.clear();
            println!("Conversation cleared.");
            continue;
        }

        history.push(json!({"role": "user", "content": prompt}));
        let body = json!({
            "model": "inkling-2-mini",
            "messages": history,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "reasoning_effort": effort,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        let t0 = Instant::now();
        let resp = client
            .post(format!("{}/v1/chat/completions", base_url.trim_end_matches('/')))
            .json(&body)
            .send()
            .await?;
        if !resp.status().is_success() {
            eprintln!("HTTP {}: {}", resp.status(), resp.text().await.unwrap_or_default());
            history.pop();
            continue;
        }

        let mut stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut assistant_text = String::new();
        let mut in_think = false;
        let mut ttft = None;
        let mut pt = 0usize;
        let mut ct = 0usize;
        let mut cached = 0usize;

        while let Some(chunk) = stream.next().await {
            let bytes = chunk?;
            buf.push_str(&String::from_utf8_lossy(&bytes));
            while let Some(pos) = buf.find('\n') {
                let raw_line = buf[..pos].trim().to_string();
                buf.drain(..=pos);
                let Some(data) = raw_line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data == "[DONE]" {
                    break;
                }
                let Ok(v) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                if let Some(u) = v.get("usage").and_then(|u| u.as_object()) {
                    pt = u.get("prompt_tokens").and_then(|x| x.as_u64()).unwrap_or(pt as u64) as usize;
                    ct = u.get("completion_tokens").and_then(|x| x.as_u64()).unwrap_or(ct as u64) as usize;
                    cached = u
                        .get("prompt_tokens_details")
                        .and_then(|d| d.get("cached_tokens"))
                        .and_then(|x| x.as_u64())
                        .unwrap_or(cached as u64) as usize;
                }
                let Some(delta) = v
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.as_object())
                else {
                    continue;
                };
                if let Some(r) = delta.get("reasoning_content").and_then(|x| x.as_str()) {
                    if ttft.is_none() {
                        ttft = Some(t0.elapsed().as_secs_f64());
                    }
                    if !in_think {
                        print!("\x1b[2m[thinking] ");
                        in_think = true;
                    }
                    print!("{r}");
                    io::stdout().flush()?;
                }
                if let Some(c) = delta.get("content").and_then(|x| x.as_str()) {
                    if ttft.is_none() {
                        ttft = Some(t0.elapsed().as_secs_f64());
                    }
                    if in_think {
                        println!("\x1b[0m\n");
                        in_think = false;
                    }
                    print!("{c}");
                    assistant_text.push_str(c);
                    io::stdout().flush()?;
                }
            }
        }
        if in_think {
            print!("\x1b[0m");
        }
        let total = t0.elapsed().as_secs_f64();
        let decode_s = (total - ttft.unwrap_or(0.0)).max(1e-6);
        println!(
            "\n\x1b[90m[{ct} tok, {:.2} tok/s, ttft={:.3}s, prompt={pt} (cached={cached})]\x1b[0m",
            ct as f64 / decode_s,
            ttft.unwrap_or(0.0)
        );
        history.push(json!({"role": "assistant", "content": assistant_text}));
    }
    Ok(())
}

pub async fn run_chat_repl(
    worker: Arc<WorkerClient>,
    effort: String,
    max_tokens: usize,
) -> Result<()> {
    let mut history: Vec<Value> = Vec::new();
    let stdin = io::stdin();
    println!(
        "Inkling 2 Mini M5 Rust REPL (kv={}, mpp={}, active={} GB). Type 'exit' or '/clear'.",
        worker.ready.kv_mode, worker.ready.mpp, worker.ready.active_gb
    );

    loop {
        print!("\n> ");
        io::stdout().flush()?;
        let mut line = String::new();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        let prompt = line.trim();
        if prompt.is_empty() {
            continue;
        }
        if prompt == "exit" || prompt == "quit" {
            break;
        }
        if prompt == "/clear" {
            history.clear();
            println!("Conversation cleared.");
            continue;
        }

        history.push(json!({"role": "user", "content": prompt}));
        let req = WorkerRequest {
            id: Uuid::new_v4().simple().to_string(),
            messages: history.clone(),
            tools: None,
            reasoning_effort: Some(effort.clone()),
            context_limit: None,
            max_thinking_tokens: None,
            max_tokens,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            cache_prompt: true,
            strict_context: false,
        };

        let t0 = Instant::now();
        let mut first_tok: Option<f64> = None;
        let ws = worker.submit(req).await?;
        let mut rx = ws.rx;
        let _permit = ws._permit;
        let mut parser = OutputParser::new(worker.ready.special_ids.clone(), HashSet::new());
        let mut assistant_text = String::new();
        let mut in_think = false;

        while let Some(ev) = rx.recv().await {
            match ev {
                WorkerEvent::Meta { .. } | WorkerEvent::Tokenized { .. } => {}
                WorkerEvent::Tokens(pairs) => {
                    for (tid, piece) in pairs {
                        if first_tok.is_none() {
                            first_tok = Some(t0.elapsed().as_secs_f64());
                        }
                        for pe in parser.feed(tid, &piece) {
                            match pe {
                                ParseEvent::Reasoning(s) => {
                                    if !in_think {
                                        print!("\x1b[2m[thinking] ");
                                        in_think = true;
                                    }
                                    print!("{s}");
                                    io::stdout().flush()?;
                                }
                                ParseEvent::Content(s) => {
                                    if in_think {
                                        println!("\x1b[0m\n");
                                        in_think = false;
                                    }
                                    print!("{s}");
                                    assistant_text.push_str(&s);
                                    io::stdout().flush()?;
                                }
                                ParseEvent::Tool(_, _, _) => {}
                            }
                        }
                    }
                }
                WorkerEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    cached_tokens,
                    decode_s,
                    peak_gb,
                    ..
                } => {
                    if in_think {
                        print!("\x1b[0m");
                    }
                    let tps = if decode_s > 0.0 {
                        completion_tokens as f64 / decode_s
                    } else {
                        0.0
                    };
                    println!(
                        "\n\x1b[90m[{completion_tokens} tok, {tps:.2} tok/s, ttft={:.3}s, prompt={prompt_tokens} (cached={cached_tokens}), peak={peak_gb:.2} GB]\x1b[0m",
                        first_tok.unwrap_or(0.0)
                    );
                    break;
                }
                WorkerEvent::Error { message, .. } => {
                    eprintln!("\nError: {message}");
                    break;
                }
            }
        }
        history.push(json!({"role": "assistant", "content": assistant_text}));
    }
    Ok(())
}
