use crate::parser::{OutputParser, ParseEvent};
use crate::worker::{WorkerClient, WorkerEvent, WorkerRequest};
use anyhow::Result;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::{self, Write};
use std::sync::Arc;
use std::time::Instant;
use uuid::Uuid;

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
            max_tokens,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            cache_prompt: true,
        };

        let t0 = Instant::now();
        let mut first_tok: Option<f64> = None;
        let (_rid, mut rx) = worker.submit(req).await?;
        let mut parser = OutputParser::new(worker.ready.special_ids.clone(), HashSet::new());
        let mut assistant_text = String::new();
        let mut in_think = false;

        while let Some(ev) = rx.recv().await {
            match ev {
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
