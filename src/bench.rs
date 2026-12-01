use crate::telemetry::take_snapshot;
use anyhow::{Context, Result};
use futures::StreamExt;
use serde::Serialize;
use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct ApiBenchRow {
    pub name: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub ttft_s: f64,
    pub total_s: f64,
    pub decode_tok_s: f64,
    pub swap_used_delta_mb: f64,
    pub swapins_delta: u64,
    pub swapouts_delta: u64,
    pub memorystatus_level: i32,
    pub thermal_state: String,
    pub passed: Option<bool>,
}

struct EvalCase {
    name: &'static str,
    prompt: &'static str,
    test_py: Option<&'static str>,
    expected_answer: Option<&'static str>,
}

const EVAL_CASES: &[EvalCase] = &[
    EvalCase {
        name: "code_merge_intervals",
        prompt: "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges all overlapping or adjacent closed intervals and returns them sorted by start. Output ONLY a single Python code block.",
        test_py: Some(
            "assert merge_intervals([]) == []\nassert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]\nassert merge_intervals([(1, 4), (4, 5)]) == [(1, 5)]\n",
        ),
        expected_answer: None,
    },
    EvalCase {
        name: "code_lru_cache",
        prompt: "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` (returning -1 if absent), and `put(self, key: int, value: int) -> None` in O(1) average time. Output ONLY a single Python code block.",
        test_py: Some(
            "c = LRUCache(2)\nc.put(1, 1); c.put(2, 2)\nassert c.get(1) == 1\nc.put(3, 3)\nassert c.get(2) == -1\nc.put(4, 4)\nassert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4\n",
        ),
        expected_answer: None,
    },
    EvalCase {
        name: "code_topo_sort",
        prompt: "Write a Python function `kahn_toposort(n: int, edges: list[tuple[int, int]]) -> list[int]` for a directed graph `0..n-1` where `(u, v)` means `u` before `v`. Return a valid topological order, or `[]` if a cycle exists. Output ONLY a single Python code block.",
        test_py: Some(
            "res = kahn_toposort(4, [(0, 1), (0, 2), (1, 3), (2, 3)])\nassert len(res) == 4 and res.index(0) < res.index(1) < res.index(3) and res.index(0) < res.index(2) < res.index(3)\nassert kahn_toposort(2, [(0, 1), (1, 0)]) == []\n",
        ),
        expected_answer: None,
    },
    EvalCase {
        name: "logic_knights",
        prompt: "Three people A, B, C are each either a knight (always tells truth) or knave (always lies). A says: 'B is a knave.' B says: 'A and C are of the same type.' C says: 'I am a knight.' Determine how many knights there are in total. End with `ANSWER: <integer>`.",
        test_py: None,
        expected_answer: Some("1"),
    },
];

fn extract_python_block(text: &str) -> String {
    let mut best = text.to_string();
    let mut start = 0;
    while let Some(idx) = text[start..].find("```") {
        let abs_start = start + idx + 3;
        let after_fence = text[abs_start..]
            .find('\n')
            .map(|n| abs_start + n + 1)
            .unwrap_or(abs_start);
        if let Some(end_rel) = text[after_fence..].find("```") {
            best = text[after_fence..after_fence + end_rel].to_string();
            start = after_fence + end_rel + 3;
        } else {
            break;
        }
    }
    best
}

fn grade_case(case: &EvalCase, content: &str) -> bool {
    if let Some(test_py) = case.test_py {
        let code = extract_python_block(content);
        let script = format!("{code}\n\n{test_py}\nprint('PASS')\n");
        let Ok(out) = Command::new("python3").arg("-c").arg(script).output() else {
            return false;
        };
        return out.status.success()
            && String::from_utf8_lossy(&out.stdout).contains("PASS");
    }
    if let Some(expected) = case.expected_answer
        && let Some(idx) = content.rfind("ANSWER:") {
            let tail = content[idx + 7..].trim();
            let tok = tail.split_whitespace().next().unwrap_or("");
            return tok == expected;
        }
    false
}

pub async fn stream_chat_request(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    prompt: &str,
    max_tokens: usize,
    effort: &str,
) -> Result<(ApiBenchRow, String)> {
    let before = take_snapshot();
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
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
        .await
        .context("HTTP request failed")?;
    if !resp.status().is_success() {
        let st = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        anyhow::bail!("HTTP {st}: {txt}");
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut ttft: Option<f64> = None;
    let mut content = String::new();
    let mut pt = 0usize;
    let mut ct = 0usize;
    let mut cached = 0usize;

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim().to_string();
            buf.drain(..=pos);
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let Ok(obj) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if let Some(delta) = obj
                .get("choices")
                .and_then(|c| c.get(0))
                .and_then(|c| c.get("delta"))
                && (delta.get("content").is_some() || delta.get("reasoning_content").is_some()) {
                    if ttft.is_none() {
                        ttft = Some(t0.elapsed().as_secs_f64());
                    }
                    if let Some(s) = delta.get("content").and_then(|v| v.as_str()) {
                        content.push_str(s);
                    }
                }
            if let Some(u) = obj.get("usage") {
                pt = u.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                ct = u.get("completion_tokens").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                cached = u
                    .get("prompt_tokens_details")
                    .and_then(|d| d.get("cached_tokens"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
            }
        }
    }

    let total_s = t0.elapsed().as_secs_f64();
    let ttft_s = ttft.unwrap_or(total_s);
    let decode_s = (total_s - ttft_s).max(1e-6);
    let decode_tok_s = if ct > 1 {
        ((ct - 1) as f64 / decode_s * 100.0).round() / 100.0
    } else {
        0.0
    };
    let after = take_snapshot();

    let row = ApiBenchRow {
        name: String::new(),
        prompt_tokens: pt,
        completion_tokens: ct,
        cached_tokens: cached,
        ttft_s: (ttft_s * 1000.0).round() / 1000.0,
        total_s: (total_s * 1000.0).round() / 1000.0,
        decode_tok_s,
        swap_used_delta_mb: ((after.swap_used_mb - before.swap_used_mb) * 100.0).round() / 100.0,
        swapins_delta: after.swapins.saturating_sub(before.swapins),
        swapouts_delta: after.swapouts.saturating_sub(before.swapouts),
        memorystatus_level: after.memorystatus_level,
        thermal_state: format!("{} ({})", after.thermal_label, after.thermal_code),
        passed: None,
    };
    Ok((row, content))
}

pub async fn run_http_benchmark(
    base_url: &str,
    model: &str,
    out_path: &Path,
) -> Result<Vec<ApiBenchRow>> {
    let client = reqwest::Client::new();
    let mut rows = Vec::new();

    // 1. Warmup + Cold/Warm + Prefix Cache test (>= 320 token shared block so PagedInklingPool blocks align cleanly)
    let code_prompt = "Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq, with type hints.";
    let (mut warm, _) =
        stream_chat_request(&client, base_url, model, code_prompt, 256, "medium").await?;
    warm.name = "warm_code_256".to_string();
    println!(
        "[api {:22}] ttft={:.3}s tok={} decode={:.2} tok/s swap_d={:.1}MB so={} therm={}",
        warm.name,
        warm.ttft_s,
        warm.completion_tokens,
        warm.decode_tok_s,
        warm.swap_used_delta_mb,
        warm.swapouts_delta,
        warm.thermal_state
    );
    rows.push(warm);

    // 2. Two passes over a shared >320-token prefix to verify PagedInklingPool KV prefix cache hits
    let shared_repo_ctx = "Module architecture notes: ".to_string()
        + &"Use non-blocking async I/O, bounded queues, zero-copy slices, explicit error propagation, and clean resource teardown across all handlers. ".repeat(16);
    let prefix_p1 = format!("{shared_repo_ctx}\nQuestion 1: Summarize rule 1 in one sentence.");
    let prefix_p2 = format!("{shared_repo_ctx}\nQuestion 2: Summarize rule 2 in one sentence.");
    let _ = stream_chat_request(&client, base_url, model, &prefix_p1, 64, "low").await?;
    let (mut cached_run, _) =
        stream_chat_request(&client, base_url, model, &prefix_p2, 256, "low").await?;
    cached_run.name = "prefix_cached_256".to_string();
    println!(
        "[api {:22}] ttft={:.3}s cached={} tok={} decode={:.2} tok/s",
        cached_run.name,
        cached_run.ttft_s,
        cached_run.cached_tokens,
        cached_run.completion_tokens,
        cached_run.decode_tok_s
    );
    rows.push(cached_run);

    // 3. Executable coding & reasoning evals
    for case in EVAL_CASES {
        let (mut r, content) =
            stream_chat_request(&client, base_url, model, case.prompt, 1024, "medium").await?;
        let ok = grade_case(case, &content);
        r.name = case.name.to_string();
        r.passed = Some(ok);
        println!(
            "[eval {:22}] passed={ok} ttft={:.3}s tok={} decode={:.2} tok/s",
            r.name, r.ttft_s, r.completion_tokens, r.decode_tok_s
        );
        rows.push(r);
    }

    std::fs::write(out_path, serde_json::to_string_pretty(&rows)?)?;
    println!("Wrote {}", out_path.display());
    Ok(rows)
}
