use crate::parser::SpecialTokenIds;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, mpsc};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct WorkerConfig {
    pub python_bin: PathBuf,
    pub worker_script: PathBuf,
    pub model_dir: PathBuf,
    pub drafter_file: PathBuf,
    pub kv_mode: String,
    pub trim_blen: bool,
    pub context: usize,
    pub max_batch: usize,
    pub dspark_max_batch: usize,
    pub dspark_draft_len: usize,
    pub prefill_step: usize,
    pub reasoning_effort: String,
    pub max_thinking_tokens: Option<usize>,
    pub no_warmup: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WorkerReady {
    pub load_s: f64,
    pub mpp: bool,
    pub active_gb: f64,
    pub kv_mode: String,
    pub special_ids: SpecialTokenIds,
}

#[derive(Debug, Clone)]
pub enum WorkerEvent {
    Meta {
        prompt_tokens: usize,
        cached_tokens: usize,
        #[allow(dead_code)]
        prompt_s: f64,
    },
    Tokens(Vec<(i64, String)>),
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        cached_tokens: usize,
        #[allow(dead_code)]
        prompt_s: f64,
        decode_s: f64,
        #[allow(dead_code)]
        active_gb: f64,
        peak_gb: f64,
    },
    Error {
        status: u16,
        message: String,
    },
}

#[derive(Debug, Serialize)]
pub struct WorkerRequest {
    pub id: String,
    pub messages: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_limit: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_thinking_tokens: Option<usize>,
    pub max_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub cache_prompt: bool,
}

pub struct WorkerClient {
    pub ready: WorkerReady,
    socket_path: PathBuf,
    writer: Arc<Mutex<tokio::net::unix::OwnedWriteHalf>>,
    pending: Arc<Mutex<HashMap<String, mpsc::UnboundedSender<WorkerEvent>>>>,
    child: Mutex<Option<Child>>,
}

impl WorkerClient {
    pub async fn spawn(cfg: &WorkerConfig) -> Result<Arc<Self>> {
        let sock = std::env::temp_dir().join(format!("inkling-m5-{}.sock", std::process::id()));
        if sock.exists() {
            let _ = std::fs::remove_file(&sock);
        }

        let mut cmd = Command::new(&cfg.python_bin);
        cmd.arg(&cfg.worker_script)
            .arg("--socket")
            .arg(&sock)
            .arg("--model-dir")
            .arg(&cfg.model_dir)
            .arg("--drafter-file")
            .arg(&cfg.drafter_file)
            .arg("--context")
            .arg(cfg.context.to_string())
            .arg("--max-batch")
            .arg(cfg.max_batch.to_string())
            .arg("--dspark-max-batch")
            .arg(cfg.dspark_max_batch.to_string())
            .arg("--dspark-draft-len")
            .arg(cfg.dspark_draft_len.to_string())
            .arg("--prefill-step")
            .arg(cfg.prefill_step.to_string())
            .arg("--reasoning-effort")
            .arg(&cfg.reasoning_effort);
        if let Some(mtt) = cfg.max_thinking_tokens {
            cmd.arg("--max-thinking-tokens").arg(mtt.to_string());
        }
        if cfg.no_warmup {
            cmd.arg("--no-warmup");
        }
        cmd.env("LAMQ_GLOBAL_KV", &cfg.kv_mode);
        cmd.env("LAMQ_DRAFTER_TRIM_BLEN", if cfg.trim_blen { "1" } else { "0" });
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.stdout(Stdio::piped()).stderr(Stdio::inherit());

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "Failed to spawn worker {} {}",
                cfg.python_bin.display(),
                cfg.worker_script.display()
            )
        })?;

        let stdout = child.stdout.take().context("Worker stdout missing")?;
        let mut reader = BufReader::new(stdout);
        let mut ready_line = String::new();
        loop {
            ready_line.clear();
            let n = reader.read_line(&mut ready_line).await?;
            if n == 0 {
                bail!("MLX worker exited before emitting ready event");
            }
            if let Ok(val) = serde_json::from_str::<Value>(&ready_line) {
                if val.get("event").and_then(|v| v.as_str()) == Some("ready") {
                    break;
                }
            } else {
                let trimmed = ready_line.trim();
                if !trimmed.is_empty() {
                    tracing::warn!("[worker-init] {trimmed}");
                }
            }
        }
        let ready: WorkerReady =
            serde_json::from_str(&ready_line).context("Invalid worker ready JSON")?;

        let stream = UnixStream::connect(&sock)
            .await
            .with_context(|| format!("Failed connecting to UDS {}", sock.display()))?;
        let (read_half, write_half) = stream.into_split();

        let pending: Arc<Mutex<HashMap<String, mpsc::UnboundedSender<WorkerEvent>>>> =
            Arc::new(Mutex::new(HashMap::new()));
        let pending_reader = Arc::clone(&pending);

        tokio::spawn(async move {
            let mut lines = BufReader::new(read_half).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(val) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                let Some(rid) = val.get("id").and_then(|v| v.as_str()) else {
                    continue;
                };
                let ev_name = val.get("event").and_then(|v| v.as_str()).unwrap_or("");
                let parsed = match ev_name {
                    "meta" => Some(WorkerEvent::Meta {
                        prompt_tokens: val.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0)
                            as usize,
                        cached_tokens: val.get("cached_tokens").and_then(|v| v.as_u64()).unwrap_or(0)
                            as usize,
                        prompt_s: val.get("prompt_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    }),
                    "tokens" => {
                        let mut toks = Vec::new();
                        if let Some(arr) = val.get("tokens").and_then(|v| v.as_array()) {
                            for item in arr {
                                if let Some(pair) = item.as_array()
                                    && pair.len() >= 2 {
                                        let tid = pair[0].as_i64().unwrap_or(0);
                                        let s = pair[1].as_str().unwrap_or("").to_string();
                                        toks.push((tid, s));
                                    }
                            }
                        }
                        Some(WorkerEvent::Tokens(toks))
                    }
                    "done" => Some(WorkerEvent::Done {
                        finish_reason: val
                            .get("finish_reason")
                            .and_then(|v| v.as_str())
                            .unwrap_or("stop")
                            .to_string(),
                        prompt_tokens: val.get("prompt_tokens").and_then(|v| v.as_u64()).unwrap_or(0)
                            as usize,
                        completion_tokens: val
                            .get("completion_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as usize,
                        cached_tokens: val.get("cached_tokens").and_then(|v| v.as_u64()).unwrap_or(0)
                            as usize,
                        prompt_s: val.get("prompt_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
                        decode_s: val.get("decode_s").and_then(|v| v.as_f64()).unwrap_or(0.0),
                        active_gb: val.get("active_gb").and_then(|v| v.as_f64()).unwrap_or(0.0),
                        peak_gb: val.get("peak_gb").and_then(|v| v.as_f64()).unwrap_or(0.0),
                    }),
                    "error" => Some(WorkerEvent::Error {
                        status: val.get("status").and_then(|v| v.as_u64()).unwrap_or(500) as u16,
                        message: val
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("worker error")
                            .to_string(),
                    }),
                    _ => None,
                };
                if let Some(ev) = parsed {
                    let is_terminal = matches!(ev, WorkerEvent::Done { .. } | WorkerEvent::Error { .. });
                    let mut map = pending_reader.lock().await;
                    if let Some(tx) = map.get(rid) {
                        let _ = tx.send(ev);
                    }
                    if is_terminal {
                        map.remove(rid);
                    }
                }
            }
        });

        Ok(Arc::new(Self {
            ready,
            socket_path: sock,
            writer: Arc::new(Mutex::new(write_half)),
            pending,
            child: Mutex::new(Some(child)),
        }))
    }

    pub async fn submit(
        &self,
        mut req: WorkerRequest,
    ) -> Result<(String, mpsc::UnboundedReceiver<WorkerEvent>)> {
        if req.id.is_empty() {
            req.id = Uuid::new_v4().simple().to_string();
        }
        let rid = req.id.clone();
        let (tx, rx) = mpsc::unbounded_channel();
        self.pending.lock().await.insert(rid.clone(), tx);

        let line = format!("{}\n", serde_json::to_string(&req)?);
        let mut w = self.writer.lock().await;
        if let Err(e) = w.write_all(line.as_bytes()).await {
            self.pending.lock().await.remove(&rid);
            return Err(e.into());
        }
        Ok((rid, rx))
    }

    pub async fn cancel(&self, rid: &str) {
        self.pending.lock().await.remove(rid);
        if let Ok(json_str) = serde_json::to_string(&serde_json::json!({"id": rid, "event": "cancel"})) {
            let line = format!("{json_str}\n");
            let mut w = self.writer.lock().await;
            let _ = w.write_all(line.as_bytes()).await;
        }
    }

    pub async fn shutdown(&self) {
        let mut guard = self.child.lock().await;
        if let Some(mut c) = guard.take() {
            let _ = c.kill().await;
            let _ = c.wait().await;
        }
        if self.socket_path.exists() {
            let _ = std::fs::remove_file(&self.socket_path);
        }
    }
}

pub fn find_python_bin(override_path: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = override_path {
        if p.exists() {
            return Ok(p.to_path_buf());
        }
        bail!("Specified --python not found: {}", p.display());
    }
    if let Ok(env_p) = std::env::var("INKLING_PYTHON") {
        let p = PathBuf::from(env_p);
        if p.exists() {
            return Ok(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let candidates = [
        PathBuf::from(".venv/bin/python"),
        PathBuf::from(&home).join(".gemini/antigravity/scratch/inkling2-mini-m5/.venv/bin/python"),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    bail!("No ARM64 .venv python with lookatmyquant found. Run scripts/setup.sh first.")
}

pub fn find_worker_script() -> Result<PathBuf> {
    let local = PathBuf::from("worker/inkling_worker.py");
    if local.exists() {
        return Ok(std::fs::canonicalize(&local).unwrap_or(local));
    }
    if let Ok(exe) = std::env::current_exe() {
        let resolved = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = resolved.parent() {
            for anc in dir.ancestors() {
                let p = anc.join("worker/inkling_worker.py");
                if p.exists() {
                    return Ok(p);
                }
            }
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("worker/inkling_worker.py");
    if manifest.exists() {
        return Ok(manifest);
    }
    bail!("worker/inkling_worker.py not found")
}
