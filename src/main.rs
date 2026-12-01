mod api;
mod api_types;
mod bench;
mod chat;
mod hf;
mod install;
mod parser;
mod telemetry;
mod worker;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::net::TcpListener;

#[derive(Parser)]
#[command(
    name = "inkling",
    about = "Rust API gateway, CLI, telemetry, and benchmark runner for Inkling 2 Mini on Apple M5 MLX"
)]
struct Cli {
    #[arg(long, default_value = hf::DEFAULT_MODEL_REPO)]
    model: String,
    #[arg(long, default_value = hf::DEFAULT_DRAFTER_REPO)]
    drafter_repo: String,
    #[arg(long, default_value = hf::DEFAULT_DRAFTER_FILE)]
    drafter_file: String,
    #[arg(long)]
    python: Option<PathBuf>,
    #[arg(long, default_value = "q4")]
    kv: String,
    #[arg(long, default_value_t = true)]
    trim_blen: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the OpenAI (/v1/chat/completions, /v1/responses) and Anthropic (/v1/messages) HTTP API
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long, default_value = "inkling-2-mini")]
        model_id: String,
        #[arg(long, default_value = "65536", value_parser = install::parse_context_spec)]
        context: usize,
        #[arg(long, default_value_t = 4)]
        max_batch: usize,
        #[arg(long, default_value_t = 4)]
        dspark_max_batch: usize,
        #[arg(long, default_value_t = 4)]
        dspark_draft_len: usize,
        #[arg(long, default_value_t = 256)]
        prefill_step: usize,
        #[arg(long, default_value = "medium")]
        reasoning_effort: String,
        #[arg(long)]
        max_thinking_tokens: Option<usize>,
        #[arg(long)]
        no_repeat_guard: bool,
        #[arg(long)]
        no_warmup: bool,
    },
    /// Interactive streaming terminal chat REPL (reuses running daemon if healthy)
    Chat {
        #[arg(long, default_value = "65536", value_parser = install::parse_context_spec)]
        context: usize,
        #[arg(long, default_value_t = 2048)]
        max_tokens: usize,
        #[arg(long, default_value = "low")]
        reasoning_effort: String,
        #[arg(long)]
        max_thinking_tokens: Option<usize>,
        #[arg(long, default_value_t = 8080)]
        port: u16,
    },
    /// Benchmark a running OpenAI-compatible localhost server or spawn one automatically
    Bench {
        #[arg(long)]
        url: Option<String>,
        #[arg(long, default_value = "inkling-2-mini")]
        model_id: String,
        #[arg(long, default_value = "bench/results/latest_api_ab.json")]
        out: PathBuf,
    },
    /// Verify Apple M5 hardware, HF global cache, Python MLX environment, and thermal/swap state
    Doctor,
    /// Interactive fail-safe installer: downloads weights, builds API service, and wires Pi coding harness
    Install(install::InstallArgs),
    /// Manage the macOS LaunchAgent background API server (`dev.inkling.m5`)
    Service {
        #[command(subcommand)]
        cmd: install::ServiceCmd,
    },
    /// Launch Pi (`@earendil-works/pi-coding-agent`), the ultra-lean ~1K-token harness ideal for local models
    Pi(install::PiArgs),
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "inkling_m5=info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Doctor => {
            let snap = telemetry::take_snapshot();
            let model_dir = hf::resolve_cached_snapshot(&cli.model)?;
            let drafter_file = hf::resolve_cached_drafter(&cli.drafter_repo, &cli.drafter_file)?;
            let py = worker::find_python_bin(cli.python.as_deref())?;
            let worker_script = worker::find_worker_script()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "cpu_brand": snap.cpu_brand,
                    "mem_total_gb": snap.mem_total_gb,
                    "thermal_state": format!("{} ({})", snap.thermal_label, snap.thermal_code),
                    "swap_used_mb": snap.swap_used_mb,
                    "swap_total_mb": snap.swap_total_mb,
                    "memory_pressure": snap.memory_pressure,
                    "memorystatus_level": snap.memorystatus_level,
                    "model_dir": model_dir,
                    "drafter_file": drafter_file,
                    "python_bin": py,
                    "worker_script": worker_script,
                }))?
            );
            Ok(())
        }
        Cmd::Install(args) => install::run_install(args).await,
        Cmd::Service { cmd } => install::run_service(cmd).await,
        Cmd::Pi(args) => install::run_pi(args).await,
        Cmd::Serve {
            host,
            port,
            model_id,
            context,
            max_batch,
            dspark_max_batch,
            dspark_draft_len,
            prefill_step,
            reasoning_effort,
            max_thinking_tokens,
            no_repeat_guard,
            no_warmup,
        } => {
            let model_dir = hf::resolve_cached_snapshot(&cli.model)?;
            let drafter_file = hf::resolve_cached_drafter(&cli.drafter_repo, &cli.drafter_file)?;
            let cfg = worker::WorkerConfig {
                python_bin: worker::find_python_bin(cli.python.as_deref())?,
                worker_script: worker::find_worker_script()?,
                model_dir,
                drafter_file,
                kv_mode: cli.kv,
                trim_blen: cli.trim_blen,
                context,
                max_batch,
                dspark_max_batch,
                dspark_draft_len,
                prefill_step,
                reasoning_effort: reasoning_effort.clone(),
                max_thinking_tokens,
                no_warmup,
            };
            let w = worker::WorkerClient::spawn(&cfg).await?;
            tracing::info!(
                "Worker ready in {:.2}s (mpp={}, kv={}, active={:.2} GB)",
                w.ready.load_s,
                w.ready.mpp,
                w.ready.kv_mode,
                w.ready.active_gb
            );

            let state = api::AppState {
                worker: Arc::clone(&w),
                model_id: model_id.clone(),
                default_effort: reasoning_effort,
                repeat_guard: !no_repeat_guard,
            };
            let app = api::router(state);
            let listener = TcpListener::bind((host.as_str(), port)).await?;
            tracing::info!("Listening on http://{host}:{port}/v1 (model={model_id})");

            let shutdown_w = Arc::clone(&w);
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let mut sigterm = tokio::signal::unix::signal(
                        tokio::signal::unix::SignalKind::terminate(),
                    )
                    .ok();
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {}
                        _ = async {
                            if let Some(ref mut s) = sigterm {
                                s.recv().await;
                            } else {
                                std::future::pending::<()>().await;
                            }
                        } => {}
                    }
                    shutdown_w.shutdown().await;
                })
                .await?;
            Ok(())
        }
        Cmd::Chat {
            context,
            max_tokens,
            reasoning_effort,
            max_thinking_tokens,
            port,
        } => {
            let url = format!("http://127.0.0.1:{port}");
            if let Ok(resp) = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(2))
                .build()?
                .get(format!("{url}/health"))
                .send()
                .await
                && resp.status().is_success() {
                    return chat::run_http_chat_repl(&url, reasoning_effort, max_tokens).await;
                }
            let model_dir = hf::resolve_cached_snapshot(&cli.model)?;
            let drafter_file = hf::resolve_cached_drafter(&cli.drafter_repo, &cli.drafter_file)?;
            let cfg = worker::WorkerConfig {
                python_bin: worker::find_python_bin(cli.python.as_deref())?,
                worker_script: worker::find_worker_script()?,
                model_dir,
                drafter_file,
                kv_mode: cli.kv,
                trim_blen: cli.trim_blen,
                context,
                max_batch: 1,
                dspark_max_batch: 1,
                dspark_draft_len: 4,
                prefill_step: 512,
                reasoning_effort: reasoning_effort.clone(),
                max_thinking_tokens,
                no_warmup: false,
            };
            let w = worker::WorkerClient::spawn(&cfg).await?;
            let res = chat::run_chat_repl(Arc::clone(&w), reasoning_effort, max_tokens).await;
            w.shutdown().await;
            res
        }
        Cmd::Bench { url, model_id, out } => {
            if let Some(u) = url {
                bench::run_http_benchmark(&u, &model_id, &out).await?;
                return Ok(());
            }
            let model_dir = hf::resolve_cached_snapshot(&cli.model)?;
            let drafter_file = hf::resolve_cached_drafter(&cli.drafter_repo, &cli.drafter_file)?;
            let cfg = worker::WorkerConfig {
                python_bin: worker::find_python_bin(cli.python.as_deref())?,
                worker_script: worker::find_worker_script()?,
                model_dir,
                drafter_file,
                kv_mode: cli.kv,
                trim_blen: cli.trim_blen,
                context: 65536,
                max_batch: 4,
                dspark_max_batch: 4,
                dspark_draft_len: 4,
                prefill_step: 256,
                reasoning_effort: "medium".to_string(),
                max_thinking_tokens: Some(960),
                no_warmup: false,
            };
            let w = worker::WorkerClient::spawn(&cfg).await?;
            let state = api::AppState {
                worker: Arc::clone(&w),
                model_id: model_id.clone(),
                default_effort: "medium".to_string(),
                repeat_guard: true,
            };
            let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
            let port = listener.local_addr()?.port();
            let app = api::router(state);
            let srv_handle = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            let base_url = format!("http://127.0.0.1:{port}");
            let res = bench::run_http_benchmark(&base_url, &model_id, &out).await;
            srv_handle.abort();
            w.shutdown().await;
            res?;
            Ok(())
        }
    }
}
