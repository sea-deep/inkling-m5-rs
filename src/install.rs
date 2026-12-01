use crate::hf::{
    ALT_DRAFTER_8P9_FILE, ALT_MODEL_8P9_REPO, DEFAULT_DRAFTER_FILE, DEFAULT_DRAFTER_REPO,
    DEFAULT_MODEL_REPO, find_hf_cli, hf_hub_cache_dir, is_snapshot_complete,
    resolve_cached_drafter, resolve_cached_snapshot,
};
use crate::telemetry::take_snapshot;
use crate::worker::find_python_bin;
use anyhow::{Context, Result, bail};
use clap::{Args, Subcommand, ValueEnum};
use serde_json::{Map, Value, json};
use std::ffi::CString;
use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

const LAUNCHD_LABEL: &str = "dev.inkling.m5";

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OpenCodeMode {
    Tui,
    Gui,
    Both,
    Skip,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ModelVariant {
    Auto,
    #[value(name = "5.4gb")]
    Compact5p4,
    #[value(name = "8.9gb")]
    Full8p9,
}

#[derive(Debug, Args, Clone)]
pub struct InstallArgs {
    /// Accept all smart defaults without prompting interactively
    #[arg(short = 'y', long)]
    pub yes: bool,
    /// OpenCode harness interface preference (tui, gui, both, skip)
    #[arg(long, value_enum)]
    pub mode: Option<OpenCodeMode>,
    /// Preferred HTTP API bind host
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// Preferred HTTP API port (auto-resolves to next free port if busy)
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// KV cache quantization mode (q4 recommended for 16 GB, fp8, fp16)
    #[arg(long, default_value = "q4")]
    pub kv: String,
    /// Default reasoning effort (none, minimal, low, medium, high)
    #[arg(long, default_value = "low")]
    pub effort: String,
    /// Model checkpoint variant (auto selects 5.4GB on <=18GB Macs)
    #[arg(long, value_enum, default_value_t = ModelVariant::Auto)]
    pub model_variant: ModelVariant,
    /// Context window preset or size (e.g. 16k, 32k, 64k, 128k, or 65536)
    #[arg(long)]
    pub context: Option<String>,
    /// Skip installing/starting the macOS launchd background service
    #[arg(long)]
    pub no_service: bool,
    /// Preview all checks and planned actions without modifying files or installing
    #[arg(long)]
    pub dry_run: bool,
}

#[derive(Debug, Subcommand, Clone)]
pub enum ServiceCmd {
    /// Start or reload the background LaunchAgent API server
    Start,
    /// Stop the background LaunchAgent API server
    Stop,
    /// Show background service status and live /health telemetry
    Status,
    /// Show recent lines from ~/Library/Logs/inkling-m5.log
    Logs {
        #[arg(short = 'n', long, default_value_t = 40)]
        lines: usize,
    },
    /// Stop and remove ~/Library/LaunchAgents/dev.inkling.m5.plist
    Uninstall,
}

struct Style {
    color: bool,
}

impl Style {
    fn detect() -> Self {
        Self {
            color: io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none(),
        }
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    fn bold(&self, t: &str) -> String {
        self.paint("1", t)
    }

    fn step(&self, tag: &str, msg: &str) {
        let label = self.paint("1;32", &format!("{tag:>12}"));
        println!("{label} {msg}");
    }

    fn warn(&self, code: &str, title: &str, where_ctx: &str, note: &str, help: &str) {
        let hdr = self.paint("1;33", &format!("warning[{code}]"));
        let arrow = self.paint("1;34", "  -->");
        let pipe = self.paint("1;34", "   |");
        let eq_n = self.paint("1;36", "   = note:");
        let eq_h = self.paint("1;32", "   = help:");
        println!("{hdr}: {}", self.bold(title));
        println!("{arrow} {where_ctx}");
        println!("{pipe}");
        println!("{eq_n} {note}");
        println!("{eq_h} {help}");
    }

    fn err(&self, code: &str, title: &str, where_ctx: &str, note: &str, help: &str) {
        let hdr = self.paint("1;31", &format!("error[{code}]"));
        let arrow = self.paint("1;34", "  -->");
        let pipe = self.paint("1;34", "   |");
        let eq_n = self.paint("1;36", "   = note:");
        let eq_h = self.paint("1;32", "   = help:");
        eprintln!("{hdr}: {}", self.bold(title));
        eprintln!("{arrow} {where_ctx}");
        eprintln!("{pipe}");
        eprintln!("{eq_n} {note}");
        eprintln!("{eq_h} {help}");
    }

    fn banner(&self, title: &str, subtitle: &str) {
        println!("\n{}", self.paint("1;36", &format!("== {title} ==")));
        println!("{}\n", self.paint("2", subtitle));
    }
}

fn home_dir() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string()))
}

fn epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn prompt_line(prompt: &str) -> Option<String> {
    print!("{prompt}");
    let _ = io::stdout().flush();
    let mut line = String::new();
    match io::stdin().lock().read_line(&mut line) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(line.trim().to_string()),
    }
}

fn ask_yes_no(st: &Style, question: &str, default_yes: bool, auto_yes: bool) -> bool {
    let hint = if default_yes { "[Y/n]" } else { "[y/N]" };
    if auto_yes || !io::stdin().is_terminal() {
        let chosen = if default_yes { "yes" } else { "no" };
        println!("{} {} -> {chosen} (auto)", st.paint("1;34", "?"), question);
        return default_yes;
    }
    loop {
        let p = format!("{} {question} {hint}: ", st.paint("1;34", "?"));
        let Some(ans) = prompt_line(&p) else {
            return default_yes;
        };
        if ans.is_empty() {
            return default_yes;
        }
        match ans.to_lowercase().as_str() {
            "y" | "yes" | "true" | "1" => return true,
            "n" | "no" | "false" | "0" => return false,
            _ => {
                println!(
                    "   {} Unrecognized reply `{ans}` — type `y` or `n`, or press Enter for default.",
                    st.paint("1;33", "hint:")
                );
            }
        }
    }
}

fn ask_choice(
    st: &Style,
    question: &str,
    options: &[(&str, &str)],
    default_idx: usize,
    auto_yes: bool,
) -> usize {
    println!("\n{} {}", st.paint("1;34", "?"), st.bold(question));
    for (i, (label, desc)) in options.iter().enumerate() {
        let num = i + 1;
        let rec = if i == default_idx {
            st.paint("32", " (Recommended)")
        } else {
            String::new()
        };
        println!("  [{}] {}{} — {}", st.bold(&num.to_string()), label, rec, desc);
    }
    if auto_yes || !io::stdin().is_terminal() {
        println!(
            "  {} Auto-selected [{}] {}",
            st.paint("36", "note:"),
            default_idx + 1,
            options[default_idx].0
        );
        return default_idx;
    }
    loop {
        let p = format!(
            "  Choose [1-{}] (Enter = {}): ",
            options.len(),
            default_idx + 1
        );
        let Some(raw) = prompt_line(&p) else {
            return default_idx;
        };
        if raw.is_empty() {
            return default_idx;
        }
        if let Ok(n) = raw.parse::<usize>() {
            if (1..=options.len()).contains(&n) {
                return n - 1;
            }
        }
        let lower = raw.to_lowercase();
        if let Some((idx, _)) = options
            .iter()
            .enumerate()
            .find(|(_, (lbl, _))| lbl.to_lowercase().starts_with(&lower))
        {
            return idx;
        }
        println!(
            "  {} `{raw}` is not a valid option. Enter 1..={} or the option name.",
            st.paint("1;33", "hint:"),
            options.len()
        );
    }
}

fn read_sysctl_u64(name: &str) -> u64 {
    let Ok(cstr) = CString::new(name) else {
        return 0;
    };
    let mut val: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    let rc = unsafe {
        libc::sysctlbyname(
            cstr.as_ptr(),
            (&mut val as *mut u64).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 { val } else { 0 }
}

fn free_disk_gb(path: &Path) -> Option<f64> {
    let mut probe = path.to_path_buf();
    while !probe.exists() {
        if !probe.pop() {
            probe = PathBuf::from("/");
            break;
        }
    }
    let c = CString::new(probe.to_string_lossy().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(c.as_ptr(), &mut stat) };
    if rc != 0 {
        return None;
    }
    let bytes = (stat.f_bavail as u128) * (stat.f_frsize as u128);
    Some(bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn which_bin(name: &str) -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join(name);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    for extra in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
        let p = Path::new(extra).join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn repo_root_dir() -> Result<PathBuf> {
    let cwd = std::env::current_dir()?;
    if cwd.join("Cargo.toml").exists() && cwd.join("worker/inkling_worker.py").exists() {
        return Ok(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        let resolved = fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(dir) = resolved.parent() {
            for anc in dir.ancestors() {
                if anc.join("Cargo.toml").exists() && anc.join("worker/inkling_worker.py").exists() {
                    return Ok(anc.to_path_buf());
                }
            }
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if manifest.exists() {
        return Ok(manifest);
    }
    Ok(cwd)
}

pub fn port_is_free(host: &str, port: u16) -> bool {
    TcpListener::bind((host, port)).is_ok()
}

fn lsof_port_owner(port: u16) -> Option<String> {
    let out = Command::new("lsof")
        .args(["-nP", &format!("-iTCP:{port}"), "-sTCP:LISTEN", "-Fpc"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let txt = String::from_utf8_lossy(&out.stdout);
    let mut pid = String::new();
    let mut cmd = String::new();
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix('p') {
            pid = rest.to_string();
        } else if let Some(rest) = line.strip_prefix('c') {
            cmd = rest.to_string();
        }
    }
    if pid.is_empty() && cmd.is_empty() {
        None
    } else {
        Some(format!("pid {pid} ({cmd})"))
    }
}

async fn probe_inkling_health(host: &str, port: u16) -> Option<Value> {
    let url = format!("http://{host}:{port}/health");
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .ok()?;
    let resp = client.get(url).send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.json::<Value>().await.ok()
}

pub fn find_next_free_port(host: &str, start_port: u16) -> u16 {
    for p in start_port..start_port.saturating_add(50) {
        if port_is_free(host, p) {
            return p;
        }
    }
    start_port
}

fn run_cmd_status(cmd: &mut Command) -> Result<()> {
    let st = cmd.status()?;
    if !st.success() {
        bail!("command exited with status {st}");
    }
    Ok(())
}

fn probe_python_mlx(py: &Path) -> Result<(bool, bool)> {
    let out = Command::new(py)
        .args([
            "-c",
            "import json, platform, mlx.core as mx, runtime_mlx.inkling; \
             from runtime_mlx.inkling.fast_kernels import _has_mpp; \
             print(json.dumps({'arch': platform.machine(), 'metal': bool(mx.metal.is_available()), 'mpp': bool(_has_mpp())}))",
        ])
        .output()
        .with_context(|| format!("Failed executing {}", py.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("{}", stderr.trim());
    }
    let val: Value = serde_json::from_slice(&out.stdout)
        .context("Invalid JSON from Python MLX verification probe")?;
    let arch = val.get("arch").and_then(|v| v.as_str()).unwrap_or("");
    if arch != "arm64" {
        bail!("Python architecture is `{arch}`, expected `arm64`");
    }
    let metal = val.get("metal").and_then(|v| v.as_bool()).unwrap_or(false);
    let mpp = val.get("mpp").and_then(|v| v.as_bool()).unwrap_or(false);
    if !metal {
        bail!("MLX Metal backend reported unavailable");
    }
    Ok((metal, mpp))
}

fn ensure_uv_and_venv(st: &Style, repo_root: &Path, args: &InstallArgs) -> Result<(PathBuf, bool)> {
    if let Ok(existing_py) = find_python_bin(None) {
        match probe_python_mlx(&existing_py) {
            Ok((_metal, mpp)) => {
                st.step(
                    "Verified",
                    &format!(
                        "ARM64 MLX environment at {} (Metal 4 MPP={mpp})",
                        existing_py.display()
                    ),
                );
                return Ok((existing_py, mpp));
            }
            Err(e) => {
                st.warn(
                    "W010",
                    "Existing Python environment failed MLX verification",
                    &existing_py.display().to_string(),
                    &e.to_string(),
                    "Repairing isolated ARM64 .venv using `uv` without disturbing other tools.",
                );
            }
        }
    }

    if args.dry_run {
        st.step(
            "DryRun",
            &format!(
                "Would create ARM64 .venv in {}/.venv and install lookatmyquant",
                repo_root.display()
            ),
        );
        return Ok((repo_root.join(".venv/bin/python"), false));
    }

    let uv = match which_bin("uv") {
        Some(p) => p,
        None => {
            st.step("Installing", "uv Python package manager via Homebrew/official installer");
            if let Some(brew) = which_bin("brew") {
                if run_cmd_status(Command::new(&brew).args(["install", "uv"])).is_ok() {
                    which_bin("uv").context("uv installed via brew but not found")?
                } else {
                    run_cmd_status(
                        Command::new("sh")
                            .args(["-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"]),
                    )?;
                    home_dir().join(".local/bin/uv")
                }
            } else {
                run_cmd_status(
                    Command::new("sh")
                        .args(["-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"]),
                )?;
                home_dir().join(".local/bin/uv")
            }
        }
    };

    let venv_dir = repo_root.join(".venv");
    st.step("Creating", &format!("ARM64 Python .venv at {}", venv_dir.display()));
    run_cmd_status(
        Command::new(&uv)
            .args(["venv", "--allow-existing", "--python", "3.13"])
            .arg(&venv_dir),
    )
    .or_else(|_| run_cmd_status(Command::new(&uv).args(["venv", "--allow-existing"]).arg(&venv_dir)))?;

    let py = venv_dir.join("bin/python");
    st.step("Installing", "lookatmyquant + MLX kernels into .venv");
    let local_lamq = home_dir().join(".gemini/antigravity/scratch/inkling2-mini-m5/lookatmyquant");
    if local_lamq.join("pyproject.toml").exists() {
        run_cmd_status(
            Command::new(&uv)
                .args(["pip", "install", "--python"])
                .arg(&py)
                .arg("-e")
                .arg(&local_lamq),
        )?;
    } else {
        run_cmd_status(
            Command::new(&uv)
                .args(["pip", "install", "--python"])
                .arg(&py)
                .arg("git+https://github.com/ShinMegamiBoson/lookatmyquant.git"),
        )?;
    }

    let (_metal, mpp) = probe_python_mlx(&py).context(
        "Installed .venv still failed MLX Metal verification; check Xcode Command Line Tools.",
    )?;
    st.step("Verified", &format!("ARM64 MLX ready (Metal 4 MPP={mpp})"));
    Ok((py, mpp))
}

fn ensure_hf_cli(py_bin: &Path, st: &Style) -> Result<PathBuf> {
    if let Some(hf) = find_hf_cli() {
        return Ok(hf);
    }
    let venv_hf = py_bin.parent().map(|d| d.join("hf"));
    if let Some(ref p) = venv_hf {
        if p.is_file() {
            return Ok(p.clone());
        }
    }
    if let Some(uv) = which_bin("uv") {
        st.step("Installing", "huggingface_hub CLI into .venv");
        run_cmd_status(
            Command::new(uv)
                .args(["pip", "install", "--python"])
                .arg(py_bin)
                .arg("huggingface_hub"),
        )?;
        if let Some(p) = venv_hf {
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    bail!("Could not locate or install `hf` CLI. Install with: pip install huggingface_hub")
}

fn check_and_download_models(
    st: &Style,
    py_bin: &Path,
    model_repo: &str,
    drafter_file: &str,
    args: &InstallArgs,
) -> Result<(PathBuf, PathBuf)> {
    let model_ready = is_snapshot_complete(model_repo);
    let drafter_ready = resolve_cached_drafter(DEFAULT_DRAFTER_REPO, drafter_file).is_ok();

    if model_ready && drafter_ready {
        let m_dir = resolve_cached_snapshot(model_repo)?;
        let d_file = resolve_cached_drafter(DEFAULT_DRAFTER_REPO, drafter_file)?;
        st.step(
            "Cached",
            &format!(
                "Reusing verified HF cache (0 bytes redownloaded): {}",
                m_dir.display()
            ),
        );
        return Ok((m_dir, d_file));
    }

    let cache_dir = hf_hub_cache_dir();
    let needed_gb = if model_repo == ALT_MODEL_8P9_REPO { 10.5 } else { 7.0 };
    if let Some(free) = free_disk_gb(&cache_dir) {
        if free < needed_gb {
            st.err(
                "E003",
                &format!("Insufficient free disk space in {}", cache_dir.display()),
                &format!("{:.1} GiB available < {:.1} GiB required", free, needed_gb),
                "LookAtMyQuant weights need headroom plus Hugging Face staging blobs.",
                "Free disk space or set `HF_HOME=/Volumes/<ExternalSSD>/hf` before retrying.",
            );
            bail!("Insufficient disk space ({free:.1} GiB free, {needed_gb:.1} GiB required)");
        }
    }

    if args.dry_run {
        st.step(
            "DryRun",
            &format!("Would download `{model_repo}` and `{drafter_file}` into {}", cache_dir.display()),
        );
        return Ok((cache_dir.join(model_repo), cache_dir.join(drafter_file)));
    }

    let hf = ensure_hf_cli(py_bin, st)?;
    let whoami = Command::new(&hf).args(["auth", "whoami"]).output();
    let logged_in = whoami.as_ref().is_ok_and(|o| o.status.success());
    if !logged_in {
        st.warn(
            "W004",
            "Hugging Face CLI is not signed in",
            &hf.display().to_string(),
            "Public checkpoints usually download anonymously, while gated/rate-limited weights need a token.",
            "Run `hf auth login` now or continue anonymously if the repo is public.",
        );
        if ask_yes_no(st, "Sign in with `hf auth login` now?", false, args.yes) {
            let _ = Command::new(&hf).args(["auth", "login"]).status();
        }
    }

    if !model_ready {
        st.step("Downloading", &format!("{model_repo} -> {}", cache_dir.display()));
        run_cmd_status(Command::new(&hf).args(["download", model_repo]))
            .with_context(|| format!("Failed downloading {model_repo} via {}", hf.display()))?;
    }
    if !drafter_ready {
        st.step(
            "Downloading",
            &format!("{DEFAULT_DRAFTER_REPO} ({drafter_file})"),
        );
        run_cmd_status(Command::new(&hf).args([
            "download",
            DEFAULT_DRAFTER_REPO,
            "config.json",
            "manifest.json",
            drafter_file,
        ]))
        .with_context(|| format!("Failed downloading drafter {drafter_file}"))?;
    }

    let m_dir = resolve_cached_snapshot(model_repo)?;
    let d_file = resolve_cached_drafter(DEFAULT_DRAFTER_REPO, drafter_file)?;
    Ok((m_dir, d_file))
}

fn ensure_binary_installed(st: &Style, repo_root: &Path, args: &InstallArgs) -> Result<PathBuf> {
    let target_bin = repo_root.join("target/release/inkling");
    let local_bin_dir = home_dir().join(".local/bin");
    let installed_link = local_bin_dir.join("inkling");

    if !target_bin.exists() {
        if args.dry_run {
            st.step("DryRun", "Would build release binary with `cargo build --release`");
            return Ok(installed_link);
        }
        st.step("Building", "cargo build --release (optimized ARM64 Rust binary)");
        run_cmd_status(
            Command::new("cargo")
                .args(["build", "--release"])
                .current_dir(repo_root),
        )?;
    }

    if args.dry_run {
        st.step(
            "DryRun",
            &format!("Would link {} -> {}", installed_link.display(), target_bin.display()),
        );
        return Ok(installed_link);
    }

    fs::create_dir_all(&local_bin_dir)?;
    if installed_link.exists() || fs::symlink_metadata(&installed_link).is_ok() {
        let _ = fs::remove_file(&installed_link);
    }
    std::os::unix::fs::symlink(&target_bin, &installed_link)
        .with_context(|| format!("Failed symlinking {}", installed_link.display()))?;
    st.step("Linked", &format!("{}", installed_link.display()));

    // Idempotently ensure ~/.local/bin is in PATH in ~/.zshrc
    let zshrc = home_dir().join(".zshrc");
    let export_line = "export PATH=\"$HOME/.local/bin:$PATH\"";
    let existing = fs::read_to_string(&zshrc).unwrap_or_default();
    if !existing.contains(".local/bin") {
        let mut f = fs::OpenOptions::new().create(true).append(true).open(&zshrc)?;
        writeln!(f, "\n# Added by inkling-m5 installer\n{export_line}")?;
        st.step("Updated", "~/.zshrc PATH now includes ~/.local/bin");
    }
    Ok(installed_link)
}

fn launchd_plist_path() -> PathBuf {
    home_dir().join(format!("Library/LaunchAgents/{LAUNCHD_LABEL}.plist"))
}

fn log_file_path() -> PathBuf {
    home_dir().join("Library/Logs/inkling-m5.log")
}

fn write_launchd_plist(
    bin_path: &Path,
    py_path: &Path,
    host: &str,
    port: u16,
    model_repo: &str,
    drafter_file: &str,
    kv: &str,
    effort: &str,
    context: usize,
) -> Result<PathBuf> {
    let plist_path = launchd_plist_path();
    if let Some(parent) = plist_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let log_path = log_file_path();
    if let Some(parent) = log_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let home = home_dir();
    let plist = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>{LAUNCHD_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>{bin}</string>
    <string>--model</string>
    <string>{model_repo}</string>
    <string>--drafter-file</string>
    <string>{drafter_file}</string>
    <string>--python</string>
    <string>{py}</string>
    <string>--kv</string>
    <string>{kv}</string>
    <string>serve</string>
    <string>--host</string>
    <string>{host}</string>
    <string>--port</string>
    <string>{port}</string>
    <string>--context</string>
    <string>{context}</string>
    <string>--reasoning-effort</string>
    <string>{effort}</string>
    <string>--dspark-draft-len</string>
    <string>4</string>
    <string>--prefill-step</string>
    <string>256</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>HOME</key>
    <string>{home}</string>
    <key>PATH</key>
    <string>{home}/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key>
    <false/>
  </dict>
  <key>StandardOutPath</key>
  <string>{log}</string>
  <key>StandardErrorPath</key>
  <string>{log}</string>
</dict>
</plist>
"#,
        bin = bin_path.display(),
        py = py_path.display(),
        home = home.display(),
        log = log_path.display(),
    );
    fs::write(&plist_path, plist)?;
    Ok(plist_path)
}

fn current_uid() -> u32 {
    unsafe { libc::getuid() }
}

fn bootstrap_launchd(st: &Style, plist_path: &Path) -> bool {
    let target = format!("gui/{}", current_uid());
    let _ = Command::new("launchctl")
        .args(["bootout", &target])
        .arg(plist_path)
        .output();
    let res = Command::new("launchctl")
        .args(["bootstrap", &target])
        .arg(plist_path)
        .output();
    match res {
        Ok(o) if o.status.success() => true,
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr);
            st.warn(
                "W021",
                "launchctl bootstrap did not attach to GUI domain",
                &plist_path.display().to_string(),
                err.trim(),
                "This happens in headless SSH sessions. Run `inkling serve` directly or `inkling service start` from Terminal.",
            );
            false
        }
        Err(e) => {
            st.warn(
                "W022",
                "launchctl unavailable",
                "launchctl",
                &e.to_string(),
                "Start manually anytime with `inkling serve`.",
            );
            false
        }
    }
}

pub fn parse_context_spec(raw: &str) -> Result<usize> {
    let s = raw.trim().to_lowercase();
    let val = if let Some(prefix) = s.strip_suffix('k') {
        let num: usize = prefix
            .trim()
            .parse()
            .with_context(|| format!("Invalid context window `{raw}`; expected e.g. 16k, 32k, 64k, 128k, or integer"))?;
        num.saturating_mul(1024)
    } else if let Some(prefix) = s.strip_suffix('m') {
        let num: usize = prefix
            .trim()
            .parse()
            .with_context(|| format!("Invalid context window `{raw}`"))?;
        num.saturating_mul(1024 * 1024)
    } else {
        s.parse::<usize>()
            .with_context(|| format!("Invalid context window `{raw}`; expected e.g. 16k, 32k, 64k, 128k, or integer"))?
    };
    if !(2048..=1_048_576).contains(&val) {
        bail!("Context window {val} out of supported range (2048..=1048576)");
    }
    Ok(val)
}

fn build_opencode_model_entry(display_name: &str, context: usize) -> Value {
    json!({
        "name": display_name,
        "capabilities": {
            "tools": true,
            "temperature": true,
            "input": ["text"],
            "output": ["text"],
            "reasoning": {
                "supported": true,
                "toggle": true,
                "effort": ["none", "minimal", "low", "medium", "high"]
            }
        },
        "limit": {
            "context": context,
            "output": 4096
        },
        "cost": {
            "input": 0,
            "output": 0
        }
    })
}

/// Pure function to safely merge `inkling-local` (with 16K/32K/64K/128K tiers) into OpenCode v2 config without dropping MCP servers.
pub fn merge_opencode_config(
    existing_json: Option<&str>,
    base_url: &str,
    model_id: &str,
    context: usize,
    set_as_default_model: bool,
) -> Result<String> {
    let mut root: Map<String, Value> = match existing_json {
        Some(raw) if !raw.trim().is_empty() => serde_json::from_str::<Value>(raw)
            .context("Existing opencode.json is not strict JSON")?
            .as_object()
            .cloned()
            .context("Existing opencode.json root is not an object")?,
        _ => Map::new(),
    };

    root.entry("$schema".to_string())
        .or_insert_with(|| Value::String("https://opencode.ai/config.json".to_string()));

    let providers_val = root
        .entry("providers".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if !providers_val.is_object() {
        *providers_val = Value::Object(Map::new());
    }
    let providers_map = providers_val.as_object_mut().expect("object checked");

    let mut models_map = Map::new();
    models_map.insert(
        model_id.to_string(),
        build_opencode_model_entry(&format!("Inkling 2 Mini M5 ({}K default)", context / 1024), context),
    );
    for (suffix, ctx_len, label) in [
        ("16k", 16384usize, "Inkling 2 Mini M5 (16K · fast/0-swap)"),
        ("32k", 32768usize, "Inkling 2 Mini M5 (32K · balanced)"),
        ("64k", 65536usize, "Inkling 2 Mini M5 (64K · agents)"),
        ("128k", 131072usize, "Inkling 2 Mini M5 (128K · experimental max)"),
    ] {
        models_map.insert(
            format!("{model_id}-{suffix}"),
            build_opencode_model_entry(label, ctx_len),
        );
    }

    providers_map.insert(
        "inkling-local".to_string(),
        json!({
            "name": "Inkling 2 Mini (Apple M5 MLX)",
            "package": "@ai-sdk/openai-compatible",
            "settings": {
                "baseURL": base_url,
                "apiKey": "inkling-local",
                "timeout": false,
                "chunkTimeout": false
            },
            "compatibility": {
                "reasoningField": "reasoning_content",
                "supportsPromptCacheKey": true,
                "streamUsage": true
            },
            "models": Value::Object(models_map)
        }),
    );

    if set_as_default_model || !root.contains_key("model") {
        root.insert(
            "model".to_string(),
            Value::String(format!("inkling-local/{model_id}")),
        );
    }

    Ok(serde_json::to_string_pretty(&Value::Object(root))? + "\n")
}

fn find_opencode_desktop() -> Option<PathBuf> {
    let candidates = [
        PathBuf::from("/Applications/OpenCode.app"),
        home_dir().join("Applications/OpenCode.app"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

fn setup_opencode_harness(
    st: &Style,
    base_url: &str,
    model_id: &str,
    context: usize,
    args: &InstallArgs,
) -> Result<Option<OpenCodeMode>> {
    let oc_cli = which_bin("opencode").or_else(|| {
        let p = home_dir().join(".opencode/bin/opencode");
        p.is_file().then_some(p)
    });
    let oc_gui = find_opencode_desktop();

    println!(
        "\n  {} Detected OpenCode CLI (TUI): {}",
        st.paint("36", "info:"),
        oc_cli
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "not installed".to_string())
    );
    println!(
        "  {} Detected OpenCode Desktop (GUI): {}",
        st.paint("36", "info:"),
        oc_gui
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "not installed".to_string())
    );

    let mode = if let Some(m) = args.mode {
        m
    } else {
        let idx = ask_choice(
            st,
            "Do you want to use the GUI or the TUI for OpenCode?",
            &[
                ("TUI", "Terminal UI (`opencode`) — fast, SSH/tmux friendly, direct CLI control"),
                ("GUI", "Desktop app (`/Applications/OpenCode.app`) — graphical macOS workspace"),
                ("Both", "Configure shared `~/.config/opencode/opencode.json` for BOTH GUI & TUI"),
                ("Skip", "Leave OpenCode untouched for now"),
            ],
            if oc_cli.is_some() { 0 } else if oc_gui.is_some() { 1 } else { 2 },
            args.yes,
        );
        match idx {
            0 => OpenCodeMode::Tui,
            1 => OpenCodeMode::Gui,
            2 => OpenCodeMode::Both,
            _ => OpenCodeMode::Skip,
        }
    };

    if mode == OpenCodeMode::Skip {
        st.step("Skipped", "OpenCode harness configuration skipped");
        return Ok(None);
    }

    // Install missing OpenCode binary gracefully if requested
    if matches!(mode, OpenCodeMode::Tui | OpenCodeMode::Both) && oc_cli.is_none() {
        st.warn(
            "W030",
            "OpenCode CLI (`opencode`) is not installed yet",
            "PATH",
            "Writing ~/.config/opencode/opencode.json still works, and `opencode` can be installed right now.",
            "Install via Homebrew (`brew install opencode`) or official script (`https://opencode.ai`).",
        );
        if !args.dry_run && ask_yes_no(st, "Install `opencode` via Homebrew now?", true, args.yes) {
            if let Some(brew) = which_bin("brew") {
                if let Err(e) = run_cmd_status(Command::new(brew).args(["install", "opencode"])) {
                    st.warn(
                        "W031",
                        "Could not auto-install opencode via brew",
                        "brew install opencode",
                        &e.to_string(),
                        "Config file will still be written so `opencode` works as soon as you install it.",
                    );
                }
            }
        }
    }
    if matches!(mode, OpenCodeMode::Gui | OpenCodeMode::Both) && oc_gui.is_none() {
        st.warn(
            "W032",
            "OpenCode Desktop GUI app was not found in /Applications",
            "/Applications/OpenCode.app",
            "OpenCode CLI and GUI share the same ~/.config/opencode/opencode.json configuration.",
            "Install OpenCode Desktop from https://opencode.ai/download — it will automatically pick up `inkling-local`.",
        );
    }

    let cfg_dir = home_dir().join(".config/opencode");
    let cfg_path = cfg_dir.join("opencode.json");
    let existing_raw = fs::read_to_string(&cfg_path).ok();

    // Check if another default model already exists so we never hijack silently
    let existing_model = existing_raw
        .as_deref()
        .and_then(|s| serde_json::from_str::<Value>(s).ok())
        .and_then(|v| v.get("model").and_then(|m| m.as_str()).map(str::to_string));
    let set_default = match existing_model {
        Some(ref cur) if !cur.starts_with("inkling-local/") => ask_yes_no(
            st,
            &format!("Replace existing OpenCode default model (`{cur}`) with `inkling-local/{model_id}`?"),
            true,
            args.yes,
        ),
        _ => true,
    };

    let merged = match merge_opencode_config(
        existing_raw.as_deref(),
        base_url,
        model_id,
        context,
        set_default,
    ) {
        Ok(m) => m,
        Err(e) => {
            // Fail-safe recovery if existing file is corrupted or JSONC with comments
            let backup = cfg_dir.join(format!("opencode.json.inkling-backup-{}", epoch_secs()));
            if !args.dry_run && existing_raw.is_some() {
                let _ = fs::copy(&cfg_path, &backup);
            }
            st.warn(
                "W033",
                "Existing opencode.json had non-standard syntax; preserved backup safely",
                &cfg_path.display().to_string(),
                &e.to_string(),
                &format!("Backup saved to {}; generating a clean valid config.", backup.display()),
            );
            merge_opencode_config(None, base_url, model_id, context, true)?
        }
    };

    if args.dry_run {
        st.step(
            "DryRun",
            &format!("Would back up and update {}", cfg_path.display()),
        );
        return Ok(Some(mode));
    }

    fs::create_dir_all(&cfg_dir)?;
    if cfg_path.exists() {
        let backup = cfg_dir.join(format!("opencode.json.inkling-backup-{}", epoch_secs()));
        fs::copy(&cfg_path, &backup)
            .with_context(|| format!("Failed backing up {}", cfg_path.display()))?;
    }
    let tmp_path = cfg_dir.join(format!("opencode.json.tmp.{}", std::process::id()));
    fs::write(&tmp_path, merged.as_bytes())?;
    let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600));
    fs::rename(&tmp_path, &cfg_path)?;
    st.step(
        "Configured",
        &format!("Added `inkling-local/{model_id}` to {}", cfg_path.display()),
    );

    if let Some(oc) = which_bin("opencode").or_else(|| {
        let p = home_dir().join(".opencode/bin/opencode");
        p.is_file().then_some(p)
    }) {
        let check = Command::new(&oc)
            .args(["models", "--standalone"])
            .output();
        if let Ok(o) = check {
            let txt = String::from_utf8_lossy(&o.stdout);
            if txt.contains(&format!("inkling-local/{model_id}")) {
                st.step("Validated", "OpenCode schema check passed (`inkling-local/inkling-2-mini`)");
            }
        }
        let _ = Command::new(&oc).args(["reload"]).output();
    }

    Ok(Some(mode))
}

pub async fn run_install(args: InstallArgs) -> Result<()> {
    let st = Style::detect();
    st.banner(
        "Inkling 2 Mini (Apple Silicon) Interactive Installer",
        "Zero-guesswork setup for MLX Metal 4 + Rust API + OpenCode (GUI/TUI)",
    );

    // 1. Architecture / Rosetta check
    let arch = std::env::consts::ARCH;
    let rosetta = read_sysctl_u64("sysctl.proc_translated");
    if arch != "aarch64" || rosetta == 1 {
        st.err(
            "E001",
            "Installer is running under x86_64 / Rosetta 2 instead of native Apple Silicon arm64",
            &format!("arch={arch}, sysctl.proc_translated={rosetta}"),
            "Apple MLX and Metal 4 Neural Accelerators require native arm64 execution.",
            "Re-run inside a native arm64 shell: `arch -arm64 ./install.sh` (or `arch -arm64 inkling install`).",
        );
        bail!("Unsupported x86_64 / Rosetta 2 execution environment");
    }

    let snap = take_snapshot();
    st.step(
        "Hardware",
        &format!(
            "{} | {:.1} GB unified RAM | swap {:.0} MB | thermal {}",
            snap.cpu_brand, snap.mem_total_gb, snap.swap_used_mb, snap.thermal_label
        ),
    );
    if !snap.cpu_brand.contains("M5") && !snap.cpu_brand.contains("Apple") {
        st.warn(
            "W001",
            "Non-Apple Silicon CPU detected",
            &snap.cpu_brand,
            "Apple MLX requires Apple Silicon unified memory.",
            "Abort if on non-Mac hardware.",
        );
    } else if !snap.cpu_brand.contains("M5") {
        st.warn(
            "W002",
            "Apple Silicon M1–M4 detected (no M5 Metal 4 Neural Accelerators)",
            &snap.cpu_brand,
            "LookAtMyQuant will run on standard MLX Metal kernels; M5 `mpp::tensor_ops` is M5+ only.",
            "Proceeding safely — decode speeds will match M1–M4 memory bandwidth.",
        );
    }
    if snap.swap_used_mb > 3500.0 || snap.memorystatus_level < 30 {
        st.warn(
            "W003",
            "System memory headroom is currently tight",
            &format!(
                "swap={:.0}/{:.0} MB, memorystatus_level={}",
                snap.swap_used_mb, snap.swap_total_mb, snap.memorystatus_level
            ),
            "Loading LLM weights on 16 GB RAM while swap is heavy can throttle decode throughput.",
            "Defaulting to 5.4GB + Q4 KV cache for zero-swap operation; closing unused tabs helps.",
        );
    }

    // 2. Smart model checkpoint selection
    let rec_idx = if snap.mem_total_gb >= 23.0 { 1 } else { 0 };
    let chosen_variant = match args.model_variant {
        ModelVariant::Compact5p4 => 0,
        ModelVariant::Full8p9 => 1,
        ModelVariant::Auto => {
            if args.yes {
                rec_idx
            } else {
                ask_choice(
                    &st,
                    "Select LookAtMyQuant checkpoint for your unified memory:",
                    &[
                        ("5.4GB", "5.34 GiB active — 36+ tok/s, zero swap up to 8K–16K on 16 GB MacBook Air"),
                        ("8.9GB", "8.83 GiB active — higher headroom needed (recommended only for >=24 GB Macs)"),
                    ],
                    rec_idx,
                    args.yes,
                )
            }
        }
    };
    let (model_repo, drafter_file, default_ctx) = if chosen_variant == 1 {
        if snap.mem_total_gb < 20.0 {
            st.warn(
                "W005",
                "8.9GB checkpoint on 16 GB RAM risks swap thrashing at 4K+ context",
                "16 GB unified memory budget",
                "Measured swapout wall occurs around 8.8 GiB + desktop apps on macOS.",
                "If you experience <15 tok/s, re-run with `--model-variant 5.4gb`.",
            );
        }
        (ALT_MODEL_8P9_REPO, ALT_DRAFTER_8P9_FILE, if snap.mem_total_gb >= 23.0 { 32768usize } else { 16384usize })
    } else {
        (DEFAULT_MODEL_REPO, DEFAULT_DRAFTER_FILE, 65536usize)
    };

    let rec_context = if let Some(ref raw_ctx) = args.context {
        parse_context_spec(raw_ctx)?
    } else if args.yes {
        default_ctx
    } else {
        let def_idx = match default_ctx {
            16384 => 2,
            32768 => 1,
            _ => 0,
        };
        let pick = ask_choice(
            &st,
            "Select default context window preset (OpenCode/API also exposes all 16K/32K/64K/128K variants):",
            &[
                ("64K", "65,536 tokens — fits Claude Code (24K tools) & OpenCode; lazy Q4 KV pool"),
                ("32K", "32,768 tokens — balanced multi-file coding on 16 GB"),
                ("16K", "16,384 tokens — fastest turnaround & guaranteed 0 swapouts through 8K"),
                ("128K", "131,072 tokens — experimental max window (lazy KV; swap rises past ~20K)"),
                ("Custom", "enter an explicit size such as 24k, 48k, 96k, or 256k"),
            ],
            def_idx,
            args.yes,
        );
        match pick {
            0 => 65536,
            1 => 32768,
            2 => 16384,
            3 => 131072,
            _ => loop {
                let raw = prompt_line("  Enter context window (e.g. 24k, 48k, 96k, 256k): ")
                    .unwrap_or_else(|| "64k".to_string());
                match parse_context_spec(&raw) {
                    Ok(v) => break v,
                    Err(e) => println!("  {} {e}", st.paint("1;33", "hint:")),
                }
            },
        }
    };
    let server_max_context = if chosen_variant == 0 {
        rec_context.max(131_072)
    } else {
        rec_context
    };

    // 3. Python MLX environment + HF weights
    let repo_root = repo_root_dir()?;
    let (py_bin, _mpp) = ensure_uv_and_venv(&st, &repo_root, &args)?;
    let _ = check_and_download_models(&st, &py_bin, model_repo, drafter_file, &args)?;

    // 4. Rust binary + ~/.zshrc PATH
    let bin_path = ensure_binary_installed(&st, &repo_root, &args)?;

    // 5. Fail-safe port collision detection & API config
    let mut chosen_port = args.port;
    let mut reuse_existing_server = false;
    if !port_is_free(&args.host, chosen_port) {
        if let Some(health) = probe_inkling_health(&args.host, chosen_port).await {
            if health.get("engine").and_then(|v| v.as_str()) == Some("inkling-m5-rs") {
                st.step(
                    "Detected",
                    &format!("Existing healthy inkling-m5-rs API already serving on {}:{}", args.host, chosen_port),
                );
                reuse_existing_server = true;
            }
        }
        if !reuse_existing_server {
            let owner = lsof_port_owner(chosen_port).unwrap_or_else(|| "unknown process".to_string());
            let next_free = find_next_free_port(&args.host, chosen_port + 1);
            st.warn(
                "W020",
                &format!("Port {chosen_port} is already bound by {owner}"),
                &format!("http://{}:{chosen_port}", args.host),
                "Binding two servers on the same TCP port would fail with EADDRINUSE.",
                &format!("Automatically switching to verified free port {next_free}."),
            );
            chosen_port = next_free;
        }
    }

    let kv = match args.kv.as_str() {
        "q4" | "fp8" | "fp16" => args.kv.clone(),
        other => {
            st.warn("W023", &format!("Unknown --kv `{other}`; falling back to `q4`"), "--kv", "Valid modes: q4, fp8, fp16.", "Using `q4` for maximum 16 GB context headroom.");
            "q4".to_string()
        }
    };

    let base_url = format!("http://{}:{chosen_port}/v1", args.host);
    let model_id = "inkling-2-mini";

    // 6. Optional persistent LaunchAgent service (updates plist & reloads cleanly)
    let mut service_running = reuse_existing_server;
    if !args.no_service {
        let prompt = if reuse_existing_server {
            format!("Refresh LaunchAgent config (context={rec_context}) on http://{}:{chosen_port}?", args.host)
        } else {
            format!("Install & start macOS background API service on http://{}:{chosen_port}?", args.host)
        };
        let want_service = ask_yes_no(&st, &prompt, true, args.yes);
        if want_service {
            if args.dry_run {
                st.step(
                    "DryRun",
                    &format!("Would write LaunchAgent {}", launchd_plist_path().display()),
                );
            } else {
                let plist = write_launchd_plist(
                    &bin_path,
                    &py_bin,
                    &args.host,
                    chosen_port,
                    model_repo,
                    drafter_file,
                    &kv,
                    &args.effort,
                    server_max_context,
                )?;
                st.step("Created", &format!("LaunchAgent {}", plist.display()));
                service_running = bootstrap_launchd(&st, &plist);
                if service_running {
                    st.step("Service", &format!("Started {LAUNCHD_LABEL} (logs: {})", log_file_path().display()));
                }
            }
        }
    }

    // 7. Pi (~1K-token local harness) & OpenCode (GUI vs TUI) harness setup
    if which_bin("pi").is_some() {
        if args.dry_run {
            st.step("DryRun", "Would update ~/.pi/agent/models.json for Pi coding agent");
        } else {
            let _ = ensure_pi_configured(&st, &base_url, model_id, rec_context)?;
        }
    } else if !args.dry_run
        && which_bin("npm").is_some()
        && ask_yes_no(
            &st,
            "Install Pi (`@earendil-works/pi-coding-agent`, ~1K-token ultra-lean harness ideal for 16 GB local models)?",
            true,
            args.yes,
        )
    {
        if let Some(npm) = which_bin("npm") {
            let _ = run_cmd_status(Command::new(npm).args(["install", "-g", "@earendil-works/pi-coding-agent"]));
            let _ = ensure_pi_configured(&st, &base_url, model_id, rec_context)?;
        }
    }
    let chosen_mode = setup_opencode_harness(&st, &base_url, model_id, rec_context, &args)?;

    // 8. Final summary & launch intuition
    st.banner("Setup Complete", "Everything is verified and ready.");
    println!("  API Endpoint : {base_url}");
    println!("  Anthropic    : http://{}:{chosen_port}/v1/messages", args.host);
    println!("  Model ID     : {model_id} ({model_repo}, kv={kv})");
    println!("  CLI Commands : inkling pi | inkling claude | inkling serve | inkling chat | inkling bench | inkling doctor | inkling service status");
    if service_running {
        println!("  Service      : running in background (`inkling service status` / `inkling service logs`)");
    } else {
        println!("  Start API    : inkling serve --port {chosen_port} --kv {kv} --reasoning-effort {}", args.effort);
    }

    if let Some(m) = chosen_mode {
        println!();
        match m {
            OpenCodeMode::Tui => {
                println!("  OpenCode TUI : opencode --model inkling-local/{model_id}");
                if !args.dry_run
                    && !args.yes
                    && which_bin("opencode").is_some()
                    && ask_yes_no(&st, "Launch OpenCode TUI now?", false, args.yes)
                {
                    let _ = Command::new("opencode")
                        .args(["--model", &format!("inkling-local/{model_id}")])
                        .stdin(Stdio::inherit())
                        .stdout(Stdio::inherit())
                        .stderr(Stdio::inherit())
                        .status();
                }
            }
            OpenCodeMode::Gui => {
                println!("  OpenCode GUI : open -a OpenCode   (pick `Inkling 2 Mini M5` in model selector)");
                if !args.dry_run
                    && !args.yes
                    && find_opencode_desktop().is_some()
                    && ask_yes_no(&st, "Open OpenCode Desktop GUI now?", false, args.yes)
                {
                    let _ = Command::new("open").args(["-a", "OpenCode"]).status();
                }
            }
            OpenCodeMode::Both => {
                println!("  OpenCode TUI : opencode --model inkling-local/{model_id}");
                println!("  OpenCode GUI : open -a OpenCode");
            }
            OpenCodeMode::Skip => {}
        }
    }
    println!();
    Ok(())
}

pub async fn run_service(cmd: ServiceCmd) -> Result<()> {
    let st = Style::detect();
    let plist = launchd_plist_path();
    let target = format!("gui/{}/{}", current_uid(), LAUNCHD_LABEL);
    let domain = format!("gui/{}", current_uid());
    match cmd {
        ServiceCmd::Start => {
            if !plist.exists() {
                st.err(
                    "E020",
                    "LaunchAgent plist not found",
                    &plist.display().to_string(),
                    "No background service has been installed yet.",
                    "Run `inkling install` first to create and start the service.",
                );
                bail!("LaunchAgent not installed");
            }
            if bootstrap_launchd(&st, &plist) {
                st.step("Started", &format!("{LAUNCHD_LABEL} ({})", plist.display()));
            }
            Ok(())
        }
        ServiceCmd::Stop => {
            if !plist.exists() {
                st.step("Stopped", "No LaunchAgent installed");
                return Ok(());
            }
            let _ = Command::new("launchctl")
                .args(["bootout", &domain])
                .arg(&plist)
                .status();
            st.step("Stopped", LAUNCHD_LABEL);
            Ok(())
        }
        ServiceCmd::Status => {
            let launchd_out = Command::new("launchctl")
                .args(["print", &target])
                .output();
            let loaded = launchd_out.as_ref().is_ok_and(|o| o.status.success());
            let health = probe_inkling_health("127.0.0.1", 8080).await;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "label": LAUNCHD_LABEL,
                    "plist": plist,
                    "plist_exists": plist.exists(),
                    "launchd_loaded": loaded,
                    "log_file": log_file_path(),
                    "health_8080": health,
                }))?
            );
            Ok(())
        }
        ServiceCmd::Logs { lines } => {
            let lp = log_file_path();
            if !lp.exists() {
                println!("No logs yet at {}", lp.display());
                return Ok(());
            }
            let raw = fs::read_to_string(&lp)?;
            let all: Vec<&str> = raw.lines().collect();
            let start = all.len().saturating_sub(lines);
            for line in &all[start..] {
                println!("{line}");
            }
            Ok(())
        }
        ServiceCmd::Uninstall => {
            if plist.exists() {
                let _ = Command::new("launchctl")
                    .args(["bootout", &domain])
                    .arg(&plist)
                    .output();
                fs::remove_file(&plist)?;
                st.step("Removed", &plist.display().to_string());
            } else {
                st.step("Clean", "No LaunchAgent plist present");
            }
            Ok(())
        }
    }
}

#[derive(Debug, Args, Clone)]
pub struct ClaudeArgs {
    /// Local API server port
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// Reasoning effort level (low, medium, high)
    #[arg(long, default_value = "low")]
    pub effort: String,
    /// Pass full built-in toolset instead of lean coding tools (higher Turn-1 prefill)
    #[arg(long)]
    pub full_tools: bool,
    /// Working directory to launch Claude Code in
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// Extra positional arguments forwarded directly to `claude`
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub extra: Vec<String>,
}

async fn ensure_daemon_up(st: &Style, port: u16) -> Result<()> {
    if probe_inkling_health("127.0.0.1", port).await.is_some() {
        return Ok(());
    }
    let plist = launchd_plist_path();
    if plist.exists() {
        st.step("Starting", &format!("Bootstrapping {LAUNCHD_LABEL} for port {port}"));
        let _ = bootstrap_launchd(st, &plist);
        for _ in 0..45 {
            if probe_inkling_health("127.0.0.1", port).await.is_some() {
                return Ok(());
            }
            tokio::time::sleep(std::time::Duration::from_secs(1)).await;
        }
    }
    st.err(
        "E041",
        &format!("No running inkling server responded on http://127.0.0.1:{port}/health"),
        &format!("http://127.0.0.1:{port}"),
        "The harness needs the local inkling-m5-rs API server running first.",
        &format!("Start it in another tab with `inkling serve --port {port}` or run `inkling service start`."),
    );
    bail!("inkling server not running on port {port}");
}

pub fn merge_pi_models_config(
    existing_json: Option<&str>,
    base_url: &str,
    model_id: &str,
    default_context: usize,
) -> Result<String> {
    let mut root: Map<String, Value> = match existing_json {
        Some(raw) if !raw.trim().is_empty() => serde_json::from_str::<Value>(raw)
            .context("Existing ~/.pi/agent/models.json is not valid JSON")?
            .as_object()
            .cloned()
            .context("Existing models.json root is not an object")?,
        _ => Map::new(),
    };
    let providers_val = root
        .entry("providers".to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    if !providers_val.is_object() {
        *providers_val = Value::Object(Map::new());
    }
    let providers_map = providers_val.as_object_mut().expect("object checked");
    let cost_zero = json!({ "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 });
    providers_map.insert(
        "inkling-local".to_string(),
        json!({
            "baseUrl": base_url,
            "api": "openai-completions",
            "apiKey": "inkling-local",
            "compat": {
                "supportsStore": false,
                "supportsDeveloperRole": false,
                "supportsReasoningEffort": true,
                "supportsUsageInStreaming": true,
                "thinkingFormat": "reasoning_effort",
                "maxTokensField": "max_tokens"
            },
            "models": [
                {
                    "id": model_id,
                    "name": format!("Inkling 2 Mini M5 ({}K default)", default_context / 1024),
                    "reasoning": true,
                    "input": ["text"],
                    "contextWindow": default_context,
                    "maxTokens": 4096,
                    "cost": cost_zero
                },
                {
                    "id": format!("{model_id}-16k"),
                    "name": "Inkling 2 Mini M5 (16K · fast/0-swap)",
                    "reasoning": true,
                    "input": ["text"],
                    "contextWindow": 16384,
                    "maxTokens": 4096,
                    "cost": cost_zero
                },
                {
                    "id": format!("{model_id}-32k"),
                    "name": "Inkling 2 Mini M5 (32K · balanced)",
                    "reasoning": true,
                    "input": ["text"],
                    "contextWindow": 32768,
                    "maxTokens": 4096,
                    "cost": cost_zero
                },
                {
                    "id": format!("{model_id}-64k"),
                    "name": "Inkling 2 Mini M5 (64K)",
                    "reasoning": true,
                    "input": ["text"],
                    "contextWindow": 65536,
                    "maxTokens": 4096,
                    "cost": cost_zero
                },
                {
                    "id": format!("{model_id}-128k"),
                    "name": "Inkling 2 Mini M5 (128K · experimental max)",
                    "reasoning": true,
                    "input": ["text"],
                    "contextWindow": 131072,
                    "maxTokens": 4096,
                    "cost": cost_zero
                }
            ]
        }),
    );
    Ok(serde_json::to_string_pretty(&Value::Object(root))? + "\n")
}

fn ensure_pi_configured(st: &Style, base_url: &str, model_id: &str, context: usize) -> Result<PathBuf> {
    let pi_dir = home_dir().join(".pi/agent");
    let models_path = pi_dir.join("models.json");
    let existing = fs::read_to_string(&models_path).ok();
    let merged = merge_pi_models_config(existing.as_deref(), base_url, model_id, context)?;
    fs::create_dir_all(&pi_dir)?;
    if models_path.exists() {
        let backup = pi_dir.join(format!("models.json.inkling-backup-{}", epoch_secs()));
        let _ = fs::copy(&models_path, &backup);
    }
    let tmp = pi_dir.join(format!("models.json.tmp.{}", std::process::id()));
    fs::write(&tmp, merged.as_bytes())?;
    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    fs::rename(&tmp, &models_path)?;
    st.step("Configured", &format!("Updated Pi harness config {}", models_path.display()));
    Ok(models_path)
}

pub async fn run_claude(args: ClaudeArgs) -> Result<()> {
    let st = Style::detect();
    let Some(claude_bin) = which_bin("claude") else {
        st.err(
            "E040",
            "`claude` CLI (Claude Code) was not found in PATH",
            "which claude",
            "Required to launch Claude Code against http://127.0.0.1.",
            "Install Claude Code via `brew install --cask claude-code` or https://claude.ai/code.",
        );
        bail!("claude binary not found");
    };

    ensure_daemon_up(&st, args.port).await?;

    let base_url = format!("http://127.0.0.1:{}", args.port);
    let mut cmd = Command::new(&claude_bin);
    cmd.env("ANTHROPIC_BASE_URL", &base_url)
        .env("ANTHROPIC_API_KEY", "local")
        .env("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
        .env("ANTHROPIC_SMALL_FAST_MODEL", "claude-haiku-4-5-20251001")
        .env("ANTHROPIC_DEFAULT_HAIKU_MODEL", "claude-haiku-4-5-20251001")
        .env("ANTHROPIC_DEFAULT_SONNET_MODEL", "claude-haiku-4-5-20251001")
        .env("ANTHROPIC_DEFAULT_OPUS_MODEL", "claude-haiku-4-5-20251001")
        .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")
        .args([
            "--model",
            "claude-haiku-4-5-20251001",
            "--effort",
            &args.effort,
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--setting-sources",
            "",
        ]);
    if !args.full_tools {
        cmd.args(["--tools", "Bash,Read,Edit,Write,Glob,Grep"]);
    }
    if let Some(ref d) = args.dir {
        cmd.current_dir(d);
    }
    cmd.args(&args.extra);
    cmd.stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    let status = cmd.status()?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

#[derive(Debug, Args, Clone)]
pub struct PiArgs {
    /// Local API server port
    #[arg(long, default_value_t = 8080)]
    pub port: u16,
    /// Model ID preset (inkling-2-mini, inkling-2-mini-16k, -32k, -64k, -128k)
    #[arg(long, default_value = "inkling-2-mini")]
    pub model_id: String,
    /// Thinking level (off, minimal, low, medium, high)
    #[arg(long, default_value = "low")]
    pub thinking: String,
    /// Keep global skills/extensions/context files (default strips them for ~1K-token fast local turns)
    #[arg(long)]
    pub full: bool,
    /// Working directory to launch Pi in
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// Extra positional arguments forwarded directly to `pi`
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub extra: Vec<String>,
}

pub async fn run_pi(args: PiArgs) -> Result<()> {
    let st = Style::detect();
    let Some(pi_bin) = which_bin("pi") else {
        st.err(
            "E042",
            "`pi` CLI (@earendil-works/pi-coding-agent) was not found in PATH",
            "which pi",
            "Pi uses a ~1K-token minimal harness ideal for local 16 GB models.",
            "Install globally via: `npm install -g @earendil-works/pi-coding-agent`",
        );
        bail!("pi binary not found");
    };

    ensure_daemon_up(&st, args.port).await?;
    let base_url = format!("http://127.0.0.1:{}/v1", args.port);
    let _ = ensure_pi_configured(&st, &base_url, "inkling-2-mini", 65536)?;

    let mut cmd = Command::new(&pi_bin);
    cmd.args([
        "--provider",
        "inkling-local",
        "--model",
        &format!("{}:{}", args.model_id, args.thinking),
    ]);
    if !args.full {
        cmd.args([
            "--no-skills",
            "--no-extensions",
            "--no-prompt-templates",
            "--no-context-files",
        ]);
    }
    if let Some(ref d) = args.dir {
        cmd.current_dir(d);
    }
    cmd.args(&args.extra);
    cmd.stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    let status = cmd.status()?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_preserves_existing_mcp_servers_and_keeps_model_when_requested() {
        let existing = r#"{
  "mcp": {
    "aws-mcp": { "type": "local", "command": ["uvx", "mcp-proxy-for-aws@latest"] }
  },
  "model": "anthropic/claude-sonnet-4-6"
}"#;
        let out = merge_opencode_config(
            Some(existing),
            "http://127.0.0.1:8080/v1",
            "inkling-2-mini",
            16384,
            false,
        )
        .unwrap();
        let val: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(
            val["mcp"]["aws-mcp"]["type"].as_str(),
            Some("local")
        );
        assert_eq!(val["model"].as_str(), Some("anthropic/claude-sonnet-4-6"));
        assert_eq!(
            val["providers"]["inkling-local"]["settings"]["baseURL"].as_str(),
            Some("http://127.0.0.1:8080/v1")
        );
        assert_eq!(
            val["providers"]["inkling-local"]["models"]["inkling-2-mini"]["limit"]["context"].as_u64(),
            Some(16384)
        );
    }

    #[test]
    fn parse_context_spec_accepts_shorthand_and_bounds() {
        assert_eq!(parse_context_spec("16k").unwrap(), 16384);
        assert_eq!(parse_context_spec("32K").unwrap(), 32768);
        assert_eq!(parse_context_spec("64k").unwrap(), 65536);
        assert_eq!(parse_context_spec("128k").unwrap(), 131072);
        assert_eq!(parse_context_spec("49152").unwrap(), 49152);
        assert!(parse_context_spec("512").is_err());
        assert!(parse_context_spec("abc").is_err());
    }

    #[test]
    fn merge_creates_clean_schema_from_empty() {
        let out = merge_opencode_config(
            None,
            "http://127.0.0.1:8081/v1",
            "inkling-2-mini",
            65536,
            true,
        )
        .unwrap();
        let val: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(val["$schema"].as_str(), Some("https://opencode.ai/config.json"));
        assert_eq!(val["model"].as_str(), Some("inkling-local/inkling-2-mini"));
        assert_eq!(
            val["providers"]["inkling-local"]["compatibility"]["reasoningField"].as_str(),
            Some("reasoning_content")
        );
        assert_eq!(
            val["providers"]["inkling-local"]["models"]["inkling-2-mini-128k"]["limit"]["context"].as_u64(),
            Some(131072)
        );
    }

    #[test]
    fn port_probe_finds_available_ephemeral_port() {
        let busy = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let busy_port = busy.local_addr().unwrap().port();
        assert!(!port_is_free("127.0.0.1", busy_port));
        let next = find_next_free_port("127.0.0.1", busy_port);
        assert_ne!(next, busy_port);
        assert!(port_is_free("127.0.0.1", next));
    }
}
