use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

pub const DEFAULT_MODEL_REPO: &str = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB";
pub const ALT_MODEL_8P9_REPO: &str = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-8.9GB";
pub const DEFAULT_DRAFTER_REPO: &str = "shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter";
pub const DEFAULT_DRAFTER_FILE: &str = "mtp_4bit_5p4gb_v2.safetensors";
pub const ALT_DRAFTER_8P9_FILE: &str = "mtp_4bit_8p9gb_v2.safetensors";

/// Locate an installed `hf` CLI binary (used only for downloading/login during `inkling install`).
pub fn find_hf_cli() -> Option<PathBuf> {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let direct = [
        PathBuf::from(&home).join(".local/bin/hf"),
        PathBuf::from("/opt/homebrew/bin/hf"),
        PathBuf::from("/usr/local/bin/hf"),
    ];
    for c in direct {
        if c.is_file() {
            return Some(c);
        }
    }
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let p = dir.join("hf");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// Verify a cached packed Inkling snapshot has core metadata & packed weights with all symlinks resolving cleanly.
pub fn is_snapshot_complete(repo_or_dir: &str) -> bool {
    let Ok(snap) = resolve_cached_snapshot(repo_or_dir) else {
        return false;
    };
    for req in [
        "config.json",
        "tokenizer.json",
        "manifest.json",
        "embed_packed.npz",
        "head_packed.npz",
        "layer_00_packed.npz",
        "layer_23_packed.npz",
    ] {
        let p = snap.join(req);
        match std::fs::metadata(&p) {
            Ok(meta) if meta.is_file() && meta.len() > 0 => {}
            _ => return false,
        }
    }
    true
}

pub fn hf_hub_cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("HF_HUB_CACHE") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(hf_home) = std::env::var("HF_HOME") {
        if !hf_home.trim().is_empty() {
            return PathBuf::from(hf_home).join("hub");
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".cache/huggingface/hub")
}

fn repo_cache_folder(repo_id: &str) -> String {
    format!("models--{}", repo_id.replace('/', "--"))
}

/// Resolve an already-cached Hugging Face snapshot directory without spawning Python.
pub fn resolve_cached_snapshot(repo_or_path: &str) -> Result<PathBuf> {
    let direct = Path::new(repo_or_path);
    if direct.exists() {
        return Ok(direct.to_path_buf());
    }
    let repo_dir = hf_hub_cache_dir().join(repo_cache_folder(repo_or_path));
    if !repo_dir.exists() {
        bail!(
            "Model {repo_or_path} is not in HF cache ({}). Download with: hf download {repo_or_path}",
            repo_dir.display()
        );
    }
    let ref_main = repo_dir.join("refs/main");
    if ref_main.exists() {
        let rev = std::fs::read_to_string(&ref_main)
            .context("Failed reading refs/main")?
            .trim()
            .to_string();
        let snap = repo_dir.join("snapshots").join(rev);
        if snap.exists() {
            return Ok(snap);
        }
    }
    let snaps = repo_dir.join("snapshots");
    let mut entries = std::fs::read_dir(&snaps)
        .with_context(|| format!("No snapshots dir at {}", snaps.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect::<Vec<_>>();
    entries.sort();
    entries
        .pop()
        .with_context(|| format!("No snapshot folders in {}", snaps.display()))
}

pub fn resolve_cached_drafter(drafter_or_repo: &str, filename: &str) -> Result<PathBuf> {
    let direct = Path::new(drafter_or_repo);
    if direct.is_file() {
        return Ok(direct.to_path_buf());
    }
    let snap = resolve_cached_snapshot(drafter_or_repo)?;
    let candidate = snap.join(filename);
    if candidate.exists() {
        return Ok(candidate);
    }
    let fallback = snap.join("mtp_4bit.safetensors");
    if fallback.exists() {
        return Ok(fallback);
    }
    bail!(
        "Drafter file {filename} not found inside {}",
        snap.display()
    );
}
