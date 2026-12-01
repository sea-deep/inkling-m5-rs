#!/usr/bin/env bash
# Zero-prerequisite bootstrapper for Inkling 2 Mini (Apple Silicon MLX + Rust API + OpenCode).
# Safely handles Rosetta 2, missing Xcode CLT, missing Rust toolchain, missing uv, and hands off
# to the interactive `inkling install` wizard.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_DIR}"

# 1. Fail-safe Rosetta 2 auto-recovery on Apple Silicon
if [[ "$(uname -s)" == "Darwin" ]]; then
  if [[ "$(sysctl -n sysctl.proc_translated 2>/dev/null || echo 0)" == "1" ]]; then
    echo "note: Detected Rosetta 2 translation shell; re-launching natively under arm64..."
    exec /usr/bin/arch -arm64 /bin/bash "${BASH_SOURCE[0]}" "$@"
  fi
fi

# 2. Ensure Xcode Command Line Tools exist (required for cc/linker & Metal headers)
if [[ "$(uname -s)" == "Darwin" ]] && ! xcode-select -p >/dev/null 2>&1; then
  echo "error[E000]: Xcode Command Line Tools not found." >&2
  echo "  = help: Installing Command Line Tools via xcode-select --install..." >&2
  xcode-select --install || true
  echo "  = note: Finish the Apple prompt if shown, then re-run ./install.sh" >&2
  exit 1
fi

# 3. Ensure Rust / Cargo is installed
if ! command -v cargo >/dev/null 2>&1; then
  if [[ -f "${HOME}/.cargo/env" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/.cargo/env"
  fi
fi
if ! command -v cargo >/dev/null 2>&1; then
  echo "  Installing  Rust toolchain via rustup (non-interactive)..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path
  # shellcheck disable=SC1091
  source "${HOME}/.cargo/env"
fi

# 4. Build release binary cleanly (or run pre-built if up to date)
echo "    Building  inkling release binary (cargo build --release)..."
cargo build --release

# 5. Hand off to the interactive, edge-case-aware Rust installer
exec "${REPO_DIR}/target/release/inkling" install "$@"
