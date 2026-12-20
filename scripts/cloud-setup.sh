#!/usr/bin/env bash
# cloud-setup.sh: setup script for the "Limited" Claude cloud environment of llmctl.
# Installs what scripts/check.sh needs: uv + the locked Python deps, Rust stable.
# Local machines do not need it.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
command -v rustup >/dev/null || { curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal; . "$HOME/.cargo/env"; }
rustup toolchain install stable --profile minimal
uv sync --locked --extra helpers --extra dev
cargo +stable fetch --locked --manifest-path rust/Cargo.toml
echo "cloud-setup: done"
