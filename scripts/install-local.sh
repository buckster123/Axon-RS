#!/usr/bin/env bash
# Build Axon-RS (--release) on /fast/cargo-targets/Axon-RS and sync ~/.local/bin/axon.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-/fast/cargo-targets/Axon-RS}"
INSTALL_DIR="${HOME}/.local/bin"

if [ "$(id -u)" -eq 0 ]; then
  echo "error: do not run install-local.sh as root (pollutes target dir and misses user rustup)" >&2
  exit 1
fi

mkdir -p "$TARGET_DIR" "$INSTALL_DIR"

if [ "${1:-}" = "--check" ]; then
  echo "Built:     $(sha256sum "$TARGET_DIR/release/axon" 2>/dev/null || echo 'missing')"
  echo "Installed: $(sha256sum "$INSTALL_DIR/axon" 2>/dev/null || echo 'missing')"
  exit 0
fi

echo "==> Building axon (--release) in $TARGET_DIR ..."
CARGO_TARGET_DIR="$TARGET_DIR" cargo build --release --manifest-path "$REPO_ROOT/Cargo.toml" --locked

install -m 755 "$TARGET_DIR/release/axon" "$INSTALL_DIR/axon"
echo "==> Installed $INSTALL_DIR/axon"
sha256sum "$TARGET_DIR/release/axon" "$INSTALL_DIR/axon"
