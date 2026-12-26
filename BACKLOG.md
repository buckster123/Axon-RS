# Axon-RS Backlog — Slice Ledger

A row gets its ✅ only when the slice is **merged, built `--release`, and verified live** against real local NPU/MCP services (house doctrine #5).

## v1 — Ultra-Lean NPU/Edge Agent Harness + Cerebro 3-Verb MCP

- [x] **S0 — Bootstrap (`2026-12-27`)**: `Launchpad-RS` workspace (`axon-core` + `axon-cli`), `GEMINI.md`, `docs/CHARTER.md` (`D1`–`D8`), pinned `docs/design.md`, `docs/gotchas.md`, MIT `LICENSE`, GitHub Actions CI, public repo `buckster123/Axon-RS`
- [ ] **S1 — `axon-core` Engine**: TOML/env config + SLM presets, `ReasoningEffort` coupled sampling, OpenAI/`FastFlowLM` SSE streaming client + `<think>`/`<tool_call>` fallback parser + NPU telemetry, 4 workspace tools (`read_file`, `write_file`, `edit_file`, `bash` with `AutoSafe` classifier & 8–12 KB caps), async stdio `cerebro-mcp --profile=slm` client with `confirm_id` interception, and `AgentSession` loop + fixture unit tests
- [ ] **S2 — `axon-cli` Dual UI & Headless Faces**: `ratatui` terminal chat TUI (`axon` / `axon tui` + `--dump-tui` headless snapshot), embedded `axum 0.8` dark-terminal Web UI (`axon serve` on `:7380` with SSE + inline approvals), and `axon run` oneshot CLI
- [ ] **S3 — Live 10W `XDNA 2` NPU + `CerebroCortex` Field Verification**: `--release` install to `~/.local/bin/axon`, live multi-tool turns on `Dory2.0-4B-NPU2` (`:52625`) + `cerebro-mcp --profile=slm` (`50+ tok/s` MCP tool call & `flm_prefix_cache` hit), headless TUI snapshot & Web SSE smoke verified

## Post-v1 Parking

- **Rolling KV-Occupancy Auto-Compaction (`v1.1`)**: When `kv_token_occupancy_rate_percentage > 75%`, automatically summarize oldest turns into `cerebro_save` and compact in-memory `messages` while preserving the cached system+tools prefix.
- **JSONL Session Resume (`axon --resume`)**: Optional `~/.local/share/axon/sessions/<id>.jsonl` transcript replay.
- **Additional SLM-Safe Single-Verb Sidecars**: Optional read-only web-fetch / `prefrontal` search tool gated behind an explicit `--with-prefrontal` flag so the default 7-tool ~650-token ceiling stays sacred.
