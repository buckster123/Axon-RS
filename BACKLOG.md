# Axon-RS Backlog — Slice Ledger

A row gets its ✅ only when the slice is **merged, built `--release`, and verified live** against real local NPU/MCP services (house doctrine #5).

## v1 — Ultra-Lean NPU/Edge Agent Harness + Cerebro 3-Verb MCP

- [x] **S0 — Bootstrap (`2026-12-27`)**: `Launchpad-RS` workspace (`axon-core` + `axon-cli`), `GEMINI.md`, `docs/CHARTER.md` (`D1`–`D8`), pinned `docs/design.md`, `docs/gotchas.md`, MIT `LICENSE`, GitHub Actions CI, public repo `buckster123/Axon-RS`
- [x] **S1 — `axon-core` Engine (`2026-12-27`)**: TOML/env config + 5 SLM presets, `ReasoningEffort` coupled sampling, OpenAI/`FastFlowLM` SSE streaming client + `<think>`/`<tool_call>` fallback parser + `sanitize_slm_tool_args` XML `< parameter=...>` spillover repair + NPU telemetry, 4 workspace tools (`read_file`, `write_file`, `edit_file`, `bash` with `AutoSafe` classifier & 8–12 KB caps), async stdio `cerebro-mcp --profile=slm` client with `confirm_id` interception, and `AgentSession` loop (`14` unit tests green)
- [x] **S2 — `axon-cli` Dual UI & Headless Faces (`2026-12-27`)**: `ratatui` terminal chat TUI (`axon` / `axon tui` + `--dump-tui` headless snapshot, single-cell glyphs, border-alignment unit test), embedded `axum 0.8` dark-terminal Web UI (`axon serve` on `:7380` with lock-free `ApprovalBroker` + SSE), and `axon run` oneshot CLI
- [x] **S3 — Live 10W `XDNA 2` NPU + `CerebroCortex` Field Verification (`2026-12-27`)**: Installed `~/.local/bin/axon` (`--release`), verified `~679`-token 7-tool prefix (`1,112/1,157` tokens cached via `flm_prefix_cache` `HIT`, `379–736 ms` TTFT, `36.0 tok/s` MCP tool call, `25.1–31.4 tok/s` grounded prose, `5.47%` KV occupancy) recalling `[#c3d90038]`/`[#d1c5e13b]` live across `axon run`, `axon tui --dump-tui`, and `axon serve` SSE
- [x] **S4 — Pure-Rust `<think>` Spiral Circuit-Breaker & `Cerebro v1.4.0` Verification (`2026-12-31`)**: Effort-coupled `max_think_chars` (`0 / 1400 / 2600 / 5200`, `--max-think-chars` / `AXON_MAX_THINK_CHARS` / `/think_cap`), multi-byte UTF-8 `floor_char_boundary` clause snapper, disarm-on-output (`</think>`, visible `content`, `tool_calls`), Phase-1 socket abort + Phase-2 `"continue_final_message": true` (`temperature = 0.2`) completion with HTTP `400` upstream fallback, verified live on `:52625` / `:8888` (`dory2-loopdraft:4b`) + `cerebro-mcp --profile=slm` (`v1.4.0`)

## Post-v1 Parking

- **Rolling KV-Occupancy Auto-Compaction (`v1.1`)**: When `kv_token_occupancy_rate_percentage > 75%`, automatically summarize oldest turns into `cerebro_save` and compact in-memory `messages` while preserving the cached system+tools prefix.
- **JSONL Session Resume (`axon --resume`)**: Optional `~/.local/share/axon/sessions/<id>.jsonl` transcript replay.
- **Additional SLM-Safe Single-Verb Sidecars**: Optional read-only web-fetch / `prefrontal` search tool gated behind an explicit `--with-prefrontal` flag so the default 7-tool ~679-token ceiling stays sacred.
