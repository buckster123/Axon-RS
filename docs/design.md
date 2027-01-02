# Axon-RS — Design & Wire Contract

> **Contract first** (house doctrine #2). Code follows this specification; any PR that changes wire formats, tool schemas, routes, or state transitions updates this document in the same commit.

## 1. Scope

Covers:
1. Configuration (`~/.config/axon/config.toml` + `[mcp.servers.<name>]` + `AXON_*` env overrides + model & Colony tool presets).
2. Session-immutable system prompt + `--profile=slm` Colony tool presets (`minimal <= 800` tok, `colony <= 1,150` tok).
3. Reasoning-effort coupled sampling (`ReasoningEffort` $\rightarrow$ `SamplingParams`: `presence_penalty = 0.10`, `repetition_penalty = 1.04` w/ HTTP `400`/`422` fallback), `<think>` spiral circuit-breaker, and UTF-8 rolling post-think/tool-call repetition circuit-breaker (`has_degenerate_repetition`).
4. Multi-server `--profile=slm` JSON-RPC 2.0 stdio lifecycle & generic `confirm_id` two-phase confirmation.
5. `12k–16k` CPU-anchored KV auto-compaction (`plan_cpu_compaction`).
6. Persistent JSONL trajectory harvester (`~/.local/share/axon/sessions/<id>.jsonl`) & `axon --resume`.
7. `axon serve` (`axum 0.8`) HTTP + SSE API surface (`127.0.0.1:7380`).

---

## 2. Configuration, Model Presets & Colony Tool Presets (`axon_core::config`)

`AxonConfig` implements `Default` manually (never `#[derive(Default)]` alongside non-empty field defaults).

| Field | Env / CLI Override | Default | Purpose |
|---|---|---|---|
| `endpoint_url` | `AXON_ENDPOINT_URL` / `--endpoint` | `"http://127.0.0.1:52625/v1"` | OpenAI-compatible base URL (`FastFlowLM` `:52625` default) |
| `api_key` | `AXON_API_KEY` | `None` (`#[serde(skip)]`) | Optional Bearer token; never serialized |
| `model` | `AXON_MODEL` / `-m, --model` | `"dory2-loopdraft:4b"` | Active model ID or built-in preset alias |
| `tool_preset` | `AXON_PRESET` / `-P, --preset` | `"minimal"` | Session-immutable `"minimal"` \| `"coding"` \| `"research"` \| `"colony"` |
| `with_prefrontal` | `AXON_WITH_PREFRONTAL` / `--with-prefrontal` | `false` | Adds 1-verb `garden_query` tool hitting `prefrontald` (`127.0.0.1:7320`) |
| `reasoning_effort` | `AXON_REASONING_EFFORT` / `-e, --effort` | `"none"` | `"none"` \| `"low"` \| `"medium"` \| `"high"` |
| `approval_mode` | `AXON_APPROVAL_MODE` / `-a, --approval` | `"auto_safe"` | `"ask"` \| `"auto_safe"` \| `"yolo"` |
| `workspace_root` | `AXON_WORKSPACE` / `-C, --workspace` | current working directory | Canonicalized root confining file & shell tools |
| `cerebro_mcp_bin` | `AXON_CEREBRO_BIN` | `"~/.local/bin/cerebro-mcp"` | `cerebro-mcp --profile=slm` binary |
| `hadron_mcp_bin` | `AXON_HADRON_BIN` / `--hadron-bin` | `"~/.local/bin/hadron-mcp"` | `hadron-mcp --profile=slm` binary |
| `occipital_mcp_bin` | `AXON_OCCIPITAL_BIN` / `--occipital-bin` | `"~/.local/bin/occipital-mcp"` | `occipital-mcp --profile=slm` binary (spawned with `OCCIPITAL_AUTO_DISTILL=off`) |
| `soft_compact_tokens` | `AXON_COMPACT_TOKENS` / `--compact-tokens` | `14336` | Soft prompt-token ceiling triggering CPU-anchored KV auto-compaction (`0` = disabled) |
| `keep_recent_turns` | `AXON_KEEP_RECENT_TURNS` | `2` | Intact recent `user -> assistant -> tool` blocks kept after compaction |
| `session_log_dir` | `AXON_SESSION_DIR` / `--no-session-log` | `"~/.local/share/axon/sessions"` | JSONL session persistence & Wave-3 harvester directory |
| `repetition_penalty_override` | `AXON_REPETITION_PENALTY` / `--repetition-penalty` | `None` (`1.04` active) | Optional override (`1.0` omits `"repetition_penalty"` on wire; auto-stripped on HTTP `400`/`422`) |
| `presence_penalty_override` | `AXON_PRESENCE_PENALTY` / `--presence-penalty` | `None` (`0.10` active) | Optional override for OpenAI/`FastFlowLM` `presence_penalty` |

---

## 3. Session-Immutable Colony Tool Presets (`D2`, `D10`)

To preserve `FastFlowLM` `flm_prefix_cache` across every turn, sidecars spawn once at `AgentSession::boot` in canonical order (`workspace -> cerebro -> hadron -> occipital -> optional prefrontal`) and `tools` is never mutated mid-session:

| Preset | Active Components | Tool Count | Prefix Ceiling |
|---|---|---|---|
| `minimal` (default) | `4` workspace + `cerebro` (`cerebro_ask`, `cerebro_save`, `cerebro_act`) | `7` | `<= 800` tok |
| `coding` | `minimal` + `hadron` (`hadron_dispatch`, `hadron_watch`, `hadron_steer`) | `10` | `<= 1,020` tok |
| `research` | `minimal` + `occipital` (`web_search`, `web_read`) | `9` | `<= 960` tok |
| `colony` | `minimal` + `hadron` + `occipital` (+ opt `--with-prefrontal` `garden_query`) | `12` (`13`) | `<= 1,150` tok (`12`-tool) |

### Generic Two-Phase `confirm_id` Confirmation (`D5`, `D10`)
Whenever any `--profile=slm` MCP sidecar returns `pending_confirmation: { confirm_id, preview_summary }` (`cerebro_act`, `hadron_dispatch(apply=true)`, or `hadron_steer(amend|force_extract|pivot)`):
1. `axon-core` emits `SessionEvent::ApprovalRequired` and blocks on `ApprovalBroker`.
2. On `Approve` / `ApproveAndAutoSafe`, `merge_confirm_id_into_args(&original_args, &confirm_id)` clones the full original tool arguments, injects `"confirm": true` and `"confirm_id": "<id>"`, and re-invokes `mcp.call_tool(name, &confirmed_args, ...)`.
3. On `Deny`, `cerebro_act` receives `{ "instruction": "cancel" }` to clear its server slot, and the tool call returns `"guarded <name> cancelled by user"`.

### 64K Anti-Repetition Sampling & Rolling Repetition Circuit-Breaker (`D3`, `MSG-078`)
- Every `/v1/chat/completions` request (Phase 1, Phase 2 `continue_final_message`, and Phase 2 HTTP `400` fallback) carries `"presence_penalty": 0.10` and `"repetition_penalty": 1.04` (whenever `|repetition_penalty - 1.0| > 1e-6`). If a strict vanilla OpenAI server rejects `"repetition_penalty"` with HTTP `400`/`422` (`repetition_penalty` / `unknown` / `unrecognized` / `extra inputs`), `LlmClient` strips `"repetition_penalty"` and retries once.
- Once visible post-think content or streamed tool-call arguments reach `>= 300` bytes in Phase 1 or Phase 2, `SseAssembler` runs `has_degenerate_repetition` (`>= 4` consecutive identical non-empty trimmed lines of `>= 18` chars, or `>= 3` consecutive identical `80`/`140`-byte UTF-8-aligned blocks once `>= 600` bytes). When tripped, `LlmClient` drops the SSE byte stream immediately (`FastFlowLM` `is_cancelled()` halts NPU decode), trims duplicate tail copies (`trim_degenerate_repetition`), and returns `finish_reason = Some("repetition_breaker")` with `telemetry.repetition_circuit_broken = true`.

---

## 4. `12k–16k` CPU-Anchored KV Auto-Compaction (`axon_core::session::plan_cpu_compaction`, `D10`)

Splicing early turns out of `messages` keeps `messages[0]` (`system`) + `tools` cached in `flm_prefix_cache`, **but invalidates causal KV positions for all surviving messages after the splice**. To prevent multi-minute NPU re-prefills or prefix-cache eviction:
1. Before each new user turn (when `active_prompt_token_estimate() >= soft_compact_tokens`, default `14,336`) or on `/compact` / `POST /api/compact`, `plan_cpu_compaction` groups `messages[1..]` into atomic `user`-rooted turn blocks so `assistant(tool_calls)` and `role == "tool"` messages are **never** split mid-pair.
2. Older blocks (plus any prior `[SESSION MEMORY ANCHOR]` lines) are summarized deterministically **CPU-side** (zero `:52625` LLM calls) and saved via `cerebro_save(hint="episodic session_compaction")` to mint `[#anchor_id]` (fallback `loc<5hex>` when `cerebro` is offline).
3. Historical `role == "tool"` payloads in the `keep_recent_turns` (`2`) surviving blocks are head+tail trimmed if needed so the post-anchor tail stays `<= ~1,800` tokens (`< 20 s` delta re-prefill on `:52625`).

---

## 5. JSONL Session Transcripts, `--resume` & Wave-3 Harvester (`axon_core::harvest`, `D10`)

Each session writes tagged newline-delimited JSON records (`record = "header" | "compaction" | "turn"`) to `~/.local/share/axon/sessions/<session_id>.jsonl`:
- `header`: `session_id`, `created_at_unix_ms`, `tool_preset`, `with_prefrontal`, `model`, `endpoint_url`, `workspace_root`, `sidecars`, `tool_names`, `tools_sha256` (pure-Rust FIPS-180-4 SHA-256 over `system_prompt + "\n" + tools_json`), `estimated_prefix_tokens`.
- `compaction`: `timestamp_unix_ms`, `anchor_id`, `evicted_turns`, `before_est_tokens`, `after_est_tokens`, `digest`.
- `turn`: `turn_index`, `user_prompt`, `compaction_anchor_id`, `steps` (`reasoning`, `think_circuit_broken`, `repetition_circuit_broken`, `assistant_content` stripped of any `FastFlowLM` `DFlash-2` `<parameter=...>` XML tail leaks via `rescue_leaked_xml_tool_params`, `raw_tool_calls`, `tool_results` with causally scoped `recovery_step_idx > error_step_idx` + same-`tool_family` `recovered_from_error_call_id` + `approval`, `telemetry`), `turn_error`.
- `axon --resume <session_id|latest>` restores `header.tool_preset` (unless `--preset` was explicitly passed), replays compactions + turns into `messages` and `transcript`, and appends subsequent turns to the same JSONL log.

---

## 6. `axon serve` HTTP + SSE Contract (`axum 0.8`, `127.0.0.1:7380`)

| Method & Route | Request Body | Response |
|---|---|---|
| `GET /` | — | `text/html; charset=utf-8` (`ui/index.html`) |
| `GET /api/state` | — | `SessionSnapshot` (`tool_preset`, `sidecars`, `sidecar_badge`, `tools_sha256`, `compaction_count`, `transcript`, `last_telemetry`, `pending_approval`) |
| `POST /api/chat` | `{ "message": "..." }` | `text/event-stream` (`SessionEvent` frames including `context_compacted`) |
| `POST /api/approve` | `{ "approval_id": "...", "decision": "approve" }` | `{ "ok": true }` |
| `POST /api/config` | `{ "model"?, "endpoint_url"?, "preset"?, "reasoning_effort"?, "max_think_chars"?, "approval_mode"? }` | Updated `SessionSnapshot` |
| `POST /api/compact` | `{}` | `{ "anchor_id": "...", "state": SessionSnapshot }` |
| `POST /api/clear` | `{}` | Clears conversation history (`flm_prefix_cache` prefix stays intact) |
