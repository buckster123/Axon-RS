//! Pure-Rust async stdio JSON-RPC 2.0 MCP client for Colony `--profile=slm` siblings
//! (`cerebro-mcp`, `hadron-mcp`, `occipital-mcp` — `CHARTER.md` `D4`, `D10`).
//!
//! Invariants (`docs/gotchas.md`):
//! - Child `stdout` is strictly newline-delimited JSON-RPC (`"2024-11-05"`).
//! - Child `stderr` is drained continuously into a bounded diagnostic ring so verbose tracing
//!   never fills the OS pipe buffer and deadlocks the MCP child.
//! - `session_id` and `agent_id` are stripped from tool schemas shown to the 4B SLM and
//!   auto-stamped on `cerebro_*` `tools/call` frames.
//! - RPC timeout is `75s` so bounded long-poll verbs (`hadron_watch(wait_secs <= 60)`) never
//!   race the client timeout.

use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    process::Stdio,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::Mutex as AsyncMutex,
    time::timeout,
};

use crate::tools::{FunctionSchema, ToolExecResult, ToolSchema};

const MCP_INIT_TIMEOUT: Duration = Duration::from_secs(20);
const MCP_CALL_TIMEOUT: Duration = Duration::from_secs(75);
const STDERR_RING_CAP: usize = 32;

/// Spawn specification for a single `--profile=slm` MCP stdio sidecar.
#[derive(Debug, Clone)]
pub struct McpServerSpec {
    pub name: String,
    pub bin: PathBuf,
    pub args: Vec<String>,
    pub envs: Vec<(String, String)>,
    pub stamp_identity: bool,
}

impl McpServerSpec {
    pub fn slm_default(name: impl Into<String>, bin: PathBuf, stamp_identity: bool) -> Self {
        Self {
            name: name.into(),
            bin,
            args: vec!["--profile=slm".to_string()],
            envs: Vec::new(),
            stamp_identity,
        }
    }
}

/// Live connection state of an MCP `--profile=slm` sidecar.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CerebroStatus {
    Disabled,
    Connected {
        tools: Vec<String>,
        server_version: String,
    },
    Offline {
        reason: String,
    },
}

impl CerebroStatus {
    pub fn badge(&self) -> String {
        match self {
            Self::Disabled => "off".to_string(),
            Self::Connected { tools, .. } => format!("{}-verb OK", tools.len()),
            Self::Offline { .. } => "offline".to_string(),
        }
    }

    pub const fn is_connected(&self) -> bool {
        matches!(self, Self::Connected { .. })
    }
}

/// Named health entry for each configured Colony sidecar (`cerebro`, `hadron`, `occipital`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SidecarHealth {
    pub name: String,
    pub status: CerebroStatus,
}

/// Render a single-cell terminal/Web badge summarizing active MCP sidecars.
///
/// Preserves `"3-verb OK"` in default `minimal` mode while summarizing multi-sibling presets
/// concisely (e.g. `"c:3v h:3v o:2v OK"`).
pub fn format_sidecar_badge(sidecars: &[SidecarHealth], with_prefrontal: bool) -> String {
    let active: Vec<&SidecarHealth> = sidecars
        .iter()
        .filter(|s| !matches!(s.status, CerebroStatus::Disabled))
        .collect();

    if active.len() <= 1 && !with_prefrontal {
        if let Some(only) = active.first()
            && only.name == "cerebro"
        {
            return only.status.badge();
        }
        if active.is_empty() {
            return "off".to_string();
        }
    }

    let mut parts = Vec::with_capacity(active.len() + 1);
    let mut any_connected = false;
    let mut all_connected = true;
    for sc in active {
        let short = match sc.name.as_str() {
            "cerebro" => "c",
            "hadron" => "h",
            "occipital" => "o",
            other => &other[..other.len().min(2)],
        };
        match sc.status {
            CerebroStatus::Connected { ref tools, .. } => {
                any_connected = true;
                parts.push(format!("{short}:{}v", tools.len()));
            }
            CerebroStatus::Offline { .. } => {
                all_connected = false;
                parts.push(format!("{short}:err"));
            }
            CerebroStatus::Disabled => {}
        }
    }
    if with_prefrontal {
        any_connected = true;
        parts.push("pf:1v".to_string());
    }
    if parts.is_empty() {
        return "off".to_string();
    }
    if any_connected && all_connected {
        format!("{} OK", parts.join(" "))
    } else {
        parts.join(" ")
    }
}

/// Detected server-side dry-run `confirm_id` challenge (`D5` — shared by `cerebro_act`,
/// `hadron_dispatch(apply=true)`, and `hadron_steer`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuardedConfirmChallenge {
    pub confirm_id: String,
    pub preview_summary: String,
}

/// Parsed outcome of an MCP tool invocation.
#[derive(Debug, Clone)]
pub struct McpCallOutcome {
    pub result: ToolExecResult,
    pub confirm_challenge: Option<GuardedConfirmChallenge>,
}

struct StdioTransport {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

/// Async JSON-RPC 2.0 client bound to a single `--profile=slm` MCP stdio child process.
pub struct McpStdioClient {
    server_name: String,
    stamp_identity: bool,
    transport: AsyncMutex<StdioTransport>,
    next_id: AtomicU64,
    schemas: Vec<ToolSchema>,
    server_version: String,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
}

/// Backward-compatible alias for `v1` callers.
pub type CerebroMcpClient = McpStdioClient;

impl McpStdioClient {
    /// Spawn `cerebro_bin --profile=slm` and perform JSON-RPC `initialize` + `tools/list`.
    pub async fn connect(cerebro_bin: &Path, cerebro_data_dir: Option<&Path>) -> Result<Self> {
        let mut spec = McpServerSpec::slm_default("cerebro", cerebro_bin.to_path_buf(), true);
        if let Some(dir) = cerebro_data_dir {
            spec.envs.push((
                "CEREBRO_DATA_DIR".to_string(),
                dir.to_string_lossy().into_owned(),
            ));
        }
        Self::connect_spec(&spec).await
    }

    /// Spawn an arbitrary Colony `--profile=slm` MCP sidecar from `spec`.
    pub async fn connect_spec(spec: &McpServerSpec) -> Result<Self> {
        let mut cmd = Command::new(&spec.bin);
        cmd.args(&spec.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        for (k, v) in &spec.envs {
            cmd.env(k, v);
        }

        let mut child = cmd.spawn().with_context(|| {
            format!(
                "failed to spawn '{}' ({} {})",
                spec.name,
                spec.bin.display(),
                spec.args.join(" ")
            )
        })?;

        let stdin = child.stdin.take().context("missing MCP child stdin")?;
        let stdout = child.stdout.take().context("missing MCP child stdout")?;
        let stderr = child.stderr.take().context("missing MCP child stderr")?;

        let stderr_tail: Arc<Mutex<VecDeque<String>>> =
            Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_RING_CAP)));
        let tail_clone = Arc::clone(&stderr_tail);
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let mut guard = tail_clone.lock().expect("stderr_tail poisoned");
                if guard.len() >= STDERR_RING_CAP {
                    guard.pop_front();
                }
                guard.push_back(line);
            }
        });

        let client = Self {
            server_name: spec.name.clone(),
            stamp_identity: spec.stamp_identity,
            transport: AsyncMutex::new(StdioTransport {
                _child: child,
                stdin,
                stdout: BufReader::new(stdout),
            }),
            next_id: AtomicU64::new(1),
            schemas: Vec::new(),
            server_version: String::new(),
            stderr_tail,
        };

        client.handshake().await
    }

    async fn handshake(mut self) -> Result<Self> {
        let init_resp = timeout(
            MCP_INIT_TIMEOUT,
            self.rpc_request(
                "initialize",
                json!({
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "axon-rs",
                        "version": crate::VERSION
                    }
                }),
            ),
        )
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "{} MCP initialize timed out ({})",
                self.server_name,
                self.recent_stderr()
            )
        })??;

        self.server_version = init_resp
            .pointer("/serverInfo/version")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();

        self.rpc_notify("notifications/initialized", json!({}))
            .await?;

        let list_resp = timeout(MCP_INIT_TIMEOUT, self.rpc_request("tools/list", json!({})))
            .await
            .map_err(|_| anyhow::anyhow!("{} MCP tools/list timed out", self.server_name))??;

        let raw_tools = list_resp
            .get("tools")
            .and_then(Value::as_array)
            .with_context(|| {
                format!("{} MCP tools/list missing 'tools' array", self.server_name)
            })?;

        self.schemas = raw_tools
            .iter()
            .filter_map(compact_mcp_tool_for_slm)
            .collect();

        if self.schemas.is_empty() {
            bail!("{} --profile=slm advertised 0 tools", self.server_name);
        }
        Ok(self)
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    pub fn tool_schemas(&self) -> &[ToolSchema] {
        &self.schemas
    }

    pub fn status(&self) -> CerebroStatus {
        CerebroStatus::Connected {
            tools: self
                .schemas
                .iter()
                .map(|s| s.function.name.clone())
                .collect(),
            server_version: self.server_version.clone(),
        }
    }

    pub fn owns_tool(&self, name: &str) -> bool {
        self.schemas.iter().any(|s| s.function.name == name)
    }

    /// Invoke an MCP verb, auto-stamping `session_id` and `agent_id` when `stamp_identity` is active.
    pub async fn call_tool(
        &self,
        name: &str,
        raw_args: &Value,
        session_id: &str,
        agent_id: &str,
    ) -> McpCallOutcome {
        let started = Instant::now();
        let mut args = raw_args.clone();
        if !args.is_object() {
            args = json!({});
        }
        if self.stamp_identity
            && let Some(obj) = args.as_object_mut()
        {
            obj.insert(
                "session_id".to_string(),
                Value::String(session_id.to_string()),
            );
            obj.insert("agent_id".to_string(), Value::String(agent_id.to_string()));
        }

        let rpc = timeout(
            MCP_CALL_TIMEOUT,
            self.rpc_request(
                "tools/call",
                json!({
                    "name": name,
                    "arguments": args
                }),
            ),
        )
        .await;

        let duration_ms = started.elapsed().as_millis() as u64;
        match rpc {
            Err(_) => McpCallOutcome {
                result: ToolExecResult {
                    content: format!(
                        "error: {} MCP call '{name}' timed out after {}s",
                        self.server_name,
                        MCP_CALL_TIMEOUT.as_secs()
                    ),
                    is_error: true,
                    duration_ms,
                },
                confirm_challenge: None,
            },
            Ok(Err(err)) => McpCallOutcome {
                result: ToolExecResult {
                    content: format!(
                        "error: {} MCP call '{name}' failed: {err:#}",
                        self.server_name
                    ),
                    is_error: true,
                    duration_ms,
                },
                confirm_challenge: None,
            },
            Ok(Ok(payload)) => parse_mcp_call_payload(&payload, duration_ms),
        }
    }

    async fn rpc_notify(&self, method: &str, params: Value) -> Result<()> {
        let mut line = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }))?;
        line.push('\n');
        let mut guard = self.transport.lock().await;
        guard.stdin.write_all(line.as_bytes()).await?;
        guard.stdin.flush().await?;
        Ok(())
    }

    async fn rpc_request(&self, method: &str, params: Value) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut line = serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))?;
        line.push('\n');

        let mut guard = self.transport.lock().await;
        guard.stdin.write_all(line.as_bytes()).await?;
        guard.stdin.flush().await?;

        let mut buf = String::new();
        loop {
            buf.clear();
            let n = guard.stdout.read_line(&mut buf).await?;
            if n == 0 {
                bail!(
                    "{} closed stdout unexpectedly ({})",
                    self.server_name,
                    self.recent_stderr()
                );
            }
            let trimmed = buf.trim();
            if trimmed.is_empty() {
                continue;
            }
            let frame: Value = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "invalid JSON-RPC frame from {}: {trimmed}",
                    self.server_name
                )
            })?;

            if frame.get("id").is_none() {
                continue;
            }
            if frame.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(err) = frame.get("error") {
                bail!("JSON-RPC error from {}: {err}", self.server_name);
            }
            return Ok(frame.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    fn recent_stderr(&self) -> String {
        let guard = self.stderr_tail.lock().expect("stderr_tail poisoned");
        if guard.is_empty() {
            "no stderr".to_string()
        } else {
            guard.iter().cloned().collect::<Vec<_>>().join(" | ")
        }
    }
}

/// Convert an MCP `tools/list` entry into a token-lean OpenAI `ToolSchema`,
/// stripping `session_id`, `agent_id`, and redundant self-named property descriptions
/// so even the full 12-tool `colony` surface stays `<= 1,150` tokens (`D2`, `D10`).
pub fn compact_mcp_tool_for_slm(raw: &Value) -> Option<ToolSchema> {
    let name = raw.get("name")?.as_str()?.to_string();
    let raw_desc = raw.get("description").and_then(Value::as_str).unwrap_or("");
    let description = match name.as_str() {
        "cerebro_ask" => {
            "Search/recall YOUR persistent memory (recent memories, sessions, facts, todos). Call when asked what you remember.".to_string()
        }
        "cerebro_save" => {
            "Save a durable memory, fact, preference, or 'todo: ...' intention.".to_string()
        }
        "cerebro_act" => "Run memory actions (link, episode, resolve, dream).".to_string(),
        "hadron_dispatch" => {
            "Dispatch background multi-file coding/test job to Hadron (returns run_id).".to_string()
        }
        "hadron_watch" => "Wait for Hadron run progress and return compact status.".to_string(),
        "hadron_steer" => "Abort, steer, or dream-consolidate a Hadron run.".to_string(),
        "web_search" => "Search web (cache-first, polite live fallback).".to_string(),
        "web_read" => "Read URL, 'link:N', 'search:N', or 'recall:<q>' as Markdown.".to_string(),
        _ => crate::tools::preview_one_line(raw_desc, 96),
    };
    let mut schema = raw
        .get("inputSchema")
        .cloned()
        .unwrap_or_else(|| json!({"type": "object", "properties": {}}));

    if let Some(props) = schema.get_mut("properties").and_then(Value::as_object_mut) {
        props.remove("session_id");
        props.remove("agent_id");
        for key in [
            "question",
            "note",
            "instruction",
            "confirm",
            "confirm_id",
            "steps",
            "goal",
            "workspace",
            "packages",
            "reaction",
            "apply",
            "harvest",
            "run_id",
            "wait_secs",
            "detail",
            "action",
            "query",
            "limit",
            "target",
            "offset",
            "max_chars",
        ] {
            if let Some(prop_obj) = props.get_mut(key).and_then(Value::as_object_mut) {
                prop_obj.remove("description");
                if key == "steps"
                    && let Some(items) = prop_obj.get_mut("items").and_then(Value::as_object_mut)
                {
                    items.remove("description");
                }
            }
        }
    }
    if let Some(req) = schema.get_mut("required").and_then(Value::as_array_mut) {
        req.retain(|v| !matches!(v.as_str(), Some("session_id" | "agent_id")));
    }

    Some(ToolSchema {
        kind: "function".to_string(),
        function: FunctionSchema {
            name,
            description,
            parameters: schema,
        },
    })
}

/// Parse an MCP `tools/call` result, distilling Colony SLM `answer` envelopes into
/// compact context-friendly text for the 4B SLM and extracting any `confirm_id` challenge.
pub fn parse_mcp_call_payload(payload: &Value, duration_ms: u64) -> McpCallOutcome {
    let is_error = payload
        .get("isError")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let raw_text = payload
        .get("content")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|item| item.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_else(|| payload.to_string());

    if let Ok(relay_json) = serde_json::from_str::<Value>(&raw_text) {
        let confirm_challenge = relay_json
            .get("pending_confirmation")
            .filter(|v| v.is_object())
            .and_then(|pending| {
                let cid = pending.get("confirm_id")?.as_str()?.to_string();
                let preview = pending
                    .get("preview_summary")
                    .and_then(Value::as_str)
                    .or_else(|| relay_json.get("answer").and_then(Value::as_str))
                    .unwrap_or("Guarded MCP action requires confirmation")
                    .to_string();
                Some(GuardedConfirmChallenge {
                    confirm_id: cid,
                    preview_summary: preview,
                })
            });

        if let Some(answer) = relay_json.get("answer").and_then(Value::as_str) {
            let mut distilled = answer.trim().to_string();
            if let Some(cites) = relay_json.get("citations").and_then(Value::as_array)
                && !cites.is_empty()
            {
                let mut refs = Vec::new();
                for c in cites.iter().take(6) {
                    if let Some(id) = c
                        .get("memory_id")
                        .or_else(|| c.get("id"))
                        .and_then(Value::as_str)
                    {
                        let short = &id[..id.len().min(8)];
                        if !distilled.contains(short) {
                            let snippet = c
                                .get("snippet")
                                .or_else(|| c.get("preview"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if snippet.is_empty() {
                                refs.push(format!("[#{short}]"));
                            } else {
                                refs.push(format!("[#{short}] {snippet}"));
                            }
                        }
                    }
                }
                if !refs.is_empty() {
                    distilled.push_str("\nCitations:\n");
                    distilled.push_str(&refs.join("\n"));
                }
            }
            return McpCallOutcome {
                result: ToolExecResult {
                    content: distilled,
                    is_error,
                    duration_ms,
                },
                confirm_challenge,
            };
        }
    }

    McpCallOutcome {
        result: ToolExecResult {
            content: raw_text,
            is_error,
            duration_ms,
        },
        confirm_challenge: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compacts_mcp_schema_stripping_session_and_agent_id() {
        let raw = json!({
            "name": "cerebro_ask",
            "description": "Read-only query.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "question": { "type": "string" },
                    "session_id": { "type": "string" },
                    "agent_id": { "type": "string" },
                    "detail": { "type": "string" }
                },
                "required": ["question", "agent_id"]
            }
        });
        let compact = compact_mcp_tool_for_slm(&raw).expect("valid schema");
        let props = compact
            .function
            .parameters
            .get("properties")
            .and_then(Value::as_object)
            .unwrap();
        assert!(props.contains_key("question"));
        assert!(props.contains_key("detail"));
        assert!(!props.contains_key("session_id"));
        assert!(!props.contains_key("agent_id"));
        assert_eq!(compact.function.parameters["required"], json!(["question"]));
    }

    #[test]
    fn sidecar_badge_preserves_v1_minimal_and_formats_colony_compactly() {
        let minimal = vec![SidecarHealth {
            name: "cerebro".to_string(),
            status: CerebroStatus::Connected {
                tools: vec![
                    "cerebro_ask".to_string(),
                    "cerebro_save".to_string(),
                    "cerebro_act".to_string(),
                ],
                server_version: "1.4.0".to_string(),
            },
        }];
        assert_eq!(format_sidecar_badge(&minimal, false), "3-verb OK");

        let colony = vec![
            minimal[0].clone(),
            SidecarHealth {
                name: "hadron".to_string(),
                status: CerebroStatus::Connected {
                    tools: vec![
                        "hadron_dispatch".to_string(),
                        "hadron_watch".to_string(),
                        "hadron_steer".to_string(),
                    ],
                    server_version: "1.4.0".to_string(),
                },
            },
            SidecarHealth {
                name: "occipital".to_string(),
                status: CerebroStatus::Connected {
                    tools: vec!["web_search".to_string(), "web_read".to_string()],
                    server_version: "0.1.0".to_string(),
                },
            },
        ];
        assert_eq!(format_sidecar_badge(&colony, false), "c:3v h:3v o:2v OK");
    }

    #[test]
    fn extracts_confirm_id_challenge_and_distills_relay_answer() {
        let relay = json!({
            "status": "confirmation_required",
            "engine": "broca_32m",
            "answer": "Preview: delete memory #deadbeef (requires confirmation).",
            "citations": [],
            "ops_executed": [],
            "pending_confirmation": {
                "confirm_id": "7f3a9c",
                "preview_summary": "delete_memory(memory_id=deadbeef)"
            },
            "latency_ms": 14.2
        });
        let mcp_result = json!({
            "isError": false,
            "content": [{ "type": "text", "text": relay.to_string() }]
        });
        let parsed = parse_mcp_call_payload(&mcp_result, 15);
        assert!(!parsed.result.is_error);
        assert!(parsed.result.content.contains("Preview: delete memory"));
        let challenge = parsed.confirm_challenge.expect("challenge detected");
        assert_eq!(challenge.confirm_id, "7f3a9c");
        assert_eq!(
            challenge.preview_summary,
            "delete_memory(memory_id=deadbeef)"
        );
    }
}
