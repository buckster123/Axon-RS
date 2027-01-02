//! Persistent JSONL session transcripts, `--resume` replay, pure-Rust SHA-256 prefix
//! fingerprinting, and Wave-3 `DoryAxon-Agent-4B` trajectory harvester (`CHARTER.md` `D10`).

use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::{
    config::ToolPreset,
    llm::{ToolCallSpec, TurnTelemetry},
    mcp::SidecarHealth,
    session::ApprovalDecision,
    tools::ToolSchema,
};

/// Immutable session header written as line 1 of `<session_id>.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionHeaderRecord {
    pub session_id: String,
    pub created_at_unix_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resumed_from: Option<String>,
    pub tool_preset: ToolPreset,
    #[serde(default)]
    pub with_prefrontal: bool,
    pub model: String,
    pub endpoint_url: String,
    pub workspace_root: String,
    pub sidecars: Vec<SidecarHealth>,
    pub tool_names: Vec<String>,
    pub tools_sha256: String,
    pub estimated_prefix_tokens: usize,
}

/// Recorded when `12k–16k` CPU-anchored KV auto-compaction splices older turns.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactionRecord {
    pub timestamp_unix_ms: u64,
    pub anchor_id: String,
    pub evicted_turns: usize,
    pub before_est_tokens: usize,
    pub after_est_tokens: usize,
    pub digest: String,
}

/// Human approval verdict captured on local or `confirm_id`-guarded tool calls.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApprovalHarvestRecord {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confirm_id: Option<String>,
    pub decision: ApprovalDecision,
}

/// Per-tool-call execution record with automatic failure->recovery linkage for Wave-3 `sft-repair`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallHarvestRecord {
    pub call_id: String,
    pub name: String,
    pub arguments_json: String,
    pub output: String,
    pub is_error: bool,
    pub duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recovered_from_error_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub approval: Option<ApprovalHarvestRecord>,
}

/// Single LLM generation step inside a multi-step user turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepHarvestRecord {
    pub step_index: usize,
    pub reasoning: String,
    #[serde(default)]
    pub think_circuit_broken: bool,
    #[serde(default)]
    pub repetition_circuit_broken: bool,
    pub assistant_content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(default)]
    pub raw_tool_calls: Vec<ToolCallSpec>,
    #[serde(default)]
    pub tool_results: Vec<ToolCallHarvestRecord>,
    pub telemetry: TurnTelemetry,
}

/// Complete multi-step user turn envelope written at turn completion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnHarvestRecord {
    pub turn_index: usize,
    pub timestamp_unix_ms: u64,
    pub user_prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compaction_anchor_id: Option<String>,
    pub steps: Vec<StepHarvestRecord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn_error: Option<String>,
}

/// Tagged JSONL envelope persisted in `~/.local/share/axon/sessions/<session_id>.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "record", rename_all = "snake_case")]
pub enum SessionLogRecord {
    Header(SessionHeaderRecord),
    Compaction(CompactionRecord),
    Turn(Box<TurnHarvestRecord>),
}

/// Append-only JSONL session logger + `--resume` loader.
#[derive(Debug, Clone)]
pub struct SessionHarvester {
    path: PathBuf,
}

impl SessionHarvester {
    pub fn open_new(dir: &Path, header: &SessionHeaderRecord) -> Result<Self> {
        fs::create_dir_all(dir)
            .with_context(|| format!("failed to create session log dir {}", dir.display()))?;
        let path = dir.join(format!("{}.jsonl", header.session_id));
        let harvester = Self { path };
        harvester.append_record(&SessionLogRecord::Header(header.clone()))?;
        Ok(harvester)
    }

    pub fn open_append(path: PathBuf) -> Result<Self> {
        if !path.is_file() {
            bail!("session log '{}' does not exist", path.display());
        }
        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn append_record(&self, rec: &SessionLogRecord) -> Result<()> {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .with_context(|| format!("failed to open session log {}", self.path.display()))?;
        let mut line = serde_json::to_string(rec)?;
        line.push('\n');
        f.write_all(line.as_bytes())?;
        f.flush()?;
        Ok(())
    }

    /// Resolve `"latest"`, `<session_id>`, `<session_id>.jsonl`, or a unique ID prefix inside `dir`.
    pub fn resolve_session_file(dir: &Path, target: &str) -> Result<PathBuf> {
        let trimmed = target.trim();
        if trimmed.is_empty() {
            bail!("resume target must not be empty");
        }
        let direct = Path::new(trimmed);
        if direct.is_file() {
            return Ok(direct.to_path_buf());
        }
        if !dir.is_dir() {
            bail!("session directory '{}' does not exist", dir.display());
        }

        let mut candidates: Vec<(PathBuf, SystemTime)> = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let mtime = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);
            candidates.push((path, mtime));
        }

        if candidates.is_empty() {
            bail!("no saved Axon sessions found in {}", dir.display());
        }

        if trimmed.eq_ignore_ascii_case("latest") {
            candidates.sort_by_key(|a| std::cmp::Reverse(a.1));
            return Ok(candidates.remove(0).0);
        }

        let stem_target = trimmed.strip_suffix(".jsonl").unwrap_or(trimmed);
        let exact = dir.join(format!("{stem_target}.jsonl"));
        if exact.is_file() {
            return Ok(exact);
        }

        let mut prefix_hits: Vec<PathBuf> = candidates
            .into_iter()
            .map(|(p, _)| p)
            .filter(|p| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.starts_with(stem_target))
            })
            .collect();
        prefix_hits.sort();

        match prefix_hits.len() {
            0 => bail!("no session matching '{}' in {}", trimmed, dir.display()),
            1 => Ok(prefix_hits.remove(0)),
            n => bail!(
                "ambiguous session prefix '{}' matched {} files in {}",
                trimmed,
                n,
                dir.display()
            ),
        }
    }

    /// Read and validate `<session_id>.jsonl`, returning the header and all subsequent records.
    pub fn load_records(path: &Path) -> Result<(SessionHeaderRecord, Vec<SessionLogRecord>)> {
        let f = File::open(path)
            .with_context(|| format!("failed to open session log {}", path.display()))?;
        let reader = BufReader::new(f);
        let mut header: Option<SessionHeaderRecord> = None;
        let mut records = Vec::new();

        for (idx, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let rec: SessionLogRecord = serde_json::from_str(trimmed).with_context(|| {
                format!("invalid JSONL record at {}:{}", path.display(), idx + 1)
            })?;
            match rec {
                SessionLogRecord::Header(h) if header.is_none() => {
                    header = Some(h);
                }
                other => records.push(other),
            }
        }

        let header = header.with_context(|| {
            format!(
                "session log {} is missing its header record",
                path.display()
            )
        })?;
        Ok((header, records))
    }
}

/// Canonical tool-family label used to scope cross-step error->recovery linkage (`MSG-070` Guard 1).
///
/// Prevents a successful call in one Colony domain (e.g. `cerebro_ask`) or in the same parallel
/// assistant batch from falsely claiming recovery credit for an unrelated failure (e.g. `hadron_dispatch`).
pub fn tool_family(name: &str) -> &str {
    if name.starts_with("cerebro_") {
        "cerebro"
    } else if name.starts_with("hadron_") {
        "hadron"
    } else if name.starts_with("web_") {
        "occipital"
    } else if name == "garden_query" {
        "prefrontal"
    } else if matches!(name, "read_file" | "write_file" | "edit_file" | "bash") {
        "workspace"
    } else {
        name
    }
}

/// Link failed tool calls to the first causally subsequent (`recovery_step > error_step`)
/// successful tool call within the **same tool family** (`MSG-070` Guard 1).
///
/// Parallel tool calls emitted inside the same assistant batch (`recovery_step == error_step`)
/// occur *before* the `role: "tool"` error result enters `messages` and therefore never link.
pub fn link_turn_error_recoveries(steps: &mut [StepHarvestRecord]) {
    struct PendingError {
        family: String,
        step_idx: usize,
        call_id: String,
    }

    let mut open_errors: Vec<PendingError> = Vec::new();

    for (step_idx, step) in steps.iter_mut().enumerate() {
        for call in step.tool_results.iter_mut() {
            let fam = tool_family(&call.name);
            if call.is_error {
                if !open_errors.iter().any(|e| e.family == fam) {
                    open_errors.push(PendingError {
                        family: fam.to_string(),
                        step_idx,
                        call_id: call.call_id.clone(),
                    });
                }
            } else if let Some(pos) = open_errors
                .iter()
                .position(|e| e.family == fam && step_idx > e.step_idx)
            {
                let err = open_errors.remove(pos);
                call.recovered_from_error_call_id = Some(err.call_id);
            }
        }
    }
}

pub fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Compute a deterministic SHA-256 fingerprint over `system_prompt` + canonical serialized `tools`.
pub fn compute_prefix_sha256(system_prompt: &str, tools: &[ToolSchema]) -> String {
    let tools_json = serde_json::to_string(tools).unwrap_or_default();
    let mut buf = Vec::with_capacity(system_prompt.len() + 1 + tools_json.len());
    buf.extend_from_slice(system_prompt.as_bytes());
    buf.push(b'\n');
    buf.extend_from_slice(tools_json.as_bytes());
    sha256_hex(&buf)
}

/// Pure-Rust FIPS-180-4 SHA-256 (zero external crate dependencies).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn links_failed_tool_call_to_recovery_and_roundtrips_jsonl() {
        let dir = std::env::temp_dir().join(format!("axon-harvest-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);

        let header = SessionHeaderRecord {
            session_id: "axon-test1234".to_string(),
            created_at_unix_ms: 1735689600000,
            resumed_from: None,
            tool_preset: ToolPreset::Colony,
            with_prefrontal: false,
            model: "dory2-loopdraft:4b".to_string(),
            endpoint_url: "http://127.0.0.1:52625/v1".to_string(),
            workspace_root: "/tmp/ws".to_string(),
            sidecars: Vec::new(),
            tool_names: vec!["read_file".to_string(), "cerebro_ask".to_string()],
            tools_sha256: sha256_hex(b"tools"),
            estimated_prefix_tokens: 1050,
        };

        let harvester = SessionHarvester::open_new(&dir, &header).expect("opens");
        let mut steps = vec![
            StepHarvestRecord {
                step_index: 1,
                reasoning: String::new(),
                think_circuit_broken: false,
                repetition_circuit_broken: false,
                assistant_content: String::new(),
                finish_reason: Some("tool_calls".to_string()),
                raw_tool_calls: Vec::new(),
                tool_results: vec![ToolCallHarvestRecord {
                    call_id: "call_bad".to_string(),
                    name: "read_file".to_string(),
                    arguments_json: r#"{"path":"missing.rs"}"#.to_string(),
                    output: "error: cannot open 'missing.rs'".to_string(),
                    is_error: true,
                    duration_ms: 1,
                    recovered_from_error_call_id: None,
                    approval: None,
                }],
                telemetry: TurnTelemetry::default(),
            },
            StepHarvestRecord {
                step_index: 2,
                reasoning: String::new(),
                think_circuit_broken: false,
                repetition_circuit_broken: false,
                assistant_content: "Found lib.rs".to_string(),
                finish_reason: Some("stop".to_string()),
                raw_tool_calls: Vec::new(),
                tool_results: vec![ToolCallHarvestRecord {
                    call_id: "call_good".to_string(),
                    name: "read_file".to_string(),
                    arguments_json: r#"{"path":"src/lib.rs"}"#.to_string(),
                    output: "1: pub mod config;".to_string(),
                    is_error: false,
                    duration_ms: 1,
                    recovered_from_error_call_id: None,
                    approval: None,
                }],
                telemetry: TurnTelemetry::default(),
            },
        ];
        link_turn_error_recoveries(&mut steps);
        assert_eq!(
            steps[1].tool_results[0]
                .recovered_from_error_call_id
                .as_deref(),
            Some("call_bad")
        );

        harvester
            .append_record(&SessionLogRecord::Turn(Box::new(TurnHarvestRecord {
                turn_index: 1,
                timestamp_unix_ms: 1735689601000,
                user_prompt: "Inspect lib".to_string(),
                compaction_anchor_id: None,
                steps,
                turn_error: None,
            })))
            .expect("appends turn");

        let resolved = SessionHarvester::resolve_session_file(&dir, "latest").expect("latest");
        let (loaded_header, records) = SessionHarvester::load_records(&resolved).expect("loads");
        assert_eq!(loaded_header.session_id, "axon-test1234");
        assert_eq!(loaded_header.tool_preset, ToolPreset::Colony);
        assert_eq!(records.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn recovery_linkage_enforces_cross_step_causality_and_matching_tool_family() {
        let mk_call = |call_id: &str, name: &str, is_error: bool| ToolCallHarvestRecord {
            call_id: call_id.to_string(),
            name: name.to_string(),
            arguments_json: "{}".to_string(),
            output: if is_error { "error" } else { "ok" }.to_string(),
            is_error,
            duration_ms: 1,
            recovered_from_error_call_id: None,
            approval: None,
        };

        // Step 1: parallel assistant batch where `read_file` fails (`ws_err`) alongside two
        // concurrent calls (`bash` in same family + `cerebro_ask` in different family), plus a
        // `hadron_dispatch` failure (`hadron_err`).
        // Step 2: `cerebro_save` succeeds (wrong family — must NOT claim `ws_err` or `hadron_err`),
        // then `edit_file` succeeds (same `"workspace"` family in a strictly later step -> claims `ws_err`).
        // Step 3: `hadron_watch` succeeds (same `"hadron"` family in a later step -> claims `hadron_err`).
        let mut steps = vec![
            StepHarvestRecord {
                step_index: 1,
                reasoning: String::new(),
                think_circuit_broken: false,
                repetition_circuit_broken: false,
                assistant_content: String::new(),
                finish_reason: Some("tool_calls".to_string()),
                raw_tool_calls: Vec::new(),
                tool_results: vec![
                    mk_call("ws_err", "read_file", true),
                    mk_call("ws_same_step_ok", "bash", false),
                    mk_call("cerebro_same_step_ok", "cerebro_ask", false),
                    mk_call("hadron_err", "hadron_dispatch", true),
                ],
                telemetry: TurnTelemetry::default(),
            },
            StepHarvestRecord {
                step_index: 2,
                reasoning: String::new(),
                think_circuit_broken: false,
                repetition_circuit_broken: false,
                assistant_content: String::new(),
                finish_reason: Some("tool_calls".to_string()),
                raw_tool_calls: Vec::new(),
                tool_results: vec![
                    mk_call("cerebro_step2_ok", "cerebro_save", false),
                    mk_call("ws_step2_ok", "edit_file", false),
                ],
                telemetry: TurnTelemetry::default(),
            },
            StepHarvestRecord {
                step_index: 3,
                reasoning: String::new(),
                think_circuit_broken: false,
                repetition_circuit_broken: false,
                assistant_content: "Done".to_string(),
                finish_reason: Some("stop".to_string()),
                raw_tool_calls: Vec::new(),
                tool_results: vec![mk_call("hadron_step3_ok", "hadron_watch", false)],
                telemetry: TurnTelemetry::default(),
            },
        ];

        link_turn_error_recoveries(&mut steps);

        // Same-step sibling calls must NEVER claim causal recovery before seeing the tool error.
        assert_eq!(steps[0].tool_results[1].recovered_from_error_call_id, None);
        assert_eq!(steps[0].tool_results[2].recovered_from_error_call_id, None);

        // Cross-step unrelated tool family (`cerebro_save`) must NOT consume workspace/hadron errors.
        assert_eq!(steps[1].tool_results[0].recovered_from_error_call_id, None);

        // Cross-step matching families link cleanly to their respective prior errors.
        assert_eq!(
            steps[1].tool_results[1]
                .recovered_from_error_call_id
                .as_deref(),
            Some("ws_err")
        );
        assert_eq!(
            steps[2].tool_results[0]
                .recovered_from_error_call_id
                .as_deref(),
            Some("hadron_err")
        );
    }
}
