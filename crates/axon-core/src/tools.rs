//! Built-in 4 workspace tools (`read_file`, `write_file`, `edit_file`, `bash`),
//! `AutoSafe` read-only shell classifier, workspace path confinement, and deterministic
//! head+tail output caps (`CHARTER.md` `D2`, `D5`, `D6`).

use std::{
    path::{Component, Path, PathBuf},
    process::Stdio,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::{fs, process::Command, time::timeout};

use crate::config::ApprovalMode;

pub const MAX_BASH_OUTPUT_BYTES: usize = 8 * 1024;
pub const MAX_READ_FILE_BYTES: usize = 12 * 1024;
pub const DEFAULT_READ_MAX_LINES: usize = 250;

/// OpenAI `/v1/chat/completions` function tool wrapper.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSchema {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionSchema,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionSchema {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Output of executing a single built-in or MCP tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolExecResult {
    pub content: String,
    pub is_error: bool,
    pub duration_ms: u64,
}

/// Pre-execution human approval decision (`D5`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SafetyVerdict {
    AutoAllow,
    RequireApproval { summary: String },
}

/// Return the 4 built-in workspace tool schemas in fixed prefix-cache-stable order (`D2`).
pub fn builtin_tool_schemas() -> Vec<ToolSchema> {
    vec![
        ToolSchema {
            kind: "function".to_string(),
            function: FunctionSchema {
                name: "read_file".to_string(),
                description: "Read numbered lines from a workspace file.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "start_line": { "type": "integer", "description": "1-indexed start" },
                        "end_line": { "type": "integer", "description": "1-indexed end" }
                    },
                    "required": ["path"]
                }),
            },
        },
        ToolSchema {
            kind: "function".to_string(),
            function: FunctionSchema {
                name: "write_file".to_string(),
                description: "Create or overwrite a UTF-8 file in the workspace.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"]
                }),
            },
        },
        ToolSchema {
            kind: "function".to_string(),
            function: FunctionSchema {
                name: "edit_file".to_string(),
                description: "Replace exact `target` with `replacement` in a workspace file."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "target": { "type": "string" },
                        "replacement": { "type": "string" }
                    },
                    "required": ["path", "target", "replacement"]
                }),
            },
        },
        ToolSchema {
            kind: "function".to_string(),
            function: FunctionSchema {
                name: "bash".to_string(),
                description: "Run a bash command in workspace (30s timeout, 8KB cap).".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "cmd": { "type": "string" },
                        "cwd": { "type": "string", "description": "Optional workspace subdir" }
                    },
                    "required": ["cmd"]
                }),
            },
        },
    ]
}

pub fn is_builtin_tool(name: &str) -> bool {
    matches!(name, "read_file" | "write_file" | "edit_file" | "bash")
}

/// Pure-fn safety classifier enforcing [`ApprovalMode`] (`D5`).
pub fn classify_tool_safety(tool_name: &str, args: &Value, mode: ApprovalMode) -> SafetyVerdict {
    if mode == ApprovalMode::Yolo {
        return SafetyVerdict::AutoAllow;
    }

    match tool_name {
        "read_file" | "cerebro_ask" | "cerebro_save" => SafetyVerdict::AutoAllow,
        // `cerebro_act` runs its dry-run first; server-side `confirm_id` prompts dynamically if guarded!
        "cerebro_act" => SafetyVerdict::AutoAllow,
        "write_file" => match mode {
            ApprovalMode::AutoSafe => SafetyVerdict::AutoAllow,
            ApprovalMode::Ask => {
                let path = args.get("path").and_then(Value::as_str).unwrap_or("<path>");
                let bytes = args
                    .get("content")
                    .and_then(Value::as_str)
                    .map_or(0, str::len);
                SafetyVerdict::RequireApproval {
                    summary: format!("write_file {path} ({bytes} bytes)"),
                }
            }
            ApprovalMode::Yolo => SafetyVerdict::AutoAllow,
        },
        "edit_file" => match mode {
            ApprovalMode::AutoSafe => SafetyVerdict::AutoAllow,
            ApprovalMode::Ask => {
                let path = args.get("path").and_then(Value::as_str).unwrap_or("<path>");
                SafetyVerdict::RequireApproval {
                    summary: format!("edit_file {path}"),
                }
            }
            ApprovalMode::Yolo => SafetyVerdict::AutoAllow,
        },
        "bash" => {
            let cmd = args.get("cmd").and_then(Value::as_str).unwrap_or("");
            if mode == ApprovalMode::AutoSafe && is_readonly_safe_bash(cmd) {
                SafetyVerdict::AutoAllow
            } else {
                SafetyVerdict::RequireApproval {
                    summary: format!("bash: {}", preview_one_line(cmd, 110)),
                }
            }
        }
        other => SafetyVerdict::RequireApproval {
            summary: format!("{other}: {}", preview_one_line(&args.to_string(), 96)),
        },
    }
}

/// Strictly pure read-only single-command allowlist for `ApprovalMode::AutoSafe`.
/// Any shell metacharacter (`|`, `;`, `&`, `>`, `<`, `` ` ``, `$`, newlines) requires approval.
pub fn is_readonly_safe_bash(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed
        .chars()
        .any(|c| matches!(c, ';' | '|' | '&' | '>' | '<' | '`' | '$' | '\n' | '\r'))
    {
        return false;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    let Some(&prog) = tokens.first() else {
        return false;
    };
    match prog {
        "pwd" | "whoami" | "uname" | "date" | "df" | "du" | "which" => true,
        "ls" | "cat" | "head" | "tail" | "wc" | "stat" | "file" | "rg" | "grep" => true,
        "find" => !tokens.iter().any(|t| {
            matches!(
                *t,
                "-exec" | "-execdir" | "-ok" | "-delete" | "-fls" | "-fprint"
            )
        }),
        "git" => matches!(
            tokens.get(1).copied(),
            Some("status" | "diff" | "log" | "branch" | "show" | "rev-parse" | "remote")
        ),
        "rustc" | "cargo" => matches!(tokens.get(1).copied(), Some("--version" | "-V")),
        _ => false,
    }
}

/// Execute one of the 4 built-in workspace tools inside `workspace_root`.
pub async fn execute_builtin_tool(
    name: &str,
    args: &Value,
    workspace_root: &Path,
    bash_timeout_secs: u64,
) -> ToolExecResult {
    let started = Instant::now();
    let outcome = match name {
        "read_file" => exec_read_file(args, workspace_root).await,
        "write_file" => exec_write_file(args, workspace_root).await,
        "edit_file" => exec_edit_file(args, workspace_root).await,
        "bash" => exec_bash(args, workspace_root, bash_timeout_secs).await,
        other => Err(anyhow::anyhow!("unknown built-in tool '{other}'")),
    };
    let duration_ms = started.elapsed().as_millis() as u64;
    match outcome {
        Ok(content) => ToolExecResult {
            content,
            is_error: false,
            duration_ms,
        },
        Err(err) => ToolExecResult {
            content: format!("error: {err:#}"),
            is_error: true,
            duration_ms,
        },
    }
}

/// Resolve `raw_path` strictly inside `workspace_root`, preventing `..` or symlink traversal outside the workspace.
pub fn resolve_workspace_path(
    workspace_root: &Path,
    raw_path: &str,
    must_exist: bool,
) -> Result<PathBuf> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        bail!("path cannot be empty");
    }
    let canon_root = workspace_root
        .canonicalize()
        .with_context(|| format!("invalid workspace root {}", workspace_root.display()))?;

    let candidate = {
        let p = Path::new(trimmed);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            canon_root.join(p)
        }
    };

    // Normalize lexical `..` and `.` components first.
    let mut normalized = PathBuf::new();
    for comp in candidate.components() {
        match comp {
            Component::Prefix(p) => normalized.push(p.as_os_str()),
            Component::RootDir => normalized.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    bail!("path '{trimmed}' escapes root");
                }
            }
            Component::Normal(seg) => normalized.push(seg),
        }
    }

    if !normalized.starts_with(&canon_root) {
        bail!(
            "path '{}' escapes workspace root '{}'",
            trimmed,
            canon_root.display()
        );
    }

    if must_exist {
        let canon_target = normalized
            .canonicalize()
            .with_context(|| format!("cannot open '{}'", trimmed))?;
        if !canon_target.starts_with(&canon_root) {
            bail!(
                "symlink target '{}' escapes workspace root '{}'",
                canon_target.display(),
                canon_root.display()
            );
        }
        return Ok(canon_target);
    }

    // For new files (`write_file`), verify the deepest existing ancestor stays inside `canon_root`.
    let mut ancestor = normalized.as_path();
    while !ancestor.exists() {
        if let Some(parent) = ancestor.parent() {
            ancestor = parent;
        } else {
            break;
        }
    }
    if ancestor.exists() {
        let canon_anc = ancestor.canonicalize()?;
        if !canon_anc.starts_with(&canon_root) {
            bail!(
                "ancestor '{}' escapes workspace root '{}'",
                canon_anc.display(),
                canon_root.display()
            );
        }
    }

    Ok(normalized)
}

async fn exec_read_file(args: &Value, workspace_root: &Path) -> Result<String> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .context("missing 'path' string")?;
    let target = resolve_workspace_path(workspace_root, raw_path, true)?;
    let text = fs::read_to_string(&target)
        .await
        .with_context(|| format!("failed to read '{}' as UTF-8 text", raw_path))?;

    let lines: Vec<&str> = text.lines().collect();
    let total_lines = lines.len();
    if total_lines == 0 {
        return Ok(format!("{raw_path} (empty file, 0 lines)"));
    }

    let start = args
        .get("start_line")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    if start > total_lines {
        bail!("start_line {start} exceeds file length ({total_lines} lines)");
    }

    let default_end = (start + DEFAULT_READ_MAX_LINES - 1).min(total_lines);
    let requested_end = args
        .get("end_line")
        .and_then(Value::as_u64)
        .map_or(default_end, |e| (e as usize).clamp(start, total_lines));
    let end = requested_end.min(start + DEFAULT_READ_MAX_LINES - 1);

    let mut out = format!("{raw_path} (lines {start}-{end} of {total_lines}):\n");
    let mut last_rendered = start - 1;
    for (idx, line) in lines
        .iter()
        .enumerate()
        .skip(start - 1)
        .take(end - start + 1)
    {
        let formatted = format!("{:>4}: {}\n", idx + 1, line);
        if out.len() + formatted.len() > MAX_READ_FILE_BYTES {
            out.push_str(&format!(
                "... [capped at {} bytes after line {}; pass start_line={} to continue]",
                MAX_READ_FILE_BYTES,
                last_rendered,
                last_rendered + 1
            ));
            return Ok(out);
        }
        out.push_str(&formatted);
        last_rendered = idx + 1;
    }

    if end < total_lines {
        out.push_str(&format!(
            "... [{} more lines; pass start_line={} to continue]",
            total_lines - end,
            end + 1
        ));
    }
    Ok(out)
}

async fn exec_write_file(args: &Value, workspace_root: &Path) -> Result<String> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .context("missing 'path' string")?;
    let content = args
        .get("content")
        .and_then(Value::as_str)
        .context("missing 'content' string")?;
    let target = resolve_workspace_path(workspace_root, raw_path, false)?;
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).await?;
    }
    fs::write(&target, content).await?;
    let line_count = content.lines().count();
    Ok(format!(
        "wrote {} ({} bytes, {} lines)",
        raw_path,
        content.len(),
        line_count
    ))
}

async fn exec_edit_file(args: &Value, workspace_root: &Path) -> Result<String> {
    let raw_path = args
        .get("path")
        .and_then(Value::as_str)
        .context("missing 'path' string")?;
    let target_str = args
        .get("target")
        .and_then(Value::as_str)
        .context("missing 'target' string")?;
    let replacement = args
        .get("replacement")
        .and_then(Value::as_str)
        .context("missing 'replacement' string")?;
    if target_str.is_empty() {
        bail!("'target' must not be empty");
    }

    let path = resolve_workspace_path(workspace_root, raw_path, true)?;
    let existing = fs::read_to_string(&path).await?;
    let matches = existing.matches(target_str).count();
    if matches == 0 {
        bail!("'target' not found in {raw_path} (read the file first to verify exact whitespace)");
    }

    let updated = existing.replace(target_str, replacement);
    fs::write(&path, &updated).await?;
    Ok(format!(
        "edited {raw_path} ({matches} replacement{}, {} -> {} bytes)",
        if matches == 1 { "" } else { "s" },
        existing.len(),
        updated.len()
    ))
}

async fn exec_bash(args: &Value, workspace_root: &Path, bash_timeout_secs: u64) -> Result<String> {
    let cmd = args
        .get("cmd")
        .and_then(Value::as_str)
        .context("missing 'cmd' string")?;
    let cwd = match args.get("cwd").and_then(Value::as_str) {
        Some(sub) if !sub.trim().is_empty() => resolve_workspace_path(workspace_root, sub, true)?,
        _ => workspace_root.to_path_buf(),
    };

    let mut child_cmd = Command::new("bash");
    child_cmd
        .arg("-c")
        .arg(cmd)
        .current_dir(&cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let output = timeout(Duration::from_secs(bash_timeout_secs), child_cmd.output())
        .await
        .map_err(|_| anyhow::anyhow!("command timed out after {bash_timeout_secs}s"))?
        .context("failed to spawn bash")?;

    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    let mut combined = String::new();
    if !stdout.is_empty() {
        combined.push_str(&stdout);
    }
    if !stderr.is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str("[stderr]\n");
        combined.push_str(&stderr);
    }
    if combined.trim().is_empty() {
        combined = "(no output)".to_string();
    }

    let capped = truncate_head_tail(&combined, MAX_BASH_OUTPUT_BYTES);
    Ok(format!("exit_code: {code}\n{capped}"))
}

/// Deterministically cap UTF-8 text to `max_bytes` keeping equal head and tail context (`D6`).
pub fn truncate_head_tail(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let half = max_bytes / 2;
    let mut head_end = half.min(text.len());
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = text.len().saturating_sub(half);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    if head_end >= tail_start {
        return text[..head_end].to_string();
    }
    let omitted = tail_start - head_end;
    format!(
        "{}\n... [truncated {} bytes] ...\n{}",
        &text[..head_end],
        omitted,
        &text[tail_start..]
    )
}

pub fn preview_one_line(text: &str, max_chars: usize) -> String {
    let single: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let count = single.chars().count();
    if count <= max_chars {
        single
    } else {
        let head: String = single.chars().take(max_chars.saturating_sub(1)).collect();
        format!("{head}…")
    }
}

/// Repair Qwen3/Dory2 XML `<parameter=...>` / `< parameter=...>` spillover inside JSON string
/// values when an upstream server's XML->JSON tool converter misses whitespace after `<`.
pub fn sanitize_slm_tool_args(mut args: Value) -> Value {
    let Some(obj) = args.as_object_mut() else {
        return args;
    };
    let mut recovered: Vec<(String, String)> = Vec::new();
    for (_, val) in obj.iter_mut() {
        let Some(s) = val.as_str() else {
            continue;
        };
        let Some(cut) = s.find("</parameter>") else {
            continue;
        };
        let clean_head = s[..cut].trim().to_string();
        let mut rest = &s[cut + "</parameter>".len()..];

        // Recover any trailing `<parameter=name>val` or `< parameter=name>val` pairs.
        while let Some(lt) = rest.find('<') {
            let after_lt = rest[lt + 1..].trim_start();
            if let Some(after_kw) = after_lt.strip_prefix("parameter=")
                && let Some(gt) = after_kw.find('>')
            {
                let key = after_kw[..gt].trim().to_string();
                let val_region = &after_kw[gt + 1..];
                let end = val_region
                    .find("</parameter>")
                    .or_else(|| val_region.find('<'))
                    .unwrap_or(val_region.len());
                let extracted_val = val_region[..end].trim().to_string();
                if !key.is_empty() && !extracted_val.is_empty() {
                    recovered.push((key, extracted_val));
                }
                rest = &val_region[end..];
            } else if let Some(gt) = after_lt.find('>') {
                rest = &after_lt[gt + 1..];
            } else {
                break;
            }
        }
        *val = Value::String(clean_head);
    }
    for (k, v) in recovered {
        obj.entry(k).or_insert(Value::String(v));
    }
    args
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn autosafe_bash_allows_readonly_and_gates_mutations_or_pipes() {
        assert!(is_readonly_safe_bash("ls -la crates"));
        assert!(is_readonly_safe_bash("git status --short"));
        assert!(is_readonly_safe_bash("rg -n SessionEvent crates/"));
        assert!(is_readonly_safe_bash("find crates -name *.rs"));

        assert!(!is_readonly_safe_bash("find . -delete"));
        assert!(!is_readonly_safe_bash("ls | xargs rm"));
        assert!(!is_readonly_safe_bash("cat foo > bar"));
        assert!(!is_readonly_safe_bash("rm -rf target"));
        assert!(!is_readonly_safe_bash("cargo test"));
        assert!(!is_readonly_safe_bash("echo $(whoami)"));
    }

    #[test]
    fn head_tail_truncation_respects_utf8_char_boundaries() {
        let sample = "↯αβγ".repeat(600);
        let capped = truncate_head_tail(&sample, 256);
        assert!(capped.contains("[truncated "));
        assert!(capped.starts_with("↯αβγ"));
        assert!(capped.ends_with("↯αβγ"));
    }

    #[tokio::test]
    async fn workspace_file_tools_confine_paths_and_roundtrip() {
        let dir = std::env::temp_dir().join(format!("axon-tools-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir).await;
        fs::create_dir_all(&dir).await.unwrap();

        // Reject traversal outside workspace
        let escape = resolve_workspace_path(&dir, "../outside.txt", false);
        assert!(escape.is_err());

        // Write -> Edit -> Read roundtrip
        let w = execute_builtin_tool(
            "write_file",
            &json!({"path": "sub/hello.txt", "content": "alpha\nbeta\ngamma\n"}),
            &dir,
            5,
        )
        .await;
        assert!(!w.is_error, "{}", w.content);

        let e = execute_builtin_tool(
            "edit_file",
            &json!({"path": "sub/hello.txt", "target": "beta", "replacement": "BETA_2"}),
            &dir,
            5,
        )
        .await;
        assert!(!e.is_error, "{}", e.content);

        let r = execute_builtin_tool(
            "read_file",
            &json!({"path": "sub/hello.txt", "start_line": 1, "end_line": 3}),
            &dir,
            5,
        )
        .await;
        assert!(!r.is_error);
        assert!(r.content.contains("   2: BETA_2"));

        let _ = fs::remove_dir_all(&dir).await;
    }

    #[test]
    fn sanitizes_dory2_xml_parameter_spillover_in_tool_args() {
        // Real captured Dory2.0-4B-NPU2 DFlash-2 spillover (`2026-12-27` live run)
        let raw = json!({
            "question": "What are the Dory2.0-4B-NPU2 XDNA 2 speeds?\n</parameter>\n< parameter=detail>\nconcise"
        });
        let fixed = sanitize_slm_tool_args(raw);
        assert_eq!(
            fixed["question"],
            "What are the Dory2.0-4B-NPU2 XDNA 2 speeds?"
        );
        assert_eq!(fixed["detail"], "concise");
    }
}
