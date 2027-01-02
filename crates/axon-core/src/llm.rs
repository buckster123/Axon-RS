//! Streaming OpenAI / `FastFlowLM` `/v1/chat/completions` SSE client, inline `<think>` &
//! `<tool_call>` fallback parsers, and first-class NPU telemetry (`CHARTER.md` `D3`, `D8`).

use std::{collections::BTreeMap, time::Instant};

use anyhow::{Context, Result, bail};
use futures::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{sampling::SamplingParams, tools::ToolSchema};

/// Wire message in `/v1/chat/completions` conversation history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallSpec>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: "system".to_string(),
            content: Some(text.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: Some(text.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCallSpec>,
    ) -> Self {
        Self {
            role: "assistant".to_string(),
            content,
            // Do not re-send old `<think>` blocks in multi-turn history — saves NPU prefill & KV!
            reasoning_content: reasoning_content.filter(|s| !s.is_empty()).and(None),
            tool_calls: if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls)
            },
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool_result(
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: "tool".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
            name: Some(name.into()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallSpec {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// First-class NPU / OpenAI turn performance telemetry (`CHARTER.md` `D8`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TurnTelemetry {
    pub model: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    pub active_kv_tokens: Option<u32>,
    pub max_kv_tokens: Option<u32>,
    pub kv_occupancy_pct: Option<f64>,
    pub prefill_tps: Option<f64>,
    pub decode_tps: Option<f64>,
    pub ttft_ms: u64,
    pub wall_ms: u64,
    pub prefix_cache_lookup: Option<String>,
    #[serde(default)]
    pub think_circuit_broken: bool,
    #[serde(default)]
    pub repetition_circuit_broken: bool,
}

impl TurnTelemetry {
    pub fn is_cache_hit(&self) -> Option<bool> {
        if let Some(ref lookup) = self.prefix_cache_lookup {
            return Some(!lookup.eq_ignore_ascii_case("miss"));
        }
        if self.cached_tokens > 0 {
            return Some(true);
        }
        None
    }
}

/// Incremental delta callbacks emitted while reading an SSE completion stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Think(String),
    Text(String),
    ToolDrafting { name: String, bytes: usize },
}

/// Completed assistant response assembled from SSE or JSON response.
#[derive(Debug, Clone)]
pub struct AssistantTurnOutput {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCallSpec>,
    pub finish_reason: Option<String>,
    pub telemetry: TurnTelemetry,
}

#[derive(Clone)]
pub struct LlmClient {
    http: Client,
}

impl Default for LlmClient {
    fn default() -> Self {
        Self::new()
    }
}

/// Parameters for a single `/v1/chat/completions` invocation.
pub struct ChatRequest<'a> {
    pub endpoint_url: &'a str,
    pub api_key: Option<&'a str>,
    pub model: &'a str,
    pub messages: &'a [ChatMessage],
    pub tools: &'a [ToolSchema],
    pub sampling: SamplingParams,
}

const THINK_BREAKER_BRIDGE_INITIAL: &str =
    "Concluding analysis: emit the concise response or tool call now.";
const THINK_BREAKER_BRIDGE_AFTER_TOOL: &str =
    "Concluding analysis: use the tool results above to answer concisely now.";
const THINK_BREAKER_UI_NOTICE: &str = "\n[↯ think circuit-breaker: concluding analysis]\n";

const REPETITION_STREAM_CHECK_MIN_BYTES: usize = 300;
const REPETITION_MIN_LINE_CHARS: usize = 18;
const REPETITION_MIN_CONSECUTIVE_LINES: usize = 4;
const REPETITION_BLOCK_GATE_MIN_BYTES: usize = 600;
const REPETITION_MIN_CONSECUTIVE_BLOCKS: usize = 3;

#[inline]
fn should_send_repetition_penalty(repetition_penalty: f32) -> bool {
    (repetition_penalty - 1.0).abs() > 1e-6
}

fn error_mentions_repetition_penalty_rejection(err_body: &str) -> bool {
    let lower = err_body.to_ascii_lowercase();
    lower.contains("repetition_penalty")
        || lower.contains("unknown")
        || lower.contains("unrecognized")
        || lower.contains("extra inputs")
        || lower.contains("extra_forbidden")
}

/// Pure, UTF-8-safe rolling repetition circuit-breaker (`CHARTER.md` `D3`, `MSG-078`).
///
/// Never slices at non-character boundaries. Returns `true` when either:
/// 1. The tail of `text` contains `>= 4` consecutive identical non-empty trimmed lines of
///    `>= 18` Unicode chars each (tolerating an in-progress trailing prefix of the 5th copy
///    during multi-token `DFlash-2` SSE chunks), OR
/// 2. Once `text.len() >= 600`, the tail of `text` contains `>= 3` consecutive identical
///    `80`-byte or `140`-byte UTF-8-aligned blocks (or periodic UTF-8-aligned blocks in
///    `76..=420` bytes covering multi-byte codepoints cleanly).
#[must_use]
pub fn has_degenerate_repetition(text: &str) -> bool {
    find_degenerate_repetition_cut(text).is_some()
}

/// Trim trailing duplicate copies from a buffer that tripped [`has_degenerate_repetition`],
/// keeping the clean non-repeating prefix (including the first occurrence of the repeated
/// line/block) and guaranteed never to slice at a non-UTF-8 char boundary.
#[must_use]
pub fn trim_degenerate_repetition(text: &str) -> &str {
    if let Some(cut) = find_degenerate_repetition_cut(text) {
        let safe_cut = text.floor_char_boundary(cut.min(text.len()));
        let prefix = text[..safe_cut].trim_end();
        if !prefix.is_empty() {
            return prefix;
        }
    }
    text.trim_end()
}

fn find_degenerate_repetition_cut(text: &str) -> Option<usize> {
    if let Some(cut) = find_repeated_tail_line_cut(text) {
        return Some(cut);
    }
    if text.len() >= REPETITION_BLOCK_GATE_MIN_BYTES {
        if let Some(cut) = find_repeated_tail_block_cut(text) {
            return Some(cut);
        }
        let trimmed = text.trim_end_matches([' ', '\t', '\r', '\n']);
        if trimmed.len() < text.len()
            && trimmed.len() >= REPETITION_BLOCK_GATE_MIN_BYTES
            && let Some(cut) = find_repeated_tail_block_cut(trimmed)
        {
            return Some(cut);
        }
    }
    None
}

fn pop_last_non_empty_line(text: &str, cursor: usize) -> Option<(usize, usize, &str, usize)> {
    let trimmed_len = text[..cursor]
        .trim_end_matches(['\n', '\r', ' ', '\t'])
        .len();
    if trimmed_len == 0 {
        return None;
    }
    let line_start = text[..trimmed_len].rfind('\n').map_or(0, |idx| idx + 1);
    let raw_line = &text[line_start..trimmed_len];
    let trimmed = raw_line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let next_cursor = text[..line_start]
        .trim_end_matches(['\n', '\r', ' ', '\t'])
        .len();
    Some((line_start, trimmed_len, trimmed, next_cursor))
}

fn count_consecutive_tail_lines(
    text: &str,
    target_trimmed: &str,
    mut next_cursor: usize,
    mut earliest_end: usize,
) -> (usize, usize) {
    let mut count = 1usize;
    while next_cursor > 0 {
        let Some((_, p_end, p_trimmed, p_next)) = pop_last_non_empty_line(text, next_cursor) else {
            break;
        };
        if p_trimmed == target_trimmed {
            count += 1;
            earliest_end = p_end;
            next_cursor = p_next;
        } else {
            break;
        }
    }
    (count, earliest_end)
}

fn find_repeated_tail_line_cut(text: &str) -> Option<usize> {
    let h_trimmed = text.trim_end_matches([' ', '\t', '\r']);
    if h_trimmed.is_empty() {
        return None;
    }
    let ended_with_newline = h_trimmed.as_bytes()[h_trimmed.len() - 1] == b'\n';
    let (_, last_end, last_trimmed, prev_cursor) = pop_last_non_empty_line(text, h_trimmed.len())?;

    // 1. Direct match on the final non-empty line.
    if last_trimmed.chars().count() >= REPETITION_MIN_LINE_CHARS {
        let (count, earliest_end) =
            count_consecutive_tail_lines(text, last_trimmed, prev_cursor, last_end);
        if count >= REPETITION_MIN_CONSECUTIVE_LINES {
            return Some(earliest_end);
        }
    }

    // 2. Multi-token speculative SSE chunk landed mid-(k+1)-th repetition (`!ended_with_newline`
    //    and `last_trimmed` is a prefix of the immediately preceding repeated line).
    if !ended_with_newline
        && prev_cursor > 0
        && let Some((_, target_end, target_trimmed, before_target)) =
            pop_last_non_empty_line(text, prev_cursor)
        && target_trimmed.chars().count() >= REPETITION_MIN_LINE_CHARS
        && target_trimmed.starts_with(last_trimmed)
    {
        let (count, earliest_end) =
            count_consecutive_tail_lines(text, target_trimmed, before_target, target_end);
        if count >= REPETITION_MIN_CONSECUTIVE_LINES {
            return Some(earliest_end);
        }
    }

    None
}

fn find_repeated_tail_block_cut(text: &str) -> Option<usize> {
    let end = text.len();
    if end < REPETITION_BLOCK_GATE_MIN_BYTES {
        return None;
    }
    let bytes = text.as_bytes();

    // First test exact UTF-8-aligned `80`-byte and `140`-byte blocks, then general UTF-8-aligned
    // periods `76..=420` (which covers multi-byte `┌─`, `→`, `æøå` shifts and shorter periods
    // via integer multiples `m * p in 76..=150` once `>= 228` consecutive repeated bytes accrue).
    let max_period = (end / REPETITION_MIN_CONSECUTIVE_BLOCKS).min(420);
    if max_period < 76 {
        return None;
    }

    let mut matched_period: Option<usize> = None;
    for anchor in [80usize, 140usize] {
        let aligned_start = text.floor_char_boundary(end.saturating_sub(anchor));
        let p = end - aligned_start;
        if (76..=max_period).contains(&p) && tail_has_three_identical_utf8_blocks(text, p) {
            matched_period = Some(p);
            break;
        }
    }
    if matched_period.is_none() {
        for p in 76..=max_period {
            if bytes[end - 1] != bytes[end - 1 - p] || bytes[end - 1] != bytes[end - 1 - 2 * p] {
                continue;
            }
            if tail_has_three_identical_utf8_blocks(text, p) {
                matched_period = Some(p);
                break;
            }
        }
    }

    let big_p = matched_period?;
    let last_block = &text[end - big_p..end];

    // Reduce `big_p` to its smallest UTF-8-aligned divisor `unit_p >= 8` (so e.g. a 20-byte
    // phrase caught at `4 * 20 = 80` keeps 1 clean 20-byte copy rather than 4).
    let mut unit_p = big_p;
    for cand in 8..big_p {
        if big_p.is_multiple_of(cand)
            && text.is_char_boundary(end - cand)
            && last_block[..big_p - cand] == last_block[cand..]
        {
            unit_p = cand;
            break;
        }
    }

    let mut raw_start = end - REPETITION_MIN_CONSECUTIVE_BLOCKS * big_p;
    while raw_start > 0 && bytes[raw_start - 1] == bytes[raw_start - 1 + unit_p] {
        raw_start -= 1;
    }
    while raw_start < end && !text.is_char_boundary(raw_start) {
        raw_start += 1;
    }

    // If `raw_start` backed into a shared suffix of the preceding line, snap forward to the
    // newline boundary so the preceding line and the first repeated stanza both stay whole.
    if raw_start > 0
        && bytes[raw_start - 1] != b'\n'
        && raw_start + unit_p <= end
        && let Some(rel_nl) = text[raw_start..raw_start + unit_p].find('\n')
    {
        let after_nl = raw_start + rel_nl + 1;
        if after_nl + 2 * unit_p <= end {
            raw_start = after_nl;
        }
    }

    let keep_end = (raw_start + unit_p).min(end);
    Some(text.floor_char_boundary(keep_end))
}

#[inline]
fn tail_has_three_identical_utf8_blocks(text: &str, p: usize) -> bool {
    let end = text.len();
    if p == 0 || end < REPETITION_MIN_CONSECUTIVE_BLOCKS * p {
        return false;
    }
    let i1 = end - 3 * p;
    let i2 = end - 2 * p;
    let i3 = end - p;
    if !text.is_char_boundary(i1) || !text.is_char_boundary(i2) || !text.is_char_boundary(i3) {
        return false;
    }
    let b3 = &text[i3..end];
    if b3.trim().is_empty() {
        return false;
    }
    &text[i1..i2] == b3 && &text[i2..i3] == b3
}

fn unescape_json_newlines_tail(raw_args: &str, max_tail_bytes: usize) -> String {
    let start = raw_args.floor_char_boundary(raw_args.len().saturating_sub(max_tail_bytes));
    raw_args[start..]
        .replace("\\r\\n", "\n")
        .replace("\\n", "\n")
}

/// Snap `reasoning` to at most `max_bytes` UTF-8 bytes on a clean newline or clause boundary,
/// guaranteed never to panic or slice mid-codepoint (`┌─`, `│`, `→`, `—`, `æøå`, 4-byte emoji).
#[must_use]
pub fn snap_think_to_clause_boundary(reasoning: &str, max_bytes: usize) -> &str {
    if max_bytes == 0 || reasoning.is_empty() {
        return "";
    }
    if reasoning.len() <= max_bytes {
        return reasoning.trim_end();
    }
    let hard_end = reasoning.floor_char_boundary(max_bytes);
    if hard_end == 0 {
        return "";
    }
    let prefix = &reasoning[..hard_end];
    let search_floor = prefix.floor_char_boundary(hard_end / 2);

    if let Some(rel_nl) = prefix[search_floor..].rfind('\n') {
        let cut = search_floor + rel_nl;
        let trimmed = prefix[..cut].trim_end();
        if !trimmed.is_empty() {
            return trimmed;
        }
    }

    for punct in [". ", "; ", ": ", "! ", "? ", ", "] {
        if let Some(rel_p) = prefix[search_floor..].rfind(punct) {
            let cut = search_floor + rel_p + 1;
            if prefix.is_char_boundary(cut) {
                let trimmed = prefix[..cut].trim_end();
                if !trimmed.is_empty() {
                    return trimmed;
                }
            }
        }
    }

    if let Some((byte_idx, _)) = prefix[search_floor..]
        .char_indices()
        .rev()
        .find(|(_, ch)| ch.is_whitespace())
    {
        let cut = search_floor + byte_idx;
        let trimmed = prefix[..cut].trim_end();
        if !trimmed.is_empty() {
            return trimmed;
        }
    }

    prefix.trim_end()
}

impl LlmClient {
    pub fn new() -> Self {
        let http = Client::builder()
            .tcp_keepalive(std::time::Duration::from_secs(30))
            .connect_timeout(std::time::Duration::from_secs(10))
            .timeout(std::time::Duration::from_secs(300))
            .build()
            .expect("reqwest rustls client builds");
        Self { http }
    }

    pub fn http_client(&self) -> &Client {
        &self.http
    }

    /// Execute one streaming `/v1/chat/completions` turn, invoking `on_delta` live as tokens arrive.
    ///
    /// When `sampling.max_think_chars > 0` and unclosed `<think>` reasoning exceeds the ceiling before
    /// `</think>`, visible text, or `tool_calls` appear (`CHARTER.md` `D3`), Phase 1 is aborted cleanly
    /// and Phase 2 resumes via `"continue_final_message": true` (`temperature = 0.2`) with an HTTP `400`
    /// fallback for strict non-`FastFlowLM`/vLLM endpoints.
    pub async fn stream_chat<F>(
        &self,
        req_spec: ChatRequest<'_>,
        mut on_delta: F,
    ) -> Result<AssistantTurnOutput>
    where
        F: FnMut(StreamDelta),
    {
        let ChatRequest {
            endpoint_url,
            api_key,
            model,
            messages,
            tools,
            sampling,
        } = req_spec;
        let url = format!("{}/chat/completions", endpoint_url.trim_end_matches('/'));
        let mut include_stream_options = true;
        let mut include_repetition_penalty =
            should_send_repetition_penalty(sampling.repetition_penalty);
        let mut body = json!({
            "model": model,
            "messages": messages,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "presence_penalty": sampling.presence_penalty,
            "max_tokens": sampling.max_tokens,
            "reasoning_effort": sampling.reasoning_effort.as_str(),
            "stream": true,
            "stream_options": { "include_usage": true }
        });
        if include_repetition_penalty {
            body["repetition_penalty"] = json!(sampling.repetition_penalty);
        }
        if !tools.is_empty() {
            body["tools"] = serde_json::to_value(tools)?;
        }

        let started = Instant::now();
        let mut req = self.http.post(&url).json(&body);
        if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
            req = req.bearer_auth(key);
        }

        let mut resp = req
            .send()
            .await
            .with_context(|| format!("failed to connect to LLM endpoint {url}"))?;

        // Fallback if a strict OpenAI-compatible server rejects `repetition_penalty` (HTTP 400/422)
        // or `stream_options` (HTTP 400).
        if matches!(
            resp.status(),
            reqwest::StatusCode::BAD_REQUEST | reqwest::StatusCode::UNPROCESSABLE_ENTITY
        ) {
            let mut err_status = resp.status();
            let mut err_body = resp.text().await.unwrap_or_default();
            let mut recovered_resp: Option<reqwest::Response> = None;

            if include_repetition_penalty && error_mentions_repetition_penalty_rejection(&err_body)
            {
                include_repetition_penalty = false;
                if let Some(obj) = body.as_object_mut() {
                    obj.remove("repetition_penalty");
                }
                let mut retry_req = self.http.post(&url).json(&body);
                if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
                    retry_req = retry_req.bearer_auth(key);
                }
                let retry_resp = retry_req.send().await?;
                if retry_resp.status().is_success() {
                    recovered_resp = Some(retry_resp);
                } else {
                    err_status = retry_resp.status();
                    err_body = retry_resp.text().await.unwrap_or_default();
                }
            }

            if recovered_resp.is_none()
                && err_status == reqwest::StatusCode::BAD_REQUEST
                && include_stream_options
            {
                if let Some(obj) = body.as_object_mut() {
                    obj.remove("stream_options");
                }
                let mut retry_req = self.http.post(&url).json(&body);
                if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
                    retry_req = retry_req.bearer_auth(key);
                }
                let retry_resp = retry_req.send().await?;
                if retry_resp.status().is_success() {
                    include_stream_options = false;
                    recovered_resp = Some(retry_resp);
                } else {
                    err_status = retry_resp.status();
                    err_body = retry_resp.text().await.unwrap_or_default();
                    if matches!(
                        err_status,
                        reqwest::StatusCode::BAD_REQUEST
                            | reqwest::StatusCode::UNPROCESSABLE_ENTITY
                    ) && include_repetition_penalty
                        && error_mentions_repetition_penalty_rejection(&err_body)
                    {
                        include_stream_options = false;
                        include_repetition_penalty = false;
                        if let Some(obj) = body.as_object_mut() {
                            obj.remove("repetition_penalty");
                        }
                        let mut retry2 = self.http.post(&url).json(&body);
                        if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
                            retry2 = retry2.bearer_auth(key);
                        }
                        let retry2_resp = retry2.send().await?;
                        if retry2_resp.status().is_success() {
                            recovered_resp = Some(retry2_resp);
                        } else {
                            err_status = retry2_resp.status();
                            err_body = retry2_resp.text().await.unwrap_or_default();
                        }
                    }
                }
            }

            match recovered_resp {
                Some(ok_resp) => resp = ok_resp,
                None => bail!(
                    "LLM HTTP {err_status} from {url}: {}",
                    truncate_err(&err_body)
                ),
            }
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            bail!("LLM HTTP {status} from {url}: {}", truncate_err(&err_body));
        }

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        // Support servers that ignore `stream: true` and return plain `application/json`.
        if content_type.contains("application/json") && !content_type.contains("event-stream") {
            let raw = resp.text().await?;
            let wall_ms = started.elapsed().as_millis() as u64;
            let out = parse_non_streaming_response(&raw, model, wall_ms)?;
            if !out.reasoning.is_empty() {
                on_delta(StreamDelta::Think(out.reasoning.clone()));
            }
            if !out.content.is_empty() {
                on_delta(StreamDelta::Text(out.content.clone()));
            }
            return Ok(out);
        }

        let mut acc = SseAssembler::new(model.to_string(), started);
        let mut line_buf = String::new();
        let mut byte_stream = resp.bytes_stream();
        let mut tripped_think_cap = false;
        let mut tripped_repetition_cap = false;

        'phase1: while let Some(chunk_res) = byte_stream.next().await {
            let chunk = chunk_res.context("error reading SSE stream chunk")?;
            let text = String::from_utf8_lossy(&chunk);
            line_buf.push_str(&text);

            while let Some(nl) = line_buf.find('\n') {
                let line = line_buf[..nl].trim_end_matches('\r').to_string();
                line_buf.drain(..=nl);
                acc.feed_line(&line, &mut on_delta)?;
                if sampling.max_think_chars > 0
                    && !acc.think_breaker_disarmed()
                    && acc.reasoning_len() >= sampling.max_think_chars
                {
                    tripped_think_cap = true;
                    break 'phase1;
                }
                if acc.should_abort_for_repetition() {
                    tripped_repetition_cap = true;
                    break 'phase1;
                }
            }
        }
        if !tripped_think_cap && !tripped_repetition_cap && !line_buf.trim().is_empty() {
            let tail = line_buf.trim_end_matches('\r').to_string();
            acc.feed_line(&tail, &mut on_delta)?;
            if sampling.max_think_chars > 0
                && !acc.think_breaker_disarmed()
                && acc.reasoning_len() >= sampling.max_think_chars
            {
                tripped_think_cap = true;
            } else if acc.should_abort_for_repetition() {
                tripped_repetition_cap = true;
            }
        }

        if tripped_repetition_cap {
            // Drop Phase-1 HTTP stream immediately (`FastFlowLM` `is_cancelled()` halts NPU decode).
            drop(byte_stream);
            return Ok(acc.finish_with_repetition_breaker());
        }

        if !tripped_think_cap {
            return Ok(acc.finish());
        }

        // Drop Phase-1 stream immediately so upstream (`FastFlowLM` `is_cancelled()`) stops decoding `<think>`.
        drop(byte_stream);

        let phase1_ttft_ms = acc
            .first_token_at
            .map(|t| t.duration_since(started).as_millis() as u64);
        let phase1_reasoning_est_tokens = ((acc.reasoning_len() as u32) / 4).max(1);
        let snapped =
            snap_think_to_clause_boundary(&acc.reasoning, sampling.max_think_chars).to_string();
        on_delta(StreamDelta::Think(THINK_BREAKER_UI_NOTICE.to_string()));

        let phase2_out = self
            .execute_phase2_after_think_cap(
                &url,
                api_key,
                model,
                messages,
                tools,
                sampling,
                include_stream_options,
                include_repetition_penalty,
                &snapped,
                started,
                &mut on_delta,
            )
            .await?;

        let total_wall_ms = started.elapsed().as_millis() as u64;
        let mut telemetry = phase2_out.telemetry;
        telemetry.wall_ms = total_wall_ms;
        if let Some(ttft) = phase1_ttft_ms {
            telemetry.ttft_ms = ttft;
        }
        telemetry.completion_tokens = telemetry
            .completion_tokens
            .saturating_add(phase1_reasoning_est_tokens);
        telemetry.think_circuit_broken = true;

        let combined_reasoning = format!(
            "{snapped}\n[↯ think circuit-breaker: capped at {} chars]",
            sampling.max_think_chars
        );

        Ok(AssistantTurnOutput {
            content: phase2_out.content,
            reasoning: combined_reasoning,
            tool_calls: phase2_out.tool_calls,
            finish_reason: phase2_out.finish_reason,
            telemetry,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_phase2_after_think_cap<F>(
        &self,
        url: &str,
        api_key: Option<&str>,
        model: &str,
        messages: &[ChatMessage],
        tools: &[ToolSchema],
        sampling: SamplingParams,
        include_stream_options: bool,
        mut include_repetition_penalty: bool,
        snapped_reasoning: &str,
        turn_started: Instant,
        on_delta: &mut F,
    ) -> Result<AssistantTurnOutput>
    where
        F: FnMut(StreamDelta),
    {
        let bridge_line = if messages.last().is_some_and(|m| m.role == "tool") {
            THINK_BREAKER_BRIDGE_AFTER_TOOL
        } else {
            THINK_BREAKER_BRIDGE_INITIAL
        };
        let closed_think = format!("<think>\n{snapped_reasoning}\n{bridge_line}\n</think>\n");
        let mut phase2_messages = messages.to_vec();
        phase2_messages.push(ChatMessage {
            role: "assistant".to_string(),
            content: Some(closed_think),
            reasoning_content: None,
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });

        let mut body = json!({
            "model": model,
            "messages": phase2_messages,
            "continue_final_message": true,
            "temperature": 0.2f32,
            "top_p": 0.95f32,
            "presence_penalty": sampling.presence_penalty,
            "max_tokens": sampling.max_tokens,
            "stream": true,
        });
        if include_repetition_penalty {
            body["repetition_penalty"] = json!(sampling.repetition_penalty);
        }
        if include_stream_options {
            body["stream_options"] = json!({ "include_usage": true });
        }
        if !tools.is_empty() {
            body["tools"] = serde_json::to_value(tools)?;
        }

        let mut req = self.http.post(url).json(&body);
        if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
            req = req.bearer_auth(key);
        }
        let mut resp = req
            .send()
            .await
            .with_context(|| format!("failed to connect to LLM endpoint {url} (phase 2)"))?;

        // Graceful fallback for strict OpenAI-compatible servers that reject `repetition_penalty`
        // or `continue_final_message: true` with HTTP 400 / 422: strip `repetition_penalty` if
        // specifically flagged, or retry with `reasoning_effort = "none"` on original `messages`
        // without duplicating already-emitted Phase-1 `Think` deltas.
        if matches!(
            resp.status(),
            reqwest::StatusCode::BAD_REQUEST | reqwest::StatusCode::UNPROCESSABLE_ENTITY
        ) {
            let p2_err = resp.text().await.unwrap_or_default();
            let mut p2_recovered: Option<reqwest::Response> = None;

            if include_repetition_penalty
                && error_mentions_repetition_penalty_rejection(&p2_err)
                && !p2_err
                    .to_ascii_lowercase()
                    .contains("continue_final_message")
            {
                include_repetition_penalty = false;
                if let Some(obj) = body.as_object_mut() {
                    obj.remove("repetition_penalty");
                }
                let mut rep_retry = self.http.post(url).json(&body);
                if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
                    rep_retry = rep_retry.bearer_auth(key);
                }
                let rep_resp = rep_retry.send().await.with_context(|| {
                    format!("failed to connect to LLM endpoint {url} (phase 2 rep retry)")
                })?;
                if rep_resp.status().is_success() {
                    p2_recovered = Some(rep_resp);
                }
            }

            if let Some(ok_resp) = p2_recovered {
                resp = ok_resp;
            } else {
                let mut fallback_body = json!({
                    "model": model,
                    "messages": messages,
                    "temperature": 0.2f32,
                    "top_p": 0.95f32,
                    "presence_penalty": sampling.presence_penalty,
                    "max_tokens": sampling.max_tokens,
                    "reasoning_effort": "none",
                    "stream": true,
                });
                if include_repetition_penalty {
                    fallback_body["repetition_penalty"] = json!(sampling.repetition_penalty);
                }
                if include_stream_options {
                    fallback_body["stream_options"] = json!({ "include_usage": true });
                }
                if !tools.is_empty() {
                    fallback_body["tools"] = serde_json::to_value(tools)?;
                }
                let mut retry_req = self.http.post(url).json(&fallback_body);
                if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
                    retry_req = retry_req.bearer_auth(key);
                }
                resp = retry_req.send().await.with_context(|| {
                    format!("failed to connect to LLM endpoint {url} (phase 2 fallback)")
                })?;

                if matches!(
                    resp.status(),
                    reqwest::StatusCode::BAD_REQUEST | reqwest::StatusCode::UNPROCESSABLE_ENTITY
                ) && include_repetition_penalty
                {
                    let fb_status = resp.status();
                    let fb_err = resp.text().await.unwrap_or_default();
                    if error_mentions_repetition_penalty_rejection(&fb_err) {
                        if let Some(obj) = fallback_body.as_object_mut() {
                            obj.remove("repetition_penalty");
                        }
                        let mut fb_retry = self.http.post(url).json(&fallback_body);
                        if let Some(key) = api_key.filter(|k| !k.trim().is_empty()) {
                            fb_retry = fb_retry.bearer_auth(key);
                        }
                        resp = fb_retry.send().await.with_context(|| {
                            format!(
                                "failed to connect to LLM endpoint {url} (phase 2 fallback rep retry)"
                            )
                        })?;
                    } else {
                        bail!(
                            "LLM HTTP {fb_status} from {url} (phase 2): {}",
                            truncate_err(&fb_err)
                        );
                    }
                }
            }
        }

        if !resp.status().is_success() {
            let status = resp.status();
            let err_body = resp.text().await.unwrap_or_default();
            bail!(
                "LLM HTTP {status} from {url} (phase 2): {}",
                truncate_err(&err_body)
            );
        }

        // Forward only post-think visible `Text` and `ToolDrafting` deltas during Phase 2 so
        // Phase-1 `Think` deltas are never duplicated even on HTTP 400 `reasoning_effort = "none"` fallback.
        let mut forward_non_think = |delta: StreamDelta| match delta {
            StreamDelta::Think(_) => {}
            other => on_delta(other),
        };

        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();

        if content_type.contains("application/json") && !content_type.contains("event-stream") {
            let raw = resp.text().await?;
            let wall_ms = turn_started.elapsed().as_millis() as u64;
            let out = parse_non_streaming_response(&raw, model, wall_ms)?;
            if !out.content.is_empty() {
                forward_non_think(StreamDelta::Text(out.content.clone()));
            }
            return Ok(out);
        }

        let mut phase2_acc = SseAssembler::new(model.to_string(), Instant::now());
        let mut line_buf = String::new();
        let mut byte_stream = resp.bytes_stream();
        let mut tripped_repetition_cap = false;

        'phase2: while let Some(chunk_res) = byte_stream.next().await {
            let chunk = chunk_res.context("error reading Phase-2 SSE stream chunk")?;
            let text = String::from_utf8_lossy(&chunk);
            line_buf.push_str(&text);
            while let Some(nl) = line_buf.find('\n') {
                let line = line_buf[..nl].trim_end_matches('\r').to_string();
                line_buf.drain(..=nl);
                phase2_acc.feed_line(&line, &mut forward_non_think)?;
                if phase2_acc.should_abort_for_repetition() {
                    tripped_repetition_cap = true;
                    break 'phase2;
                }
            }
        }
        if !tripped_repetition_cap && !line_buf.trim().is_empty() {
            let tail = line_buf.trim_end_matches('\r').to_string();
            phase2_acc.feed_line(&tail, &mut forward_non_think)?;
            if phase2_acc.should_abort_for_repetition() {
                tripped_repetition_cap = true;
            }
        }

        if tripped_repetition_cap {
            drop(byte_stream);
            return Ok(phase2_acc.finish_with_repetition_breaker());
        }

        Ok(phase2_acc.finish())
    }
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

/// Stateful pure-Rust SSE frame assembler supporting both `delta.reasoning_content`
/// and inline `<think>...</think>` tag splitting plus `<tool_call>` fallback extraction.
pub struct SseAssembler {
    model: String,
    started: Instant,
    first_token_at: Option<Instant>,
    reasoning: String,
    raw_content: String,
    emitted_visible_len: usize,
    in_inline_think: bool,
    saw_think_close: bool,
    saw_visible_output: bool,
    saw_tool_calls: bool,
    content_dirty: bool,
    tool_args_dirty: bool,
    inline_scan_buf: String,
    tool_calls: BTreeMap<usize, PartialToolCall>,
    finish_reason: Option<String>,
    usage_json: Option<Value>,
}

impl SseAssembler {
    pub fn new(model: String, started: Instant) -> Self {
        Self {
            model,
            started,
            first_token_at: None,
            reasoning: String::new(),
            raw_content: String::new(),
            emitted_visible_len: 0,
            in_inline_think: false,
            saw_think_close: false,
            saw_visible_output: false,
            saw_tool_calls: false,
            content_dirty: false,
            tool_args_dirty: false,
            inline_scan_buf: String::new(),
            tool_calls: BTreeMap::new(),
            finish_reason: None,
            usage_json: None,
        }
    }

    /// Incrementally check visible post-think content and streamed tool-call arguments
    /// once `>= 300` bytes have accumulated (`MSG-078`).
    #[must_use]
    pub fn should_abort_for_repetition(&mut self) -> bool {
        if self.content_dirty {
            self.content_dirty = false;
            if self.raw_content.len() >= REPETITION_STREAM_CHECK_MIN_BYTES
                && has_degenerate_repetition(&self.raw_content)
            {
                return true;
            }
        }
        if self.tool_args_dirty {
            self.tool_args_dirty = false;
            for tc in self.tool_calls.values() {
                if tc.arguments.len() >= REPETITION_STREAM_CHECK_MIN_BYTES
                    && (has_degenerate_repetition(&tc.arguments)
                        || (tc.arguments.contains("\\n")
                            && has_degenerate_repetition(&unescape_json_newlines_tail(
                                &tc.arguments,
                                1_200,
                            ))))
                {
                    return true;
                }
            }
        }
        false
    }

    /// Active accumulated UTF-8 byte length of `<think>` reasoning.
    #[must_use]
    pub fn reasoning_len(&self) -> usize {
        self.reasoning.len()
    }

    /// Permanently `true` for this turn as soon as `</think>`, post-think visible `content`,
    /// or `delta.tool_calls` begins streaming (`MSG-062` Guard #2).
    #[must_use]
    pub fn think_breaker_disarmed(&self) -> bool {
        self.saw_think_close || self.saw_visible_output || self.saw_tool_calls
    }

    pub fn feed_line<F>(&mut self, line: &str, on_delta: &mut F) -> Result<()>
    where
        F: FnMut(StreamDelta),
    {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(':') {
            return Ok(());
        }
        let Some(data) = trimmed.strip_prefix("data:").map(str::trim) else {
            return Ok(());
        };
        if data == "[DONE]" {
            return Ok(());
        }

        let frame: Value = serde_json::from_str(data)
            .with_context(|| format!("invalid SSE JSON chunk: {}", truncate_err(data)))?;

        if let Some(m) = frame.get("model").and_then(Value::as_str)
            && !m.is_empty()
        {
            self.model = m.to_string();
        }
        if let Some(u) = frame.get("usage")
            && u.is_object()
        {
            self.usage_json = Some(u.clone());
        }

        if let Some(choices) = frame.get("choices").and_then(Value::as_array) {
            for choice in choices {
                if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
                    self.finish_reason = Some(fr.to_string());
                }
                let Some(delta) = choice.get("delta") else {
                    continue;
                };

                // 1. Dedicated `reasoning_content` / `reasoning` / `thinking` delta (`FastFlowLM`, vLLM, DeepSeek/Nemotron).
                if let Some(rc) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .or_else(|| delta.get("thinking"))
                    .and_then(Value::as_str)
                    && !rc.is_empty()
                {
                    self.mark_first_token();
                    self.reasoning.push_str(rc);
                    on_delta(StreamDelta::Think(rc.to_string()));
                }

                // 2. Visible `content` delta (with inline `<think>...</think>` state machine for `llama.cpp`).
                if let Some(c) = delta.get("content").and_then(Value::as_str)
                    && !c.is_empty()
                {
                    self.mark_first_token();
                    self.feed_content_with_inline_think(c, on_delta);
                }

                // 3. Streamed `tool_calls` fragments.
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    if !tcs.is_empty() {
                        self.saw_tool_calls = true;
                    }
                    self.mark_first_token();
                    for (pos, tc) in tcs.iter().enumerate() {
                        let idx = tc
                            .get("index")
                            .and_then(Value::as_u64)
                            .map_or(pos, |i| i as usize);
                        let entry = self.tool_calls.entry(idx).or_default();
                        if let Some(id) = tc.get("id").and_then(Value::as_str)
                            && !id.is_empty()
                        {
                            entry.id = id.to_string();
                        }
                        if let Some(func) = tc.get("function") {
                            let mut announce = false;
                            if let Some(name) = func.get("name").and_then(Value::as_str)
                                && !name.is_empty()
                            {
                                entry.name.push_str(name);
                                announce = true;
                            }
                            if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                let prev_bucket = entry.arguments.len() / 256;
                                entry.arguments.push_str(args);
                                if !args.is_empty() {
                                    self.tool_args_dirty = true;
                                }
                                if entry.arguments.len() / 256 != prev_bucket {
                                    announce = true;
                                }
                            }
                            if announce && !entry.name.is_empty() {
                                on_delta(StreamDelta::ToolDrafting {
                                    name: entry.name.clone(),
                                    bytes: entry.arguments.len(),
                                });
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn mark_first_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    fn feed_content_with_inline_think<F>(&mut self, chunk: &str, on_delta: &mut F)
    where
        F: FnMut(StreamDelta),
    {
        self.inline_scan_buf.push_str(chunk);
        loop {
            if !self.in_inline_think {
                if let Some(pos) = self.inline_scan_buf.find("<think>") {
                    let before = self.inline_scan_buf[..pos].to_string();
                    if !before.is_empty() {
                        if !before.trim().is_empty() {
                            self.saw_visible_output = true;
                        }
                        self.raw_content.push_str(&before);
                        self.content_dirty = true;
                        self.emitted_visible_len += before.len();
                        on_delta(StreamDelta::Text(before));
                    }
                    self.inline_scan_buf.drain(..pos + "<think>".len());
                    self.in_inline_think = true;
                    continue;
                }
                // Hold back potential `<think>` prefix at chunk boundary
                let hold = partial_tag_suffix(&self.inline_scan_buf, "<think>");
                let safe_len = self.inline_scan_buf.len() - hold;
                if safe_len > 0 {
                    let emit = self.inline_scan_buf[..safe_len].to_string();
                    self.inline_scan_buf.drain(..safe_len);
                    if !self.reasoning.is_empty() || !emit.trim().is_empty() {
                        self.saw_visible_output = true;
                    }
                    self.raw_content.push_str(&emit);
                    self.content_dirty = true;
                    self.emitted_visible_len += emit.len();
                    on_delta(StreamDelta::Text(emit));
                }
                break;
            } else {
                if let Some(pos) = self.inline_scan_buf.find("</think>") {
                    let thought = self.inline_scan_buf[..pos].to_string();
                    if !thought.is_empty() {
                        self.reasoning.push_str(&thought);
                        on_delta(StreamDelta::Think(thought));
                    }
                    self.inline_scan_buf.drain(..pos + "</think>".len());
                    self.in_inline_think = false;
                    self.saw_think_close = true;
                    continue;
                }
                let hold = partial_tag_suffix(&self.inline_scan_buf, "</think>");
                let safe_len = self.inline_scan_buf.len() - hold;
                if safe_len > 0 {
                    let thought = self.inline_scan_buf[..safe_len].to_string();
                    self.inline_scan_buf.drain(..safe_len);
                    self.reasoning.push_str(&thought);
                    on_delta(StreamDelta::Think(thought));
                }
                break;
            }
        }
    }

    pub fn finish(self) -> AssistantTurnOutput {
        self.finish_internal(false)
    }

    pub fn finish_with_repetition_breaker(self) -> AssistantTurnOutput {
        self.finish_internal(true)
    }

    fn finish_internal(mut self, repetition_circuit_broken: bool) -> AssistantTurnOutput {
        // Flush any held partial tag bytes
        if !self.inline_scan_buf.is_empty() {
            if self.in_inline_think {
                self.reasoning.push_str(&self.inline_scan_buf);
            } else {
                self.raw_content.push_str(&self.inline_scan_buf);
            }
            self.inline_scan_buf.clear();
        }

        if repetition_circuit_broken && !self.raw_content.is_empty() {
            let trimmed_prefix = trim_degenerate_repetition(&self.raw_content).to_string();
            if !trimmed_prefix.is_empty() {
                self.raw_content = trimmed_prefix;
            }
        }

        let mut assembled_calls: Vec<ToolCallSpec> = self
            .tool_calls
            .into_iter()
            .filter(|(_, tc)| !tc.name.trim().is_empty())
            .map(|(idx, tc)| ToolCallSpec {
                id: if tc.id.is_empty() {
                    format!("call_{idx}")
                } else {
                    tc.id
                },
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: tc.name,
                    arguments: if tc.arguments.trim().is_empty() {
                        "{}".to_string()
                    } else {
                        tc.arguments
                    },
                },
            })
            .collect();

        let mut cleaned_content = self.raw_content.trim().to_string();
        if assembled_calls.is_empty() {
            let (stripped, fallback_calls) = extract_inline_tool_calls(&cleaned_content);
            if !fallback_calls.is_empty() {
                cleaned_content = stripped;
                assembled_calls = fallback_calls;
            }
        }

        let wall_ms = self.started.elapsed().as_millis() as u64;
        let client_ttft_ms = self.first_token_at.map_or(wall_ms, |t| {
            t.duration_since(self.started).as_millis() as u64
        });

        let mut telemetry = build_telemetry(
            &self.model,
            self.usage_json.as_ref(),
            client_ttft_ms,
            wall_ms,
            &cleaned_content,
            &self.reasoning,
        );
        telemetry.repetition_circuit_broken = repetition_circuit_broken;

        let finish_reason = if repetition_circuit_broken {
            Some("repetition_breaker".to_string())
        } else {
            self.finish_reason
        };

        AssistantTurnOutput {
            content: cleaned_content,
            reasoning: self.reasoning.trim().to_string(),
            tool_calls: assembled_calls,
            finish_reason,
            telemetry,
        }
    }
}

fn partial_tag_suffix(buf: &str, tag: &str) -> usize {
    let max_check = (tag.len() - 1).min(buf.len());
    for len in (1..=max_check).rev() {
        let start = buf.len() - len;
        if buf.is_char_boundary(start) && tag.starts_with(&buf[start..]) {
            return len;
        }
    }
    0
}

fn parse_non_streaming_response(
    raw: &str,
    default_model: &str,
    wall_ms: u64,
) -> Result<AssistantTurnOutput> {
    let root: Value = serde_json::from_str(raw).context("invalid JSON response from LLM")?;
    let model = root
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(default_model)
        .to_string();
    let choice = root
        .pointer("/choices/0")
        .context("LLM JSON response missing choices[0]")?;
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(str::to_string);
    let msg = choice
        .get("message")
        .context("LLM JSON response missing choices[0].message")?;

    let mut reasoning = msg
        .get("reasoning_content")
        .or_else(|| msg.get("reasoning"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let mut content = msg
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    if let Some(start) = content.find("<think>")
        && let Some(end) = content.find("</think>")
        && end > start
    {
        let extracted = &content[start + "<think>".len()..end];
        if !reasoning.is_empty() {
            reasoning.push('\n');
        }
        reasoning.push_str(extracted);
        let mut rest = String::new();
        rest.push_str(&content[..start]);
        rest.push_str(&content[end + "</think>".len()..]);
        content = rest;
    }

    let mut tool_calls: Vec<ToolCallSpec> = msg
        .get("tool_calls")
        .and_then(|v| serde_json::from_value(v.clone()).ok())
        .unwrap_or_default();

    let mut cleaned_content = content.trim().to_string();
    if tool_calls.is_empty() {
        let (stripped, fallback) = extract_inline_tool_calls(&cleaned_content);
        if !fallback.is_empty() {
            cleaned_content = stripped;
            tool_calls = fallback;
        }
    }

    let telemetry = build_telemetry(
        &model,
        root.get("usage"),
        wall_ms,
        wall_ms,
        &cleaned_content,
        &reasoning,
    );

    Ok(AssistantTurnOutput {
        content: cleaned_content,
        reasoning: reasoning.trim().to_string(),
        tool_calls,
        finish_reason,
        telemetry,
    })
}

fn build_telemetry(
    model: &str,
    usage: Option<&Value>,
    client_ttft_ms: u64,
    wall_ms: u64,
    content: &str,
    reasoning: &str,
) -> TurnTelemetry {
    let mut t = TurnTelemetry {
        model: model.to_string(),
        ttft_ms: client_ttft_ms,
        wall_ms,
        ..TurnTelemetry::default()
    };

    if let Some(u) = usage {
        t.prompt_tokens = u.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0) as u32;
        t.completion_tokens = u
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        t.cached_tokens = u
            .pointer("/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        t.active_kv_tokens = u
            .get("active_kv_tokens")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        t.max_kv_tokens = u
            .get("max_kv_token_capacity")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        t.kv_occupancy_pct = u
            .get("kv_token_occupancy_rate_percentage")
            .and_then(Value::as_f64);
        t.prefill_tps = u.get("prefill_speed_tps").and_then(Value::as_f64);
        t.decode_tps = u.get("decoding_speed_tps").and_then(Value::as_f64);
        if let Some(ttft_s) = u.get("prefill_duration_ttft").and_then(Value::as_f64) {
            t.ttft_ms = (ttft_s * 1000.0).round() as u64;
        }
        t.prefix_cache_lookup = u
            .pointer("/flm_prefix_cache/lookup")
            .and_then(Value::as_str)
            .map(str::to_string);
    }

    // Estimate completion tokens & client-side tok/s when talking to servers without FLM metrics.
    if t.completion_tokens == 0 {
        let approx_chars = content.len() + reasoning.len();
        t.completion_tokens = ((approx_chars as u32) / 4).max(u32::from(approx_chars > 0));
    }
    if t.decode_tps.is_none() && t.completion_tokens > 0 {
        let decode_ms = wall_ms.saturating_sub(t.ttft_ms).max(1);
        t.decode_tps = Some(f64::from(t.completion_tokens) / (decode_ms as f64 / 1000.0));
    }
    if t.prefill_tps.is_none() && t.prompt_tokens > 0 && t.ttft_ms > 0 {
        t.prefill_tps = Some(f64::from(t.prompt_tokens) / (t.ttft_ms as f64 / 1000.0));
    }

    t
}

/// Fallback parser for inline Qwen/Hermes `<tool_call>{"name":"...","arguments":{...}}</tool_call>` blocks.
pub fn extract_inline_tool_calls(text: &str) -> (String, Vec<ToolCallSpec>) {
    let mut remaining = String::new();
    let mut calls = Vec::new();
    let mut cursor = text;

    while let Some(start) = cursor.find("<tool_call>") {
        remaining.push_str(&cursor[..start]);
        let after_open = &cursor[start + "<tool_call>".len()..];
        let Some(end) = after_open.find("</tool_call>") else {
            remaining.push_str(&cursor[start..]);
            return (remaining.trim().to_string(), calls);
        };
        let inner = after_open[..end].trim();
        if let Ok(val) = serde_json::from_str::<Value>(inner)
            && let Some(name) = val.get("name").and_then(Value::as_str)
        {
            let args_val = val
                .get("arguments")
                .or_else(|| val.get("parameters"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            let args_str = match args_val {
                Value::String(s) => s,
                other => other.to_string(),
            };
            calls.push(ToolCallSpec {
                id: format!("call_xml_{}", calls.len()),
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: name.to_string(),
                    arguments: args_str,
                },
            });
        }
        cursor = &after_open[end + "</tool_call>".len()..];
    }
    remaining.push_str(cursor);
    (remaining.trim().to_string(), calls)
}

fn truncate_err(s: &str) -> String {
    let single = s.trim();
    if single.len() <= 240 {
        single.to_string()
    } else {
        let mut end = 240;
        while end > 0 && !single.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}…", &single[..end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real captured `FastFlowLM` `dory2-loopdraft:4b` SSE frames (`2026-12-27`).
    const CAPTURED_FLM_TOOL_SSE: &str = r#"
data: {"id":"chatcmpl-3d5c3a2f82e4bfc5e89fe33c","object":"chat.completion.chunk","created":1798328372,"model":"dory2-loopdraft:4b","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":"Need to inspect Cargo.toml."},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-3d5c3a2f82e4bfc5e89fe33c","object":"chat.completion.chunk","created":1798328372,"model":"dory2-loopdraft:4b","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_t6AOsEebYsWIjelb0Vc4Q3bY","type":"function","function":{"name":"read_file","arguments":"{"}}]},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-3d5c3a2f82e4bfc5e89fe33c","object":"chat.completion.chunk","created":1798328372,"model":"dory2-loopdraft:4b","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"path\":\"Cargo.toml\"}"}}]},"finish_reason":null}],"usage":null}

data: {"id":"chatcmpl-3d5c3a2f82e4bfc5e89fe33c","object":"chat.completion.chunk","created":1798328372,"model":"dory2-loopdraft:4b","system_fingerprint":"fp_162b1b3dde016685","choices":[{"index":0,"delta":{"content":null},"finish_reason":"tool_calls"}],"usage":null}

data: {"id":"chatcmpl-3d5c3a2f82e4bfc5e89fe33c","object":"chat.completion.chunk","created":1798328372,"model":"dory2-loopdraft:4b","system_fingerprint":"fp_162b1b3dde016685","choices":[],"usage":{"prompt_tokens":267,"prompt_tokens_details":{"cached_tokens":250},"completion_tokens":28,"total_tokens":295,"active_kv_tokens":295,"max_kv_token_capacity":32768,"kv_token_occupancy_rate_percentage":0.9002685546875,"load_duration":8.509e-05,"prefill_duration_ttft":0.021,"decoding_duration":0.54,"prefill_speed_tps":12714.2,"decoding_speed_tps":51.85,"flm_prefix_cache":{"lookup":"hit","prompt_tokens":267}}}

data: [DONE]
"#;

    #[test]
    fn parses_captured_fastflowlm_sse_tool_call_and_npu_telemetry() {
        let mut acc = SseAssembler::new("dory2-loopdraft:4b".to_string(), Instant::now());
        let mut deltas = Vec::new();
        for line in CAPTURED_FLM_TOOL_SSE.lines() {
            acc.feed_line(line, &mut |d| deltas.push(d)).unwrap();
        }
        let out = acc.finish();
        assert_eq!(out.reasoning, "Need to inspect Cargo.toml.");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].id, "call_t6AOsEebYsWIjelb0Vc4Q3bY");
        assert_eq!(out.tool_calls[0].function.name, "read_file");
        assert_eq!(
            out.tool_calls[0].function.arguments,
            r#"{"path":"Cargo.toml"}"#
        );
        assert_eq!(out.telemetry.prompt_tokens, 267);
        assert_eq!(out.telemetry.cached_tokens, 250);
        assert_eq!(out.telemetry.is_cache_hit(), Some(true));
        assert!((out.telemetry.decode_tps.unwrap() - 51.85).abs() < 1e-4);
        assert_eq!(out.telemetry.ttft_ms, 21);
    }

    #[test]
    fn splits_inline_think_and_fallback_xml_tool_call() {
        let mut acc = SseAssembler::new("dory".to_string(), Instant::now());
        let chunks = [
            r#"data: {"choices":[{"delta":{"content":"<thi"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"nk>Check file</th"}}]}"#,
            r#"data: {"choices":[{"delta":{"content":"ink>Let me check.\n<tool_call>{\"name\":\"bash\",\"arguments\":{\"cmd\":\"pwd\"}}</tool_call>"}}]}"#,
            "data: [DONE]",
        ];
        for c in chunks {
            acc.feed_line(c, &mut |_| {}).unwrap();
        }
        let out = acc.finish();
        assert_eq!(out.reasoning, "Check file");
        assert_eq!(out.content, "Let me check.");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].function.name, "bash");
        assert_eq!(out.tool_calls[0].function.arguments, r#"{"cmd":"pwd"}"#);
    }

    #[test]
    fn snap_think_to_clause_boundary_is_utf8_safe_across_all_byte_caps() {
        let sample = "┌── rustc borrow edge ──┐\n│ Step 1 → blåbær &mut slice — check æøå │\n└── Next clause: call cerebro_ask 🦀 now; avoid loop, stay crisp.";
        for cap in 0..=sample.len() + 16 {
            let snapped = snap_think_to_clause_boundary(sample, cap);
            assert!(
                snapped.len() <= cap,
                "snapped len {} exceeded cap {cap}",
                snapped.len()
            );
            if cap >= 8 {
                assert!(!snapped.is_empty(), "unexpected empty snap at cap={cap}");
            }
        }
        // Clause boundary preference: snaps cleanly to newline / punctuation in upper half.
        let at_110 = snap_think_to_clause_boundary(sample, 110);
        assert!(
            at_110.ends_with('│') || at_110.ends_with(';') || at_110.ends_with(','),
            "expected clause/line snap, got: {at_110:?}"
        );
    }

    #[test]
    fn think_breaker_disarms_permanently_on_close_tag_content_or_tool_calls() {
        // 1. Inline `</think>` disarms immediately.
        let mut acc1 = SseAssembler::new("dory".to_string(), Instant::now());
        acc1.feed_line(
            r#"data: {"choices":[{"delta":{"content":"<think>short"}}]}"#,
            &mut |_| {},
        )
        .unwrap();
        assert!(!acc1.think_breaker_disarmed());
        acc1.feed_line(
            r#"data: {"choices":[{"delta":{"content":"</think>"}}]}"#,
            &mut |_| {},
        )
        .unwrap();
        assert!(acc1.think_breaker_disarmed());

        // 2. Dedicated `reasoning_content` followed by post-think `content` disarms immediately.
        let mut acc2 = SseAssembler::new("dory2-loopdraft:4b".to_string(), Instant::now());
        acc2.feed_line(
            r#"data: {"choices":[{"delta":{"reasoning_content":"Inspecting..."}}]}"#,
            &mut |_| {},
        )
        .unwrap();
        assert!(!acc2.think_breaker_disarmed());
        acc2.feed_line(
            r#"data: {"choices":[{"delta":{"content":"\n"}}]}"#,
            &mut |_| {},
        )
        .unwrap();
        assert!(acc2.think_breaker_disarmed());

        // 3. Dedicated `reasoning_content` followed by `tool_calls` disarms immediately.
        let mut acc3 = SseAssembler::new("dory2-loopdraft:4b".to_string(), Instant::now());
        acc3.feed_line(
            r#"data: {"choices":[{"delta":{"reasoning_content":"Calling tool..."}}]}"#,
            &mut |_| {},
        )
        .unwrap();
        assert!(!acc3.think_breaker_disarmed());
        acc3.feed_line(
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read_file","arguments":"{}"}}]}}]}"#,
            &mut |_| {},
        )
        .unwrap();
        assert!(acc3.think_breaker_disarmed());
    }

    async fn read_http_json_body(stream: &mut tokio::net::TcpStream) -> Value {
        use tokio::io::AsyncReadExt;
        let mut buf = Vec::with_capacity(4096);
        let mut tmp = [0u8; 2048];
        let mut header_end = None;
        let mut content_len = 0usize;
        loop {
            let n = stream.read(&mut tmp).await.expect("read mock http req");
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&tmp[..n]);
            if header_end.is_none()
                && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
            {
                let hdr_end = pos + 4;
                header_end = Some(hdr_end);
                let headers = String::from_utf8_lossy(&buf[..pos]);
                for line in headers.lines() {
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("content-length")
                    {
                        content_len = v.trim().parse::<usize>().unwrap_or(0);
                    }
                }
            }
            if let Some(hdr_end) = header_end
                && buf.len() >= hdr_end + content_len
            {
                return serde_json::from_slice(&buf[hdr_end..hdr_end + content_len])
                    .expect("valid request JSON");
            }
        }
        panic!("incomplete HTTP request");
    }

    #[tokio::test]
    async fn think_circuit_breaker_aborts_phase1_and_completes_via_continue_final_message() {
        use tokio::{io::AsyncWriteExt, net::TcpListener};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // Phase 1: stream endless `<think>` chunks past the 120-char test cap.
            let (mut sock1, _) = listener.accept().await.unwrap();
            let req1 = read_http_json_body(&mut sock1).await;
            assert_eq!(req1["reasoning_effort"], "low");
            assert!(req1.get("continue_final_message").is_none());

            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            sock1.write_all(hdr.as_bytes()).await.unwrap();
            let chunk_a = "data: {\"model\":\"dory2-loopdraft:4b\",\"choices\":[{\"delta\":{\"reasoning_content\":\"┌─ Step 1: check Cargo.toml borrow rules — æøå.\\n\"}}]}\n\n";
            let chunk_b = "data: {\"model\":\"dory2-loopdraft:4b\",\"choices\":[{\"delta\":{\"reasoning_content\":\"│ Step 2: verify cerebro_ask recall before answering.\\n\"}}]}\n\n";
            let chunk_c = "data: {\"model\":\"dory2-loopdraft:4b\",\"choices\":[{\"delta\":{\"reasoning_content\":\"└── Step 3: spiral forever without closing think tag...\"}}]}\n\n";
            let _ = sock1.write_all(chunk_a.as_bytes()).await;
            let _ = sock1.write_all(chunk_b.as_bytes()).await;
            let _ = sock1.write_all(chunk_c.as_bytes()).await;
            let _ = sock1.flush().await;

            // Phase 2: verify `continue_final_message: true` + closed `<think>...</think>\n` wrapper.
            let (mut sock2, _) = listener.accept().await.unwrap();
            let req2 = read_http_json_body(&mut sock2).await;
            assert_eq!(req2["continue_final_message"], true);
            assert!((req2["temperature"].as_f64().unwrap() - 0.2).abs() < 1e-5);
            let msgs = req2["messages"].as_array().unwrap();
            let last_msg = msgs.last().unwrap();
            assert_eq!(last_msg["role"], "assistant");
            assert!(last_msg.get("tool_calls").is_none());
            let trailing = last_msg["content"].as_str().unwrap();
            assert!(trailing.starts_with("<think>\n"));
            assert!(trailing.ends_with("</think>\n"));
            assert!(!trailing.contains("spiral forever"));

            let phase2_sse = concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                "data: {\"model\":\"dory2-loopdraft:4b\",\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_p2\",\"type\":\"function\",\"function\":{\"name\":\"cerebro_ask\",\"arguments\":\"{\\\"question\\\":\\\"Dory2 speeds\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                "data: {\"model\":\"dory2-loopdraft:4b\",\"choices\":[],\"usage\":{\"prompt_tokens\":310,\"prompt_tokens_details\":{\"cached_tokens\":265},\"completion_tokens\":19,\"decoding_speed_tps\":52.4,\"flm_prefix_cache\":{\"lookup\":\"hit\"}}}\n\n",
                "data: [DONE]\n\n"
            );
            sock2.write_all(phase2_sse.as_bytes()).await.unwrap();
        });

        let client = LlmClient::new();
        let messages = vec![
            ChatMessage::system("You are Axon."),
            ChatMessage::user("Check Dory2 speeds"),
        ];
        let sampling =
            SamplingParams::for_effort(crate::sampling::ReasoningEffort::Low, None, None, None)
                .with_max_think_chars_override(Some(120));

        let mut deltas = Vec::new();
        let endpoint = format!("http://{addr}/v1");
        let out = client
            .stream_chat(
                ChatRequest {
                    endpoint_url: &endpoint,
                    api_key: None,
                    model: "dory2-loopdraft:4b",
                    messages: &messages,
                    tools: &[],
                    sampling,
                },
                |d| deltas.push(d),
            )
            .await
            .unwrap();

        server.await.unwrap();
        assert!(out.telemetry.think_circuit_broken);
        assert_eq!(out.telemetry.is_cache_hit(), Some(true));
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].function.name, "cerebro_ask");
        assert!(out.reasoning.contains("capped at 120 chars"));
        let notice_count = deltas
            .iter()
            .filter(|d| matches!(d, StreamDelta::Think(t) if t.contains("think circuit-breaker")))
            .count();
        assert_eq!(notice_count, 1);
    }

    #[tokio::test]
    async fn phase2_http_400_falls_back_cleanly_without_duplicating_think_deltas() {
        use tokio::{io::AsyncWriteExt, net::TcpListener};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // 1. Phase 1 trips cap.
            let (mut sock1, _) = listener.accept().await.unwrap();
            let req1 = read_http_json_body(&mut sock1).await;
            assert!((req1["repetition_penalty"].as_f64().unwrap() - 1.04).abs() < 1e-5);
            assert!((req1["presence_penalty"].as_f64().unwrap() - 0.10).abs() < 1e-5);
            let sse1 = concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"<think>First thought line.\\nSecond thought line exceeding eighty byte ceiling easily here...\"}}]}\n\n"
            );
            let _ = sock1.write_all(sse1.as_bytes()).await;

            // 2. Phase 2 rejects `continue_final_message` with HTTP 400.
            let (mut sock2, _) = listener.accept().await.unwrap();
            let req2 = read_http_json_body(&mut sock2).await;
            assert_eq!(req2["continue_final_message"], true);
            assert!((req2["repetition_penalty"].as_f64().unwrap() - 1.04).abs() < 1e-5);
            assert!((req2["presence_penalty"].as_f64().unwrap() - 0.10).abs() < 1e-5);
            let err_resp = "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: 45\r\nConnection: close\r\n\r\n{\"error\":\"continue_final_message unsupported\"}";
            sock2.write_all(err_resp.as_bytes()).await.unwrap();

            // 3. Fallback retries with `reasoning_effort = "none"`; even if server emits `<think>`, no duplicate ThinkDelta reaches UI!
            let (mut sock3, _) = listener.accept().await.unwrap();
            let req3 = read_http_json_body(&mut sock3).await;
            assert_eq!(req3["reasoning_effort"], "none");
            assert!(req3.get("continue_final_message").is_none());
            assert!((req3["repetition_penalty"].as_f64().unwrap() - 1.04).abs() < 1e-5);
            assert!((req3["presence_penalty"].as_f64().unwrap() - 0.10).abs() < 1e-5);
            let sse3 = concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Duplicate fallback thought that must be suppressed\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"Clean fallback answer.\"}},{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n"
            );
            sock3.write_all(sse3.as_bytes()).await.unwrap();
        });

        let client = LlmClient::new();
        let messages = vec![ChatMessage::user("Hello")];
        let sampling =
            SamplingParams::for_effort(crate::sampling::ReasoningEffort::Low, None, None, None)
                .with_max_think_chars_override(Some(60));

        let mut deltas = Vec::new();
        let endpoint = format!("http://{addr}/v1");
        let out = client
            .stream_chat(
                ChatRequest {
                    endpoint_url: &endpoint,
                    api_key: None,
                    model: "strict-openai",
                    messages: &messages,
                    tools: &[],
                    sampling,
                },
                |d| deltas.push(d),
            )
            .await
            .unwrap();

        server.await.unwrap();
        assert!(out.telemetry.think_circuit_broken);
        assert_eq!(out.content, "Clean fallback answer.");
        assert!(
            !deltas.iter().any(|d| matches!(
                d,
                StreamDelta::Think(t) if t.contains("Duplicate fallback thought")
            )),
            "HTTP 400 fallback leaked duplicate Think delta: {deltas:?}"
        );
        let text_deltas: Vec<&str> = deltas
            .iter()
            .filter_map(|d| match d {
                StreamDelta::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text_deltas.concat(), "Clean fallback answer.");
    }

    #[test]
    fn has_degenerate_repetition_detects_line_and_block_loops_and_trims_cleanly() {
        // 1. Line loop: >= 4 consecutive identical non-empty trimmed lines of >= 18 chars each.
        let header = "int main(void) {\n    int acc = init_counter();";
        let line = "    acc += compute_step_delta(acc, 42);";
        assert!(line.trim().chars().count() >= 18);

        let three_lines = format!("{header}\n{line}\n{line}\n{line}\n");
        assert!(
            !has_degenerate_repetition(&three_lines),
            "3 identical lines must not trip >= 4 line threshold"
        );

        let short_line = "    x += 1; // ok"; // 13 trimmed chars (< 18)
        assert!(short_line.trim().chars().count() < 18);
        let four_short_lines =
            format!("{header}\n{short_line}\n{short_line}\n{short_line}\n{short_line}\n");
        assert!(
            !has_degenerate_repetition(&four_short_lines),
            "lines shorter than 18 chars must not trip line threshold"
        );

        let four_lines = format!("{header}\n{line}\n{line}\n{line}\n{line}\n");
        assert!(has_degenerate_repetition(&four_lines));
        assert_eq!(
            trim_degenerate_repetition(&four_lines),
            format!("{header}\n{line}")
        );

        // Mid-5th-line speculative `DFlash-2` chunk prefix also triggers and trims cleanly.
        let mid_fifth = format!("{header}\n{line}\n{line}\n{line}\n{line}\n    acc += comp");
        assert!(has_degenerate_repetition(&mid_fifth));
        assert_eq!(
            trim_degenerate_repetition(&mid_fifth),
            format!("{header}\n{line}")
        );

        // Non-repeating line after 4 copies means tail moved on -> false.
        let moved_on = format!("{header}\n{line}\n{line}\n{line}\n{line}\n    return acc;\n");
        assert!(!has_degenerate_repetition(&moved_on));

        // 2. 80-byte periodic block loop (gated at text.len() >= 600).
        let block_80 =
            "/* stanza-a */ y = step_a(y);\n/* stanza-b */ z = step_b(z);\n/* pad-80-bytes! */\n";
        assert_eq!(block_80.len(), 80);
        let short_prefix = "void run(void) {\n";
        let under_600 = format!("{short_prefix}{}{}{}", block_80, block_80, block_80);
        assert!(under_600.len() < 600);
        assert!(
            !has_degenerate_repetition(&under_600),
            "block detector must stay gated below 600 bytes"
        );

        let long_prefix = format!(
            "// Module preamble explaining non-repeating initialization steps across 400+ bytes:\n\
             // 1. Validate input ring buffer capacity and pointer alignment invariants.\n\
             // 2. Reset local accumulator registers before entering main loop.\n\
             // 3. Emit diagnostic trace frame when debug telemetry is enabled.\n\
             // 4. Commit final checksum word into output descriptor slot.\n\
             // 5. Return zero on clean completion.\n{short_prefix}"
        );
        let over_600_80 = format!("{long_prefix}{block_80}{block_80}{block_80}");
        assert!(over_600_80.len() >= 600);
        assert!(has_degenerate_repetition(&over_600_80));
        assert_eq!(
            trim_degenerate_repetition(&over_600_80),
            format!("{long_prefix}{}", block_80.trim_end())
        );

        // 3. 140-byte periodic block loop (text.len() >= 600).
        let block_140 = "if (state == 1) {\n    alpha = next_alpha(alpha);\n    beta = next_beta(beta);\n    gamma = combine_pair(alpha, beta);\n    state = 2; /*40*/\n}\n";
        assert_eq!(block_140.len(), 140);
        let over_600_140 = format!("{long_prefix}{block_140}{block_140}{block_140}");
        assert!(over_600_140.len() >= 600);
        assert!(has_degenerate_repetition(&over_600_140));
        assert_eq!(
            trim_degenerate_repetition(&over_600_140),
            format!("{long_prefix}{}", block_140.trim_end())
        );
    }

    #[test]
    fn has_degenerate_repetition_is_utf8_safe_across_all_char_boundaries() {
        let prefix = "┌── XDNA 2 NPU rapport (æøå → blåbær) ──┐\n\
                      │ Kontekst: sjekk låne-regler — unngå løkke 🦀 │\n\
                      │ Steg 1: les filen fra arbeidsområdet først. │\n\
                      │ Steg 2: kjør enhetstester uten nettverk.    │\n\
                      │ Steg 3: bekreft sjekksum og minneanker.     │\n\
                      └─────────────────────────────────────────────┘\n";
        let utf8_stanza =
            "┌─ Steg α → beregn æøå_verdi(x) —🦀─┐\n└─ Steg β → oppdater blåbær_teller ─┘\n";
        let sample = format!("{prefix}{utf8_stanza}{utf8_stanza}{utf8_stanza}{utf8_stanza}");
        assert!(sample.len() >= 600);

        let mut saw_trigger = false;
        for (idx, _) in sample.char_indices() {
            let slice = &sample[..idx];
            if has_degenerate_repetition(slice) {
                saw_trigger = true;
                let trimmed = trim_degenerate_repetition(slice);
                assert!(trimmed.starts_with("┌── XDNA 2 NPU rapport"));
                assert!(!trimmed.is_empty());
            }
        }
        assert!(has_degenerate_repetition(&sample));
        assert!(saw_trigger);
        let clean = trim_degenerate_repetition(&sample);
        assert_eq!(clean, format!("{prefix}{}", utf8_stanza.trim_end()));
    }

    #[test]
    fn has_degenerate_repetition_ignores_valid_repetitive_rust_and_html_structs() {
        let valid_rust = r#"
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlphaEndpointConfig {
    pub enabled: bool,
    pub max_retries: u32,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BetaEndpointConfig {
    pub enabled: bool,
    pub max_retries: u32,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GammaEndpointConfig {
    pub enabled: bool,
    pub max_retries: u32,
    pub timeout_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeltaEndpointConfig {
    pub enabled: bool,
    pub max_retries: u32,
    pub timeout_ms: u64,
}
"#;
        assert!(valid_rust.len() >= 600);
        assert!(
            !has_degenerate_repetition(valid_rust),
            "valid repetitive Rust structs falsely tripped breaker"
        );

        let valid_html = r#"
<!DOCTYPE html>
<html lang="en">
<body>
  <section class="grid">
    <div class="card"><h3>Prefill Cache</h3><p>0.02s turn startup on XDNA 2 NPU.</p></div>
    <div class="card"><h3>Memory Graph</h3><p>3-verb CerebroCortex SLM recall.</p></div>
    <div class="card"><h3>Hadron Verify</h3><p>Sandboxed polyglot compile checks.</p></div>
    <div class="card"><h3>Occipital Web</h3><p>Prompt-fenced markdown extraction.</p></div>
    <table>
      <tr><td>---</td><td>---</td><td>---</td></tr>
      <tr><td>---</td><td>---</td><td>---</td></tr>
      <tr><td>---</td><td>---</td><td>---</td></tr>
    </table>
  </section>
</body>
</html>
"#;
        assert!(valid_html.len() >= 600);
        assert!(
            !has_degenerate_repetition(valid_html),
            "valid repetitive HTML cards/table falsely tripped breaker"
        );
    }

    #[tokio::test]
    async fn stream_chat_strips_repetition_penalty_on_http_400_or_422_and_omits_when_one() {
        use tokio::{io::AsyncWriteExt, net::TcpListener};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // 1. Strict OpenAI server rejects `repetition_penalty` with HTTP 400.
            let (mut sock1, _) = listener.accept().await.unwrap();
            let req1 = read_http_json_body(&mut sock1).await;
            assert!((req1["repetition_penalty"].as_f64().unwrap() - 1.04).abs() < 1e-5);
            assert!((req1["presence_penalty"].as_f64().unwrap() - 0.10).abs() < 1e-5);
            let err_body = r#"{"error":{"message":"Unrecognized request argument supplied: repetition_penalty"}}"#;
            let resp1 = format!(
                "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err_body}",
                err_body.len()
            );
            sock1.write_all(resp1.as_bytes()).await.unwrap();
            drop(sock1);

            // 2. Retry must strip `repetition_penalty` cleanly while preserving `presence_penalty` & `stream_options`.
            let (mut sock2, _) = listener.accept().await.unwrap();
            let req2 = read_http_json_body(&mut sock2).await;
            assert!(
                req2.get("repetition_penalty").is_none(),
                "repetition_penalty should be stripped on 400 retry: {req2}"
            );
            assert!((req2["presence_penalty"].as_f64().unwrap() - 0.10).abs() < 1e-5);
            assert_eq!(req2["stream_options"]["include_usage"], true);
            let sse_ok = concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"Strict OpenAI ok.\"}},{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: [DONE]\n\n"
            );
            sock2.write_all(sse_ok.as_bytes()).await.unwrap();
            drop(sock2);

            // 3. HTTP 422 Pydantic `Extra inputs are not permitted` also strips `repetition_penalty` and retries once.
            let (mut sock2b, _) = listener.accept().await.unwrap();
            let req2b = read_http_json_body(&mut sock2b).await;
            assert!((req2b["repetition_penalty"].as_f64().unwrap() - 1.04).abs() < 1e-5);
            let err_422 =
                r#"{"detail":[{"type":"extra_forbidden","msg":"Extra inputs are not permitted"}]}"#;
            let resp422 = format!(
                "HTTP/1.1 422 Unprocessable Entity\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err_422}",
                err_422.len()
            );
            sock2b.write_all(resp422.as_bytes()).await.unwrap();
            drop(sock2b);

            let (mut sock2c, _) = listener.accept().await.unwrap();
            let req2c = read_http_json_body(&mut sock2c).await;
            assert!(req2c.get("repetition_penalty").is_none());
            sock2c.write_all(sse_ok.as_bytes()).await.unwrap();
            drop(sock2c);

            // 4. When `repetition_penalty == 1.0`, it is omitted up-front (zero retries).
            let (mut sock3, _) = listener.accept().await.unwrap();
            let req3 = read_http_json_body(&mut sock3).await;
            assert!(req3.get("repetition_penalty").is_none());
            assert!((req3["presence_penalty"].as_f64().unwrap() - 0.10).abs() < 1e-5);
            sock3.write_all(sse_ok.as_bytes()).await.unwrap();
            drop(sock3);
        });

        let client = LlmClient::new();
        let endpoint = format!("http://{addr}/v1");
        let messages = vec![ChatMessage::user("Ping")];
        let default_sampling =
            SamplingParams::for_effort(crate::sampling::ReasoningEffort::None, None, None, None);

        let out1 = client
            .stream_chat(
                ChatRequest {
                    endpoint_url: &endpoint,
                    api_key: None,
                    model: "strict-openai",
                    messages: &messages,
                    tools: &[],
                    sampling: default_sampling,
                },
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(out1.content, "Strict OpenAI ok.");
        assert!(!out1.telemetry.repetition_circuit_broken);

        let out_422 = client
            .stream_chat(
                ChatRequest {
                    endpoint_url: &endpoint,
                    api_key: None,
                    model: "strict-pydantic",
                    messages: &messages,
                    tools: &[],
                    sampling: default_sampling,
                },
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(out_422.content, "Strict OpenAI ok.");

        let out2 = client
            .stream_chat(
                ChatRequest {
                    endpoint_url: &endpoint,
                    api_key: None,
                    model: "strict-openai",
                    messages: &messages,
                    tools: &[],
                    sampling: default_sampling.with_repetition_penalty_override(Some(1.0)),
                },
                |_| {},
            )
            .await
            .unwrap();
        assert_eq!(out2.content, "Strict OpenAI ok.");

        server.await.unwrap();
    }

    #[tokio::test]
    async fn stream_chat_aborts_sse_early_on_periodic_repetition_and_returns_clean_prefix() {
        use std::{
            sync::{
                Arc,
                atomic::{AtomicUsize, Ordering},
            },
            time::Duration,
        };
        use tokio::{io::AsyncWriteExt, net::TcpListener};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let chunks_sent = Arc::new(AtomicUsize::new(0));
        let chunks_sent_srv = chunks_sent.clone();

        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let req = read_http_json_body(&mut sock).await;
            assert!((req["repetition_penalty"].as_f64().unwrap() - 1.04).abs() < 1e-5);
            assert!((req["presence_penalty"].as_f64().unwrap() - 0.10).abs() < 1e-5);

            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
            sock.write_all(hdr.as_bytes()).await.unwrap();

            let intro = "data: {\"model\":\"dory2-loopdraft:4b\",\"choices\":[{\"delta\":{\"content\":\"int main(void) {\\n    int acc = init_accumulator();\\n\"}}]}\n\n";
            sock.write_all(intro.as_bytes()).await.unwrap();
            sock.flush().await.unwrap();

            let rep_chunk = "data: {\"model\":\"dory2-loopdraft:4b\",\"choices\":[{\"delta\":{\"content\":\"    acc += compute_step_delta(acc, 42); // æøå → ┌─┐\\n\"}}]}\n\n";
            for _ in 0..80 {
                if sock.write_all(rep_chunk.as_bytes()).await.is_err() {
                    break;
                }
                if sock.flush().await.is_err() {
                    break;
                }
                chunks_sent_srv.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(4)).await;
            }
        });

        let client = LlmClient::new();
        let endpoint = format!("http://{addr}/v1");
        let messages = vec![ChatMessage::user("Write main.c")];
        let sampling =
            SamplingParams::for_effort(crate::sampling::ReasoningEffort::None, None, None, None);

        let out = client
            .stream_chat(
                ChatRequest {
                    endpoint_url: &endpoint,
                    api_key: None,
                    model: "dory2-loopdraft:4b",
                    messages: &messages,
                    tools: &[],
                    sampling,
                },
                |_| {},
            )
            .await
            .unwrap();

        server.await.unwrap();
        let sent = chunks_sent.load(Ordering::SeqCst);
        assert!(
            sent < 30,
            "expected early SSE socket abort long before 80 chunks, but server wrote {sent}"
        );
        assert_eq!(out.finish_reason.as_deref(), Some("repetition_breaker"));
        assert!(out.telemetry.repetition_circuit_broken);
        assert_eq!(
            out.content,
            "int main(void) {\n    int acc = init_accumulator();\n    acc += compute_step_delta(acc, 42); // æøå → ┌─┐"
        );
    }

    #[tokio::test]
    async fn phase2_sse_also_aborts_early_on_periodic_repetition() {
        use std::{
            sync::{
                Arc,
                atomic::{AtomicUsize, Ordering},
            },
            time::Duration,
        };
        use tokio::{io::AsyncWriteExt, net::TcpListener};

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let p2_chunks = Arc::new(AtomicUsize::new(0));
        let p2_chunks_srv = p2_chunks.clone();

        let server = tokio::spawn(async move {
            // Phase 1 trips `max_think_chars`.
            let (mut sock1, _) = listener.accept().await.unwrap();
            let _ = read_http_json_body(&mut sock1).await;
            let sse1 = concat!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Step 1: analyze requirements carefully.\\nStep 2: keep spiralling past 60 chars...\"}}]}\n\n"
            );
            let _ = sock1.write_all(sse1.as_bytes()).await;

            // Phase 2 enters a periodic post-think line loop; client must abort Phase 2 early too.
            let (mut sock2, _) = listener.accept().await.unwrap();
            let req2 = read_http_json_body(&mut sock2).await;
            assert_eq!(req2["continue_final_message"], true);
            assert!((req2["repetition_penalty"].as_f64().unwrap() - 1.04).abs() < 1e-5);
            let hdr =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            sock2.write_all(hdr.as_bytes()).await.unwrap();
            let intro = "data: {\"choices\":[{\"delta\":{\"content\":\"Summary:\\n\"}}]}\n\n";
            sock2.write_all(intro.as_bytes()).await.unwrap();
            let rep = "data: {\"choices\":[{\"delta\":{\"content\":\"- Verified XDNA 2 NPU prefix cache hit invariant.\\n\"}}]}\n\n";
            for _ in 0..80 {
                if sock2.write_all(rep.as_bytes()).await.is_err() {
                    break;
                }
                if sock2.flush().await.is_err() {
                    break;
                }
                p2_chunks_srv.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(4)).await;
            }
        });

        let client = LlmClient::new();
        let endpoint = format!("http://{addr}/v1");
        let messages = vec![ChatMessage::user("Summarize")];
        let sampling =
            SamplingParams::for_effort(crate::sampling::ReasoningEffort::Low, None, None, None)
                .with_max_think_chars_override(Some(60));

        let out = client
            .stream_chat(
                ChatRequest {
                    endpoint_url: &endpoint,
                    api_key: None,
                    model: "dory2-loopdraft:4b",
                    messages: &messages,
                    tools: &[],
                    sampling,
                },
                |_| {},
            )
            .await
            .unwrap();

        server.await.unwrap();
        assert!(p2_chunks.load(Ordering::SeqCst) < 30);
        assert!(out.telemetry.think_circuit_broken);
        assert!(out.telemetry.repetition_circuit_broken);
        assert_eq!(out.finish_reason.as_deref(), Some("repetition_breaker"));
        assert_eq!(
            out.content,
            "Summary:\n- Verified XDNA 2 NPU prefix cache hit invariant."
        );
    }
}
