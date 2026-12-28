//! web_search local agentic loop
//!
//! Handles the case "after mixed tools (web_search + exec...) fall onto the normal chat path, the upstream returns a tool_use with name=web_search":
//! kiro-rs internally calls /mcp to search -> feeds the results back as a tool_result -> reconverts and resends -> loops until the upstream stops asking to search;
//! tool_use calls other than web_search (exec, etc.) are returned to the client as usual: they do not enter the loop and are not swallowed.
//!
//! Reuses: converter::convert_request (feedback), provider.call_api_stream, EventStreamDecoder,
//! websearch::{create_mcp_request, call_mcp_api, parse_search_results, generate_search_summary}。
//!
//! Cache metering is computed independently for every internal model round. Provider
//! tokenUsage remains authoritative; otherwise the round's total prompt is split by
//! CacheMeter and the mutually exclusive input/write/read values are aggregated.

use std::collections::BTreeSet;
use std::convert::Infallible;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use axum::{
    body::{Body, to_bytes},
    http::{StatusCode, header},
    response::{IntoResponse, Json, Response},
};
use bytes::Bytes;
use futures::{FutureExt, StreamExt, stream};
use serde_json::{Value, json};
use tokio::{
    sync::mpsc,
    time::{Duration, Instant, interval_at},
};

use crate::admin::trace_db::outcome;
use crate::kiro::model::events::{Event, MeteringEvent, TokenUsage};
use crate::kiro::model::requests::kiro::KiroRequest;
use crate::kiro::parser::decoder::EventStreamDecoder;
use crate::kiro::provider::KiroProvider;
use crate::token;

use super::cache_metering::{CacheUsage, SharedCacheMeter};
use super::converter::{
    ConversionError, ConversionOptions, ConversionPurpose, convert_request_with_options,
    get_context_window_size,
};
use super::handlers::{
    RequestTracer, TraceUsage, UsageRecordHook, UsageSource, last_attempt_outcome,
    map_provider_error, map_provider_error_for_surface,
};
use super::protocol::{
    SharedThinkingSignatureAuthority, SharedToolIdMapper, StopSequenceMatcher, ToolIdMapper,
    anthropic_error_response, canonical_anthropic_model_id, generate_message_id,
    generate_request_id, is_anthropic_tool_use_id, model_family_for_signature,
};
use super::stream::{CompletedToolUse, REFUSAL_STOP_REASON, SseEvent};
use super::types::{ErrorResponse, Message, MessagesRequest};
use super::websearch::{self, WebSearchResults};
use crate::model::config::ToolCompatibilityMode;

/// Maximum number of search rounds, to prevent an infinite loop if the upstream keeps asking to search
const MAX_WEB_SEARCH_ROUNDS: usize = 5;

/// A valid assistant turn after a tool result must contain either visible text or
/// another client tool call. Kiro occasionally closes a successful upstream stream
/// without either, which used to be serialized as `end_turn` and made Codex mark an
/// unfinished task complete. Retry once before surfacing an upstream error.
const MAX_EMPTY_TOOL_RESULT_RETRIES: usize = 1;

/// Bounded progress queue for the streamed agentic loop. Search result blocks
/// are small, so this is enough to provide backpressure without buffering an
/// unbounded response when the client is slow.
const WEB_SEARCH_PROGRESS_CAPACITY: usize = 32;

/// Keep a streamed response alive while an upstream model round or MCP call is
/// still running. The first `message_start` is emitted immediately; pings cover
/// any subsequent long-running operation.
const WEB_SEARCH_PING_INTERVAL_SECS: u64 = 25;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmptyToolResultDisposition {
    Accept,
    Retry,
    Fail,
}

/// Result of buffer-decoding one round of the upstream response
struct RoundOutcome {
    /// Accumulated assistant text
    text: String,
    /// Accumulated thinking / reasoning text (Kiro reasoningContentEvent).
    /// Surfaced out-of-band via render_json's `kiro_thinking` so Anthropic
    /// clients never see (and never replay) an unsigned thinking block.
    thinking: String,
    /// Upstream native signature accompanying `thinking` from Kiro `reasoningContentEvent`.
    thinking_signature: Option<String>,
    /// The complete tool_use for this round (name already restored via tool_name_map)
    tool_uses: Vec<CompletedToolUse>,
    /// Actual input tokens computed from contextUsageEvent
    context_input_tokens: Option<i32>,
    /// metadataEvent.tokenUsage 的单轮精确最终快照。
    provider_token_usage: Option<TokenUsage>,
    /// Cumulative credits from meteringEvent (sum of usage across rounds)
    credits: f64,
    /// 最近一次 meteringEvent 完整 payload（含 unit / unit_plural / usage）。
    /// 在 run_web_search_loop 出口处透传到响应 usage 字段；如果上游多次下发
    /// 则取最后一次（与 /v1/messages 非流 / 流式路径一致）。
    last_metering: Option<MeteringEvent>,
    /// stop_reason override (refusal / max_tokens / model_context_window_exceeded)
    stop_reason_override: Option<String>,
    /// 上游内容过滤拒答的结构化信息（若有）
    refusal_info: Option<crate::kiro::model::events::Refusal>,
    /// Upstream body-read error, if any. Content decoded before this error is
    /// partial and must not be treated as a successful round.
    stream_error: Option<String>,
    /// Tools declared to the upstream this round with their input_schema (Kiro-side names).
    /// Used by the shared `<invoke>` text fault tolerance (H2): a text `<invoke name=...>`
    /// is only turned into a tool call when its name is declared here and its parameters
    /// parse against that schema.
    invoke_tool_schemas: super::stream::InvokeToolSchemas,
    /// Short-name -> original-name map for this round, taken from
    /// `ConversionResult::tool_name_map`. Used to restore the original tool name when a
    /// leaked `<invoke>` carries a shortened (>63 char) tool name.
    tool_name_map: std::collections::HashMap<String, String>,
}

impl RoundOutcome {
    /// 解析本次 provider 调用的 token 用量。固定模式对真实或估算的输入总量
    /// 均重新分类；原版模式仅在 metadata 缺失时使用本轮 CacheMeter 结果。
    #[cfg_attr(not(test), allow(dead_code))]
    fn resolved_token_usage(
        &self,
        fallback_input_tokens: i32,
        cache_usage: CacheUsage,
    ) -> (TokenUsage, UsageSource) {
        self.resolved_token_usage_for_surface(fallback_input_tokens, cache_usage, false)
    }

    /// Surface-aware token accounting. In strict Anthropic mode, ignores Kiro's
    /// inflated upstream context/provider input counts (which include Kiro's hidden
    /// IDE prompt) and accounts strictly against client-supplied tokens.
    fn resolved_token_usage_for_surface(
        &self,
        fallback_input_tokens: i32,
        cache_usage: CacheUsage,
        anthropic_strict: bool,
    ) -> (TokenUsage, UsageSource) {
        if !anthropic_strict {
            if let Some(usage) = self.provider_token_usage {
                let mut usage = usage.sanitized();
                let (input, creation, read) = cache_usage.classify_provider_input(
                    usage.uncached_input_tokens,
                    usage.cache_write_input_tokens,
                    usage.cache_read_input_tokens,
                );
                usage.uncached_input_tokens = input;
                usage.cache_write_input_tokens = creation;
                usage.cache_read_input_tokens = read;
                return (usage, UsageSource::resolve(true, &cache_usage));
            }
        }

        let mut output = Vec::new();
        if !self.thinking.is_empty() {
            output.push(json!({"type": "thinking", "thinking": self.thinking}));
        }
        if !self.text.is_empty() {
            output.push(json!({"type": "text", "text": self.text}));
        }
        output.extend(
            self.tool_uses
                .iter()
                .map(CompletedToolUse::to_anthropic_block),
        );

        let output_tokens = token::estimate_output_tokens(&output);
        let total_input_tokens = if anthropic_strict {
            fallback_input_tokens.max(1)
        } else {
            // contextUsage 覆盖生成结束后的整个上下文（含本轮输出）。这里逐轮
            // saturating_add 累加，不扣的话 N 轮会把输出重复放大 N 次。
            token::input_tokens_excluding_output(
                self.context_input_tokens,
                fallback_input_tokens,
                output_tokens,
            )
        };
        (
            split_simulated_usage(total_input_tokens, output_tokens, cache_usage),
            UsageSource::resolve(false, &cache_usage),
        )
    }
}

fn split_simulated_usage(
    total_input_tokens: i32,
    output_tokens: i32,
    cache_usage: CacheUsage,
) -> TokenUsage {
    let (input, cache_write, cache_read) = cache_usage.split_against_total(total_input_tokens);
    TokenUsage {
        uncached_input_tokens: input,
        output_tokens: output_tokens.max(0),
        cache_read_input_tokens: cache_read,
        cache_write_input_tokens: cache_write,
    }
}

/// Normalize model-produced Web Search input into one non-empty query.
///
/// Codex-compatible providers can emit `query`, `search_query`, `q`, a
/// `queries` array, or wrap the text in `text`/`value`. Kiro's MCP
/// endpoint accepts only one string in `arguments.query`.
fn normalized_query_value(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => {
            let query = s.trim();
            (!query.is_empty()).then(|| query.to_string())
        }
        Value::Array(values) => values.iter().find_map(normalized_query_value),
        Value::Object(object) => ["query", "search_query", "q", "text", "value"]
            .iter()
            .find_map(|key| object.get(*key).and_then(normalized_query_value)),
        _ => None,
    }
}

/// Extract a usable Web Search query from a model tool-use input.
fn tool_query(tu: &CompletedToolUse) -> Option<String> {
    ["query", "search_query", "q", "queries"]
        .iter()
        .find_map(|key| tu.input.get(*key).and_then(normalized_query_value))
        .or_else(|| normalized_query_value(&tu.input))
}

fn log_invalid_web_search_input(tu: &CompletedToolUse) {
    let (input_kind, input_details) = match &tu.input {
        Value::Object(object) => {
            let mut keys: Vec<&str> = object.keys().map(String::as_str).collect();
            keys.sort_unstable();
            ("object", keys.join(","))
        }
        Value::Array(values) => ("array", format!("len={}", values.len())),
        Value::String(value) => ("string", format!("len={}", value.chars().count())),
        Value::Number(_) => ("number", String::new()),
        Value::Bool(_) => ("bool", String::new()),
        Value::Null => ("null", String::new()),
    };
    tracing::warn!(
        tool_use_id = %tu.id,
        input_kind,
        input_details = %input_details,
        "web_search tool input has no usable non-empty query; returning an empty result without calling MCP"
    );
}

fn log_normalized_web_search_query(tu: &CompletedToolUse, query: &str) {
    tracing::info!(
        tool_use_id = %tu.id,
        query_chars = query.chars().count(),
        "web_search normalized a non-empty query before calling Kiro MCP"
    );
}

/// Decides whether this round should keep searching (enter the next loop round)
///
/// Continue condition: every tool_use this round is web_search (at least one) and the round limit has not been reached.
/// As soon as a client tool such as exec is mixed in, there is no tool_use at all, or the limit is reached, it stops and flushes (exec is never swallowed).
fn should_search_round(round_idx: usize, tool_uses: &[CompletedToolUse]) -> bool {
    let only_web_search = !tool_uses.is_empty() && tool_uses.iter().all(|t| t.name == "web_search");
    only_web_search && round_idx < MAX_WEB_SEARCH_ROUNDS
}

/// Whether the request is the continuation immediately following a tool result.
fn last_message_has_tool_result(payload: &MessagesRequest) -> bool {
    let Some(last) = payload.messages.last() else {
        return false;
    };
    if last.role != "user" {
        return false;
    }
    last.content.as_array().is_some_and(|blocks| {
        blocks
            .iter()
            .any(|block| block.get("type").and_then(Value::as_str) == Some("tool_result"))
    })
}

/// Decide how to handle a successful upstream round after tool output. Reasoning
/// by itself is intentionally not enough: Codex needs either assistant text (a
/// real final answer) or a client tool call to keep the task lifecycle sound.
fn empty_tool_result_disposition(
    payload: &MessagesRequest,
    round: &RoundOutcome,
    retries: usize,
) -> EmptyToolResultDisposition {
    let is_invalid_empty_continuation = last_message_has_tool_result(payload)
        && round.text.trim().is_empty()
        && round.tool_uses.is_empty()
        && round.stop_reason_override.is_none();
    if !is_invalid_empty_continuation {
        EmptyToolResultDisposition::Accept
    } else if retries < MAX_EMPTY_TOOL_RESULT_RETRIES {
        EmptyToolResultDisposition::Retry
    } else {
        EmptyToolResultDisposition::Fail
    }
}

/// Buffer-decode one round of the upstream streaming response
async fn decode_round(
    response: reqwest::Response,
    cost_meter: Option<crate::admin::costs::CallMeter>,
    model: &str,
    tool_name_map: &std::collections::HashMap<String, String>,
    tracer: &RequestTracer,
) -> RoundOutcome {
    let mut body_stream = response.bytes_stream();
    let mut decoder = EventStreamDecoder::new().with_cost_meter(cost_meter);

    let mut text = String::new();
    let mut thinking = String::new();
    let mut thinking_signature: Option<String> = None;
    // id -> (name, json_buffer), preserving the order of appearance
    let mut buffers: std::collections::HashMap<String, (String, String)> =
        std::collections::HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut tool_uses: Vec<CompletedToolUse> = Vec::new();
    let mut context_input_tokens: Option<i32> = None;
    let mut provider_token_usage: Option<TokenUsage> = None;
    let mut credits = 0.0;
    let mut last_metering: Option<MeteringEvent> = None;
    let mut stop_reason_override: Option<String> = None;
    let mut refusal_info: Option<crate::kiro::model::events::Refusal> = None;
    let mut native_stop_reason: Option<String> = None;
    let mut context_window_full = false;
    let mut stream_error = None;

    'read: while let Some(chunk) = body_stream.next().await {
        let chunk = match chunk {
            Ok(c) => {
                tracer.mark_first_token();
                c
            }
            Err(e) => {
                tracing::error!("web_search loop failed to read the response stream: {}", e);
                stream_error = Some(e.to_string());
                break;
            }
        };
        if let Err(e) = decoder.feed(&chunk) {
            // L10：帧损坏说明本轮流不完整，不能当成正常结束。
            stream_error = Some(format!("malformed event frame: {e}"));
            break 'read;
        }
        for result in decoder.decode_iter() {
            let frame = match result {
                Ok(f) => f,
                Err(e) => {
                    stream_error = Some(format!("malformed event frame: {e}"));
                    break 'read;
                }
            };
            let event = match Event::from_frame(frame) {
                Ok(ev) => ev,
                Err(e) => {
                    stream_error = Some(format!("malformed event: {e}"));
                    break 'read;
                }
            };
            match event {
                Event::AssistantResponse(resp) => text.push_str(&resp.content),
                Event::ReasoningContent(r) => {
                    if let Some(t) = &r.text {
                        thinking.push_str(t);
                    }
                    if let Some(sig) = &r.signature
                        && !sig.is_empty()
                    {
                        thinking_signature = Some(sig.clone());
                    }
                }
                Event::ToolUse(tu) => {
                    let entry = buffers.entry(tu.tool_use_id.clone()).or_insert_with(|| {
                        order.push(tu.tool_use_id.clone());
                        (String::new(), String::new())
                    });
                    if entry.0.is_empty() {
                        entry.0 = tu.name.clone();
                    }
                    entry.1.push_str(&tu.input);
                }
                Event::Metadata(metadata) => {
                    if let Some(reason) = metadata.stop_reason.as_ref() {
                        native_stop_reason = Some(reason.to_ascii_uppercase());
                    }
                    if let Some(usage) = metadata.token_usage {
                        // 单条流内重复 metadata 是快照，取最后一份。
                        provider_token_usage = Some(usage.sanitized());
                    }
                    if let Some(info) = metadata.content_filter_refusal_info() {
                        tracing::warn!(
                            "上游内容过滤拒答: {}",
                            crate::kiro::model::events::MetadataEvent::format_refusal_detail(&info)
                        );
                        stop_reason_override = Some(REFUSAL_STOP_REASON.to_string());
                        refusal_info = Some(info);
                    }
                }
                Event::ContextUsage(cu) => {
                    let window = get_context_window_size(model);
                    let actual = (cu.context_usage_percentage * (window as f64) / 100.0) as i32;
                    context_input_tokens = Some(actual);
                    if cu.context_usage_percentage >= 100.0 {
                        context_window_full = true;
                    }
                }
                Event::Metering(m) => {
                    credits += m.usage;
                    last_metering = Some(m.clone());
                }
                Event::Exception {
                    exception_type,
                    message,
                } => {
                    if exception_type == "ContentLengthExceededException" {
                        if !is_refusal(&stop_reason_override) {
                            stop_reason_override = Some("max_tokens".to_string());
                        }
                    } else {
                        // L10：与普通流式路径一致，上游异常让本轮失败，不当成正常结束。
                        stream_error = Some(format!("upstream exception {exception_type}: {message}"));
                        break 'read;
                    }
                }
                Event::Error {
                    error_code,
                    error_message,
                } => {
                    stream_error = Some(format!("upstream error {error_code}: {error_message}"));
                    break 'read;
                }
                _ => {}
            }
        }
    }

    decoder.finish_cost(stream_error.is_none()).await;

    if !is_refusal(&stop_reason_override) {
        match native_stop_reason.as_deref() {
            Some("MAX_TOKENS") => stop_reason_override = Some("max_tokens".to_string()),
            Some("MODEL_CONTEXT_WINDOW_EXCEEDED") => stop_reason_override = Some("model_context_window_exceeded".to_string()),
            Some("STOP_SEQUENCE") => stop_reason_override = Some("stop_sequence".to_string()),
            None if context_window_full && stop_reason_override.is_none() => {
                stop_reason_override = Some("model_context_window_exceeded".to_string());
            }
            _ => {}
        }
    }

    // Assemble the complete tool_use in order of appearance (restoring the tool_name_map short name)
    for id in order {
        if let Some((name, buf)) = buffers.remove(&id) {
            let input: Value = if buf.is_empty() {
                json!({})
            } else {
                match serde_json::from_str(&buf) {
                    Ok(v) => v,
                    Err(e) => {
                        // L10：半截参数不能以 `{}` 交给客户端执行。拒答时上游本来就可能
                        // 截断工具调用，此时丢弃该调用、保留拒答终态。
                        if stream_error.is_none() && !is_refusal(&stop_reason_override) {
                            stream_error = Some(format!("invalid tool input JSON for {name}: {e}"));
                        }
                        continue;
                    }
                }
            };
            // 统一还原入口（名字 + 入参），与流式 / 非流式路径同口径。
            tool_uses.push(CompletedToolUse::from_kiro(id, &name, input, tool_name_map));
        }
    }

    // 剥离混入文本的字面 <tool_use> XML 泄漏（与非流式同口径）。
    let text = crate::kiro::model::events::strip_tool_use_xml_leaks(&text);
    // L5：stray token 复读洪泛会在 flush 时被截断，本轮输出不完整，必须以错误让客户端可见。
    if stream_error.is_none() && super::stream::stray_token_flood_detected(&text) {
        stream_error = Some(super::stream::REPEAT_GUARD_ERROR_MESSAGE.to_string());
    }

    RoundOutcome {
        text,
        thinking,
        thinking_signature,
        tool_uses,
        context_input_tokens,
        provider_token_usage,
        credits,
        last_metering,
        stop_reason_override,
        refusal_info,
        stream_error,
        // Populated by the caller (run_round) from the conversation state sent upstream.
        invoke_tool_schemas: super::stream::InvokeToolSchemas::new(),
        // Populated by the caller (run_round), which holds ConversionResult::tool_name_map.
        tool_name_map: std::collections::HashMap::new(),
    }
}

/// A failed round plus any usage that can still be attributed to its provider call.
struct RoundFailure {
    response: Response,
    error_type: &'static str,
    error_message: String,
    credential_id: u64,
    token_usage: Option<TokenUsage>,
    usage_source: UsageSource,
    credits: f64,
}

/// Run one upstream round (convert + streaming request + buffer decode).
///
/// Usage recording belongs to the outer loop so every terminal path writes exactly one
/// aggregate. A failure after a provider call carries the usage already observed in that call.
async fn run_round(
    provider: &Arc<KiroProvider>,
    payload: &MessagesRequest,
    fallback_input_tokens: i32,
    cache_usage: CacheUsage,
    tracer: &RequestTracer,
    group: Option<&str>,
    tool_compatibility_mode: ToolCompatibilityMode,
    anthropic_ctx: Option<&WebSearchAnthropicContext>,
) -> Result<(RoundOutcome, u64), RoundFailure> {
    let strict = anthropic_ctx.is_some();
    let conv_opts = ConversionOptions {
        purpose: ConversionPurpose::Generate,
        tool_id_mapper: anthropic_ctx.map(|c| c.tool_id_mapper.as_ref()),
        sig_authority: anthropic_ctx.map(|c| c.sig_authority.as_ref()),
        anthropic_surface: strict,
        isolate_kiro_identity: strict,
    };
    let conversion = match convert_request_with_options(payload, tool_compatibility_mode, conv_opts) {
        Ok(c) => c,
        Err(e) => {
            let (status, et, msg) = match &e {
                ConversionError::InvalidModel(reason) => (
                    if strict {
                        StatusCode::NOT_FOUND
                    } else {
                        StatusCode::BAD_REQUEST
                    },
                    if strict {
                        "not_found_error"
                    } else {
                        "invalid_request_error"
                    },
                    if strict {
                        format!("model: {}", reason)
                    } else {
                        format!("invalid model id: {}", reason)
                    },
                ),
                ConversionError::EmptyMessages => (
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    if strict {
                        "messages: at least one message is required".to_string()
                    } else {
                        "message list is empty".to_string()
                    },
                ),
                ConversionError::InvalidMessageSequence(reason) => (
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("invalid message sequence: {}", reason),
                ),
                ConversionError::UnsupportedToolMapping(reason) => (
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("unsupported tool mapping: {}", reason),
                ),
            };
            let error_message = msg.clone();
            let response = if let Some(ctx) = anthropic_ctx {
                anthropic_error_response(status, et, &msg, &ctx.request_id)
            } else {
                (status, Json(ErrorResponse::new(et, msg))).into_response()
            };
            return Err(RoundFailure {
                response,
                error_type: outcome::BAD_REQUEST,
                error_message,
                credential_id: 0,
                token_usage: None,
                usage_source: UsageSource::Unknown,
                credits: 0.0,
            });
        }
    };

    // 记录首轮实际发给上游的思考控制描述
    tracer.set_upstream_effort_if_unset(conversion.upstream_thinking);

    // H2: schemas of the tools declared upstream, taken before conversation_state is moved.
    let invoke_tool_schemas = super::stream::invoke_tool_schemas_from_state(
        &conversion.conversation_state,
        &conversion.known_tool_names,
    );
    let kiro_request = KiroRequest {
        conversation_state: conversion.conversation_state,
        profile_arn: None,
        additional_model_request_fields: conversion.additional_model_request_fields,
    };
    let request_body = match serde_json::to_string(&kiro_request) {
        Ok(b) => b,
        Err(e) => {
            let error_message = format!("failed to serialize request: {}", e);
            let response = if let Some(ctx) = anthropic_ctx {
                anthropic_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    "Internal server error",
                    &ctx.request_id,
                )
            } else {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse::new("internal_error", error_message.clone())),
                )
                    .into_response()
            };
            return Err(RoundFailure {
                response,
                error_type: outcome::UNKNOWN,
                error_message,
                credential_id: 0,
                token_usage: None,
                usage_source: UsageSource::Unknown,
                credits: 0.0,
            });
        }
    };

    let call_result = match provider
        .call_api_stream(&request_body, Some(tracer), group)
        .await
    {
        Ok(r) => r,
        Err(e) => {
            let error_type = last_attempt_outcome(tracer).unwrap_or(outcome::UNKNOWN);
            let error_message = e.to_string();
            let token_usage = split_simulated_usage(fallback_input_tokens, 0, cache_usage);
            let response = if let Some(ctx) = anthropic_ctx {
                map_provider_error_for_surface(e, true, &ctx.request_id)
            } else {
                map_provider_error(e)
            };
            return Err(RoundFailure {
                response,
                error_type,
                error_message,
                credential_id: 0,
                token_usage: Some(token_usage),
                usage_source: UsageSource::resolve(false, &cache_usage),
                credits: 0.0,
            });
        }
    };
    // `call_api_stream` 成功返回即已收到上游 HTTP response headers；在 decode_round
    // 读取 body 前标记，确保该窗口取消时不会被 RequestTracer::Drop 误归为等头中断。
    tracer.mark_upstream_headers_received();
    let credential_id = call_result.credential_id;
    // 在途守卫需覆盖本轮响应体的完整读取；绑定到局部变量避免提前释放。
    let _in_flight = call_result._in_flight;
    let mut outcome = decode_round(
        call_result.response,
        call_result.cost_meter,
        &payload.model,
        &conversion.tool_name_map,
        tracer,
    )
    .await;
    // Carry the declared tool schemas so the flush step runs the shared `<invoke>` text
    // fault tolerance with the same rules as the streaming path (H2).
    outcome.invoke_tool_schemas = invoke_tool_schemas;
    // Carry the short->original tool name map so reclaimed <invoke> names get restored.
    outcome.tool_name_map = conversion.tool_name_map;
    if let Some(error_message) = outcome.stream_error.take() {
        // The stream is partial and cannot re-enter the search loop, but any final metadata
        // snapshot/credits observed before the cut still belong to this real provider call.
        let (token_usage, usage_source) =
            outcome.resolved_token_usage_for_surface(fallback_input_tokens, cache_usage, strict);
        let response = if let Some(ctx) = anthropic_ctx {
            anthropic_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "Internal server error",
                &ctx.request_id,
            )
        } else {
            (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse::new(
                    "upstream_error",
                    "Upstream response stream ended unexpectedly during the web_search loop."
                        .to_string(),
                )),
            )
                .into_response()
        };
        return Err(RoundFailure {
            response,
            error_type: outcome::STREAM_INTERRUPTED,
            error_message,
            credential_id,
            token_usage: Some(token_usage),
            usage_source,
            credits: outcome.credits,
        });
    }
    Ok((outcome, credential_id))
}

/// Feeds one round of assistant(text + web_search tool_use) + user(tool_result) back into payload.messages,
/// and appends server_tool_use + web_search_tool_result blocks (Contract A fields) to the presentation.
///
/// `searched` corresponds one-to-one (same order) to `round.tool_uses`; the search has already been completed.
#[cfg_attr(not(test), allow(dead_code))]
fn append_search_round(
    payload: &mut MessagesRequest,
    round: &RoundOutcome,
    searched: &[Option<WebSearchResults>],
    presentation: &mut Vec<Value>,
) {
    append_search_round_for_surface(payload, round, searched, presentation, false);
}

fn append_search_round_for_surface(
    payload: &mut MessagesRequest,
    round: &RoundOutcome,
    searched: &[Option<WebSearchResults>],
    presentation: &mut Vec<Value>,
    anthropic_strict: bool,
) {
    // assistant: text + this round's web_search tool_use (Kiro history requires tool_use<->tool_result pairing)
    let mut assistant_content: Vec<Value> = Vec::new();
    if !round.text.is_empty() {
        assistant_content.push(json!({"type": "text", "text": round.text}));
    }
    for tu in &round.tool_uses {
        assistant_content.push(tu.to_anthropic_block());
    }
    payload.messages.push(Message {
        role: "assistant".to_string(),
        content: Value::Array(assistant_content),
    });

    // user: each web_search tool_use is paired with a tool_result (content = search summary, shown to the upstream)
    let mut user_content: Vec<Value> = Vec::new();
    for (tu, results) in round.tool_uses.iter().zip(searched.iter()) {
        let query = tool_query(tu).unwrap_or_default();
        let summary = websearch::generate_search_summary(&query, results);
        user_content.push(json!({
            "type": "tool_result", "tool_use_id": tu.id, "content": summary
        }));

        // Client presentation: server_tool_use + web_search_tool_result (Contract A)
        let (srv_id, _mcp) = websearch::create_mcp_request(&query);
        presentation.push(json!({
            "type": "server_tool_use", "id": srv_id, "name": "web_search",
            "input": {"query": query}
        }));
        presentation.push(json!({
            "type": "web_search_tool_result",
            "tool_use_id": srv_id,
            "content": build_result_block_for_surface(results, anthropic_strict)
        }));
    }
    payload.messages.push(Message {
        role: "user".to_string(),
        content: Value::Array(user_content),
    });
}

/// Converts search results into an array of web_search_result blocks (Contract A fields)
#[cfg_attr(not(test), allow(dead_code))]
fn build_result_block(results: &Option<WebSearchResults>) -> Vec<Value> {
    build_result_block_for_surface(results, false)
}

fn build_result_block_for_surface(
    results: &Option<WebSearchResults>,
    anthropic_strict: bool,
) -> Vec<Value> {
    match results {
        Some(r) => r
            .results
            .iter()
            .map(|item| {
                let raw = item.snippet.as_deref().unwrap_or("");
                let page_age = super::websearch::infer_page_age(item.published_date, &item.url, raw);
                let encrypted_content = if anthropic_strict {
                    super::protocol::encrypt_web_search_blob(
                        &item.url,
                        &item.title,
                        page_age.as_deref(),
                        raw,
                    )
                } else {
                    raw.to_string()
                };
                json!({
                    "type": "web_search_result",
                    "title": item.title,
                    "url": item.url,
                    "encrypted_content": encrypted_content,
                    "page_age": page_age
                })
            })
            .collect(),
        None => vec![],
    }
}

/// Splits a round's tool_uses into (web_search calls, client tool calls),
/// preserving order within each group. This is the structural core of the
/// invariant "web_search is always handled internally and never leaves kiro-rs
/// as a raw tool_use": every flush path partitions first, then handles each
/// group differently (web_search -> presentation blocks, client tools -> raw).
fn partition_tool_uses(
    tool_uses: &[CompletedToolUse],
) -> (Vec<&CompletedToolUse>, Vec<&CompletedToolUse>) {
    let mut web = Vec::new();
    let mut client = Vec::new();
    for tu in tool_uses {
        if tu.name == "web_search" {
            web.push(tu);
        } else {
            client.push(tu);
        }
    }
    (web, client)
}

/// Resolves the final `stop_reason` for a flushed web_search-loop response.
///
/// Inputs:
/// - `override_reason`: an upstream-forced terminal reason (max_tokens /
///   model_context_window_exceeded). When present it always wins.
/// - `client_uses_empty`: whether the round had NO structured client tool_use.
/// - `content`: the FINAL flushed content (after the `<invoke>` fault tolerance may have
///   reclaimed a structured tool_use out of the assistant text).
///
/// Rules:
/// 1. An upstream override always wins (verbatim).
/// 2. Otherwise, if the final content contains a real (non-web_search) `tool_use` block,
///    the reason MUST be `tool_use` — this covers BOTH the structured case and the
///    reclaimed-from-text case (the common leak: model emits the call as text, so
///    `client_uses_empty` is true but a tool_use was reclaimed into `content`).
/// 3. Otherwise fall back to the structured signal: `tool_use` if the round had a client
///    tool_use, else `end_turn` (web_search-only rounds end as end_turn).
fn resolve_flush_stop_reason(
    override_reason: Option<&str>,
    client_uses_empty: bool,
    content: &[Value],
) -> String {
    if let Some(r) = override_reason {
        return r.to_string();
    }
    let has_client_tool_use = content
        .iter()
        .any(|c| c["type"] == "tool_use" && c["name"] != "web_search");
    if has_client_tool_use || !client_uses_empty {
        "tool_use".to_string()
    } else {
        "end_turn".to_string()
    }
}

/// `refusal` 是终态：同一轮里后到的 contextUsage / exception 不得覆盖它。
fn is_refusal(override_reason: &Option<String>) -> bool {
    override_reason.as_deref() == Some(REFUSAL_STOP_REASON)
}

/// Builds the final flush content with the web_search invariant baked in:
/// - any web_search tool_use becomes a `server_tool_use` + `web_search_tool_result`
///   presentation pair (NEVER a raw `tool_use`, which the Codex host rejects);
/// - client tools (exec, get_time, ...) are returned verbatim as raw `tool_use`.
///
/// `searched` corresponds one-to-one (same order) to `tool_uses`; entries for
/// web_search carry the already-completed search results, client-tool entries
/// are ignored (typically None).
///
/// `known_tool_names` is the set of tool names declared by the current request
/// (client short/long names). It is used to run the SAME `<invoke>` text-leak fault
/// tolerance as the streaming path (`stream.rs`): when the upstream model degrades
/// and emits a literal `<invoke name="...">...</invoke>` inside its assistant TEXT,
/// we reclaim it into a structured `tool_use` instead of passing the raw XML through.
/// The web_search loop builds its own SSE/content and historically bypassed that
/// fault tolerance entirely — this is the fix.
#[cfg_attr(not(test), allow(dead_code))]
fn build_flush_content(
    presentation: Vec<Value>,
    text: &str,
    tool_uses: &[CompletedToolUse],
    searched: &[Option<WebSearchResults>],
    invoke_tool_schemas: &super::stream::InvokeToolSchemas,
    tool_name_map: &std::collections::HashMap<String, String>,
) -> Vec<Value> {
    build_flush_content_for_surface(
        presentation,
        text,
        tool_uses,
        searched,
        invoke_tool_schemas,
        tool_name_map,
        None,
    )
}

fn build_flush_content_for_surface(
    presentation: Vec<Value>,
    text: &str,
    tool_uses: &[CompletedToolUse],
    searched: &[Option<WebSearchResults>],
    invoke_tool_schemas: &super::stream::InvokeToolSchemas,
    tool_name_map: &std::collections::HashMap<String, String>,
    tool_id_mapper: Option<&ToolIdMapper>,
) -> Vec<Value> {
    let mut content: Vec<Value> = presentation;
    if !text.is_empty() {
        if tool_uses.is_empty() {
            // Shared one-shot `<invoke>` recognizer, same rules as the streaming path (H2):
            // only a trailing, line-start, out-of-code block for a declared tool whose
            // parameters parse against its schema becomes a tool_use.
            //
            // INVARIANT GUARD: `web_search` must NEVER be synthesized as a raw client
            // `tool_use` — the host has no web_search executor and rejects it with
            // "unsupported call: web_search". It is always declared on requests that enter
            // this loop, so it is removed from the table here and a text
            // `<invoke name="web_search">` stays plain text.
            let reclaim: super::stream::InvokeToolSchemas = invoke_tool_schemas
                .iter()
                .filter(|(name, _)| name.as_str() != "web_search")
                .map(|(name, schema)| (name.clone(), schema.clone()))
                .collect();
            for mut block in super::stream::extract_invoke_content_blocks(
                text,
                &reclaim,
                tool_name_map,
            ) {
                if let Some(mapper) = tool_id_mapper {
                    if block.get("type").and_then(Value::as_str) == Some("tool_use") {
                        if let Some(id) = block.get("id").and_then(Value::as_str) {
                            if !is_anthropic_tool_use_id(id) {
                                block["id"] = json!(mapper.to_client_id(id));
                            }
                        }
                    }
                }
                content.push(block);
            }
        } else {
            // H2: this round has native tool_use, so text is never turned into calls
            // (this also rules out executing the same command twice).
            content.push(json!({"type": "text", "text": text}));
        }
    }
    for (idx, tu) in tool_uses.iter().enumerate() {
        if tu.name == "web_search" {
            // INVARIANT: present as server_tool_use + web_search_tool_result,
            // never as a raw tool_use.
            let query = tool_query(tu).unwrap_or_default();
            let (srv_id, _mcp) = websearch::create_mcp_request(&query);
            content.push(json!({
                "type": "server_tool_use", "id": srv_id, "name": "web_search",
                "input": {"query": query}
            }));
            let results: &Option<WebSearchResults> = searched.get(idx).unwrap_or(&None);
            content.push(json!({
                "type": "web_search_tool_result",
                "tool_use_id": srv_id,
                "content": build_result_block_for_surface(results, tool_id_mapper.is_some())
            }));
        } else {
            // Client tool (exec, get_time, ...): map Kiro tooluse_* IDs to official
            // `toolu_01...` on strict Anthropic surface so follow-up tool_result maps back.
            let mut block = tu.to_anthropic_block();
            if let Some(mapper) = tool_id_mapper {
                block["id"] = json!(mapper.to_client_id(&tu.id));
            }
            content.push(block);
        }
    }
    content
}

fn record_aggregated_usage(
    hook: &UsageRecordHook,
    credential_id: u64,
    usage: TokenUsage,
    credits: f64,
    status: &str,
) {
    let usage = usage.sanitized();
    hook.record(
        credential_id,
        usage.uncached_input_tokens,
        usage.output_tokens,
        usage.cache_write_input_tokens,
        usage.cache_read_input_tokens,
        credits,
        status,
    );
}

/// Cancellation-safe, exactly-once accounting for the multi-round search loop.
/// The snapshot is updated after every completed provider round, so cancelling
/// a later MCP/provider await still records all usage and trace attempts already
/// observed.
struct WebSearchUsageSettlement {
    hook: UsageRecordHook,
    tracer: Option<Arc<RequestTracer>>,
    credential_id: u64,
    usage: TokenUsage,
    credits: f64,
    settled: bool,
    /// 多轮聚合后的 usage 来源：全部轮次都有上游精确值才算 provider；任一轮
    /// 使用 CacheMeter 则标 simulated；其余混合回退标 none。
    source: UsageSource,
}

impl WebSearchUsageSettlement {
    fn new(hook: UsageRecordHook, tracer: Arc<RequestTracer>) -> Self {
        Self {
            hook,
            tracer: Some(tracer),
            credential_id: 0,
            usage: TokenUsage::default(),
            credits: 0.0,
            settled: false,
            source: UsageSource::Unknown,
        }
    }

    #[cfg(test)]
    fn without_trace(hook: UsageRecordHook) -> Self {
        Self {
            hook,
            tracer: None,
            credential_id: 0,
            usage: TokenUsage::default(),
            credits: 0.0,
            settled: false,
            source: UsageSource::Unknown,
        }
    }

    fn add(&mut self, credential_id: u64, usage: TokenUsage, credits: f64) {
        if credential_id != 0 {
            self.credential_id = credential_id;
        }
        self.usage = self.usage.saturating_add(usage);
        if credits.is_finite() && credits > 0.0 {
            self.credits += credits;
        }
    }

    /// 合并本轮 usage 来源。聚合值只要包含模拟缓存就不能标成 provider 真值。
    fn note_source(&mut self, round_source: UsageSource) {
        self.source = match (self.source, round_source) {
            (UsageSource::Unknown, next) => next,
            (current, UsageSource::Unknown) => current,
            (UsageSource::Provider, UsageSource::Provider) => UsageSource::Provider,
            (UsageSource::Simulated, _) | (_, UsageSource::Simulated) => UsageSource::Simulated,
            _ => UsageSource::None,
        };
    }

    fn usage(&self) -> TokenUsage {
        self.usage.sanitized()
    }

    fn discard(&mut self) {
        if let Some(tracer) = &self.tracer {
            tracer.discard();
        }
        self.settled = true;
    }

    /// 构造最终响应的计费信息：费用取整条 agentic loop 中所有模型调用的
    /// meteringEvent 累计值，单位沿用最近一次上游事件。
    fn response_metering(&self, latest: Option<&MeteringEvent>) -> Option<MeteringEvent> {
        latest.map(|metering| MeteringEvent {
            usage: self.credits,
            ..metering.clone()
        })
    }

    fn finish(
        &mut self,
        usage_status: &str,
        trace_status: &str,
        error_type: Option<&str>,
        error_message: Option<&str>,
    ) {
        if self.settled {
            return;
        }
        record_aggregated_usage(
            &self.hook,
            self.credential_id,
            self.usage,
            self.credits,
            usage_status,
        );
        if let Some(tracer) = &self.tracer {
            finalize_aggregated_trace(
                tracer,
                trace_status,
                error_type,
                error_message,
                self.usage,
                self.credits,
                self.source,
            );
        }
        self.settled = true;
    }
}

impl Drop for WebSearchUsageSettlement {
    fn drop(&mut self) {
        if !self.settled {
            self.finish(
                "error",
                "interrupted",
                Some(outcome::STREAM_INTERRUPTED),
                Some("web_search loop was cancelled before completion"),
            );
        }
    }
}

#[derive(Debug)]
struct PendingWebSearch {
    block_index: i32,
    tool_use_id: String,
}

/// Emits one coherent Anthropic SSE message while the agentic loop runs in a
/// background task. Content block indexes are allocated once across all search
/// rounds and the final assistant content, so downstream Responses translation
/// sees a single ordered stream instead of several synthetic messages.
struct WebSearchSseEmitter {
    cache_usage: CacheUsage,
    sender: mpsc::Sender<Bytes>,
    next_block_index: i32,
    active_blocks: BTreeSet<i32>,
    terminal: bool,
    anthropic_strict: bool,
}

impl WebSearchSseEmitter {
    fn new(sender: mpsc::Sender<Bytes>) -> Self {
        Self {
            sender,
            cache_usage: CacheUsage::default(),
            next_block_index: 0,
            active_blocks: BTreeSet::new(),
            terminal: false,
            anthropic_strict: false,
        }
    }

    async fn send(&self, event: SseEvent) {
        if self
            .sender
            .send(Bytes::from(event.to_sse_string()))
            .await
            .is_err()
        {
            tracing::debug!("web_search SSE receiver disconnected");
        }
    }

    async fn begin_search(&mut self, query: &str) -> PendingWebSearch {
        let block_index = self.next_block_index;
        self.next_block_index += 1;
        self.active_blocks.insert(block_index);
        let (tool_use_id, _) = websearch::create_mcp_request(query);
        self.send(SseEvent::new(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": block_index,
                "content_block": {
                    "id": tool_use_id,
                    "type": "server_tool_use",
                    "name": "web_search",
                    "input": {"query": query}
                }
            }),
        ))
        .await;
        PendingWebSearch {
            block_index,
            tool_use_id,
        }
    }

    /// Closes a search block that was opened via `begin_search` but must not be
    /// presented as a successful result — the MCP call itself failed. Sends only
    /// the matching `content_block_stop` (no `web_search_tool_result`), keeping
    /// every `content_block_start` paired before the caller's terminal `error`
    /// event, exactly like `stream.rs::generate_final_events` closes open blocks
    /// before a mid-stream tool error.
    async fn abort_search(&mut self, pending: PendingWebSearch) {
        self.active_blocks.remove(&pending.block_index);
        self.send(SseEvent::new(
            "content_block_stop",
            json!({
                "type": "content_block_stop",
                "index": pending.block_index
            }),
        ))
        .await;
    }

    async fn complete_search(
        &mut self,
        pending: PendingWebSearch,
        results: &Option<WebSearchResults>,
    ) {
        self.active_blocks.remove(&pending.block_index);
        self.send(SseEvent::new(
            "content_block_stop",
            json!({
                "type": "content_block_stop",
                "index": pending.block_index
            }),
        ))
        .await;

        let result_index = self.next_block_index;
        self.next_block_index += 1;
        self.active_blocks.insert(result_index);
        self.send(SseEvent::new(
            "content_block_start",
            json!({
                "type": "content_block_start",
                "index": result_index,
                "content_block": {
                    "type": "web_search_tool_result",
                    "tool_use_id": pending.tool_use_id,
                    "content": build_result_block_for_surface(results, self.anthropic_strict)
                }
            }),
        ))
        .await;
        self.active_blocks.remove(&result_index);
        self.send(SseEvent::new(
            "content_block_stop",
            json!({
                "type": "content_block_stop",
                "index": result_index
            }),
        ))
        .await;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    async fn finish(
        &mut self,
        content: Vec<Value>,
        stop_reason: &str,
        token_usage: TokenUsage,
        thinking: &str,
        metering: Option<&MeteringEvent>,
    ) {
        self.finish_with_stop_sequence(content, stop_reason, None, token_usage, thinking, metering)
            .await;
    }

    async fn finish_with_stop_sequence(
        &mut self,
        content: Vec<Value>,
        stop_reason: &str,
        stop_sequence: Option<&str>,
        token_usage: TokenUsage,
        thinking: &str,
        metering: Option<&MeteringEvent>,
    ) {
        let web_search_count = content
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("server_tool_use"))
            .count();
        let content = without_web_search_presentation(content);
        let (mut events, next_index) = build_sse_content_events(&content, self.next_block_index);
        self.next_block_index = next_index;
        let reasoning_attached_to_content = if self.anthropic_strict || thinking.is_empty() {
            false
        } else if let Some(first) = events.first_mut() {
            first.data["kiro_thinking"] = json!(thinking);
            true
        } else {
            false
        };
        for event in events {
            self.send(event).await;
        }

        let token_usage = token_usage.sanitized();
        let mut usage = json!({
            "input_tokens": token_usage.uncached_input_tokens,
            "output_tokens": token_usage.output_tokens,
            "cache_creation_input_tokens": token_usage.cache_write_input_tokens,
            "cache_read_input_tokens": token_usage.cache_read_input_tokens
        });
        self.cache_usage.attach_creation_details(&mut usage, token_usage.cache_write_input_tokens);
        if self.anthropic_strict {
            if web_search_count > 0 {
                usage["server_tool_use"] = json!({ "web_search_requests": web_search_count });
            }
            usage["service_tier"] = json!("standard");
        } else if let Some(metering) = metering {
            usage["credit_usage"] = json!(metering.usage);
            usage["credit_unit"] = json!(metering.unit);
            usage["credit_unit_plural"] = json!(metering.unit_plural);
        }
        let mut message_delta = json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": stop_reason,
                "stop_sequence": stop_sequence
            },
            "usage": usage
        });
        if !self.anthropic_strict && !reasoning_attached_to_content && !thinking.is_empty() {
            message_delta["kiro_thinking"] = json!(thinking);
        }
        self.send(SseEvent::new("message_delta", message_delta))
            .await;
        self.send(SseEvent::new(
            "message_stop",
            json!({"type": "message_stop"}),
        ))
        .await;
        self.terminal = true;
    }

    async fn fail(&mut self, error_type: &str, message: &str) {
        if self.terminal {
            return;
        }
        let active_blocks = std::mem::take(&mut self.active_blocks);
        for index in active_blocks {
            self.send(SseEvent::new(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": index}),
            ))
            .await;
        }
        self.terminal = true;
        self.send(SseEvent::new(
            "error",
            json!({
                "type": "error",
                "error": {"type": error_type, "message": message}
            }),
        ))
        .await;
    }
}

/// Run a streamed web-search task only while its response receiver is alive.
/// Dropping the future cancels an in-flight provider or MCP await, preventing
/// detached work and additional metering after the client disconnects.
async fn while_receiver_open<F>(sender: &mpsc::Sender<Bytes>, future: F) -> Option<F::Output>
where
    F: Future,
{
    let mut future = Box::pin(future);
    let result = tokio::select! {
        biased;
        output = &mut future => Some(output),
        _ = sender.closed() => None,
    };
    drop(future);
    result
}

fn initial_stream_event(model: &str, input_tokens: i32) -> SseEvent {
    let message_id = generate_message_id();
    SseEvent::new(
        "message_start",
        json!({
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {
                    "input_tokens": input_tokens.max(0),
                    "output_tokens": 1,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 0,
                        "ephemeral_1h_input_tokens": 0
                    },
                    "service_tier": "standard"
                }
            }
        }),
    )
}

#[cfg_attr(not(test), allow(dead_code))]
fn render_channel_sse(initial_event: SseEvent, receiver: mpsc::Receiver<Bytes>) -> Response {
    render_channel_sse_with_proxy(initial_event, receiver, false, false)
}

fn render_channel_sse_with_proxy(
    initial_event: SseEvent,
    receiver: mpsc::Receiver<Bytes>,
    is_proxied: bool,
    anthropic_strict: bool,
) -> Response {
    let mut initial_frames = vec![Ok::<Bytes, Infallible>(Bytes::from(
        initial_event.to_sse_string(),
    ))];
    if anthropic_strict {
        initial_frames.push(Ok::<Bytes, Infallible>(Bytes::from(
            "event: ping\ndata: {\"type\":\"ping\"}\n\n",
        )));
    }
    let initial = stream::iter(initial_frames);
    let keepalive = interval_at(
        Instant::now() + Duration::from_secs(WEB_SEARCH_PING_INTERVAL_SECS),
        Duration::from_secs(WEB_SEARCH_PING_INTERVAL_SECS),
    );
    let updates = stream::unfold(
        (receiver, keepalive),
        |(mut receiver, mut keepalive)| async move {
            tokio::select! {
                item = receiver.recv() => item.map(|bytes| {
                    (Ok::<Bytes, Infallible>(bytes), (receiver, keepalive))
                }),
                _ = keepalive.tick() => Some((
                    Ok::<Bytes, Infallible>(Bytes::from(
                        "event: ping\ndata: {\"type\":\"ping\"}\n\n",
                    )),
                    (receiver, keepalive),
                )),
            }
        },
    );

    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(header::CONNECTION, "keep-alive");
    if is_proxied {
        builder = builder.header("x-accel-buffering", "no");
    }
    builder
        .body(Body::from_stream(initial.chain(updates)))
        .unwrap()
}

async fn response_error_details(response: Response, anthropic_strict: bool) -> (String, String) {
    let status = response.status();
    let body = to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap_or_default();
    let value: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let raw_type = value
        .pointer("/error/type")
        .and_then(Value::as_str)
        .unwrap_or("api_error");
    let error_type = if anthropic_strict
        && matches!(raw_type, "upstream_error" | "internal_error")
    {
        "api_error".to_string()
    } else {
        raw_type.to_string()
    };
    let message = value
        .pointer("/error/message")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| {
            if anthropic_strict {
                "Internal server error".to_string()
            } else {
                format!("web_search agentic loop failed with HTTP {status}")
            }
        });
    (error_type, message)
}

fn without_web_search_presentation(content: Vec<Value>) -> Vec<Value> {
    content
        .into_iter()
        .filter(|block| {
            !matches!(
                block.get("type").and_then(Value::as_str),
                Some("server_tool_use" | "web_search_tool_result")
            )
        })
        .collect()
}

/// Best-effort string extraction from a `catch_unwind` payload (`Box<dyn Any + Send>`).
/// Panics almost always carry `&str` or `String` (the `panic!`/`unwrap`/`expect` message);
/// anything else is reported as a fixed placeholder rather than failing to log at all.
fn panic_message(panic: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_web_search(
    provider: &Arc<KiroProvider>,
    tool_use: &CompletedToolUse,
    tracer: &RequestTracer,
    group: Option<&str>,
    final_round: bool,
    anthropic_strict: bool,
    allowed_domains: &[String],
    blocked_domains: &[String],
    emitter: &mut Option<&mut WebSearchSseEmitter>,
) -> anyhow::Result<Option<WebSearchResults>> {
    let query = tool_query(tool_use);
    let pending = if let Some(emitter) = emitter.as_deref_mut() {
        Some(emitter.begin_search(query.as_deref().unwrap_or("")).await)
    } else {
        None
    };

    let result = if let Some(query) = query {
        log_normalized_web_search_query(tool_use, &query);
        let upstream_query =
            websearch::apply_domain_query_directives(&query, allowed_domains, blocked_domains);
        let (_, mcp_request) = websearch::create_mcp_request(&upstream_query);
        match websearch::call_mcp_api(provider, &mcp_request, Some(tracer), group).await {
            Ok(response) => websearch::parse_search_results(&response).map(|r| {
                let r = if anthropic_strict {
                    websearch::sanitize_web_search_results(&query, r)
                } else {
                    r
                };
                websearch::filter_web_search_results_by_domains(r, allowed_domains, blocked_domains)
            }),
            Err(error) if websearch::is_no_results_mcp_error(&error) => {
                tracing::warn!(
                    final_round,
                    "web_search MCP returned no results; continuing with an empty result"
                );
                None
            }
            Err(error) => {
                // The MCP call itself failed: close the `server_tool_use` block
                // opened above instead of leaving it dangling for the caller's
                // terminal `error` event (every content_block_start must pair
                // with a content_block_stop before a stream ends).
                if let (Some(emitter), Some(pending)) = (emitter.as_deref_mut(), pending) {
                    emitter.abort_search(pending).await;
                }
                return Err(error);
            }
        }
    } else {
        log_invalid_web_search_input(tool_use);
        None
    };

    if let (Some(emitter), Some(pending)) = (emitter.as_deref_mut(), pending) {
        emitter.complete_search(pending, &result).await;
    }
    Ok(result)
}

fn aggregated_trace_usage(usage: TokenUsage, credits: f64, source: UsageSource) -> TraceUsage {
    let usage = usage.sanitized();
    TraceUsage {
        input_tokens: usage.uncached_input_tokens as u64,
        output_tokens: usage.output_tokens as u64,
        cache_creation_tokens: usage.cache_write_input_tokens as u64,
        cache_read_tokens: usage.cache_read_input_tokens as u64,
        credits: if credits.is_finite() && credits > 0.0 {
            credits
        } else {
            0.0
        },
        source,
    }
}

fn finalize_aggregated_trace(
    tracer: &RequestTracer,
    status: &str,
    error_type: Option<&str>,
    error_message: Option<&str>,
    usage: TokenUsage,
    credits: f64,
    source: UsageSource,
) {
    tracer.finalize(
        status,
        error_type,
        error_message,
        None,
        aggregated_trace_usage(usage, credits, source),
    );
}

/// web_search 循环中的拒答自动回退上下文
pub(super) struct WebSearchRefusalFallback {
    pub manager: crate::model::refusal_fallback::RefusalFallbackManager,
    pub original_model: String,
    pub target_model: String,
    pub conversation_id: String,
}

/// Strict Anthropic protocol context passed into `run_web_search_loop` when
/// handling an official `/v1/messages` request.
#[derive(Clone)]
pub(super) struct WebSearchAnthropicContext {
    pub request_id: String,
    pub canonical_model: String,
    pub is_proxied: bool,
    pub tool_id_mapper: SharedToolIdMapper,
    pub sig_authority: SharedThinkingSignatureAuthority,
}

async fn evaluate_websearch_round_cache_deferred(
    cache_meter: Option<&SharedCacheMeter>,
    payload: &mut MessagesRequest,
    canonical_model_override: Option<&str>,
    key_id: u64,
) -> (CacheUsage, super::cache_metering::PendingCacheWrites) {
    let Some(cache) = cache_meter else {
        return (
            CacheUsage::default(),
            super::cache_metering::PendingCacheWrites::default(),
        );
    };
    if let Some(canonical) = canonical_model_override
        .map(str::to_string)
        .filter(|m| m.as_str() != payload.model)
    {
        let saved_model = std::mem::replace(&mut payload.model, canonical);
        let res = super::cache_metering::compute_cache_usage_deferred(cache, payload, key_id).await;
        payload.model = saved_model;
        res
    } else {
        super::cache_metering::compute_cache_usage_deferred(cache, payload, key_id).await
    }
}

fn build_initial_websearch_stream_event(
    display_model: &str,
    initial_input_tokens: i32,
    round0_cache_usage: CacheUsage,
    anthropic_strict: bool,
) -> SseEvent {
    let mut initial_event = initial_stream_event(display_model, initial_input_tokens);
    if anthropic_strict
        || round0_cache_usage.policy.is_some()
        || round0_cache_usage.cache_covered_est > 0
    {
        let (input, creation, read) = round0_cache_usage.split_against_total(initial_input_tokens);
        let usage = &mut initial_event.data["message"]["usage"];
        usage["input_tokens"] = json!(input);
        usage["cache_creation_input_tokens"] = json!(creation);
        usage["cache_read_input_tokens"] = json!(read);
        round0_cache_usage.attach_creation_details(usage, creation);
    }
    initial_event
}

/// web_search loop entry point
///
/// `stream_client`: whether the client wants SSE (true) or a single JSON response (false).
#[allow(clippy::too_many_arguments)]
pub(super) async fn run_web_search_loop(
    provider: Arc<KiroProvider>,
    mut payload: MessagesRequest,
    hook: UsageRecordHook,
    tracer: Arc<RequestTracer>,
    stream_client: bool,
    group: Option<String>,
    tool_compatibility_mode: ToolCompatibilityMode,
    cache_meter: Option<SharedCacheMeter>,
    key_id: u64,
    custom_headers: Option<crate::model::custom_headers::CustomHeadersManager>,
    refusal_fallback: Option<WebSearchRefusalFallback>,
    anthropic_ctx: Option<WebSearchAnthropicContext>,
) -> Response {
    let anthropic_strict = anthropic_ctx.is_some();
    if !stream_client {
        let mut resp = run_web_search_loop_inner(
            provider,
            payload,
            hook,
            tracer.clone(),
            group.clone(),
            tool_compatibility_mode,
            cache_meter,
            key_id,
            None,
            None,
            refusal_fallback,
            anthropic_ctx,
        )
        .await;
        if !anthropic_strict {
            super::handlers::attach_custom_headers(
                &mut resp,
                custom_headers.as_ref(),
                &tracer.header_context(None, group.as_deref()),
            );
        }
        return resp;
    }

    let canonical_override = anthropic_ctx.as_ref().map(|c| c.canonical_model.clone());
    let display_model = match canonical_override.as_deref() {
        Some(m) => m.to_string(),
        None if anthropic_strict => canonical_anthropic_model_id(&payload.model),
        None => payload.model.clone(),
    };
    let initial_input_tokens = token::count_all_tokens_ref(
        &display_model,
        payload.system.as_deref(),
        &payload.messages,
        payload.tools.as_deref(),
    ) as i32;
    let (round0_cache_usage, round0_pending_writes) = evaluate_websearch_round_cache_deferred(
        cache_meter.as_ref(),
        &mut payload,
        canonical_override.as_deref(),
        key_id,
    )
    .await;
    let is_proxied = anthropic_ctx.as_ref().is_some_and(|c| c.is_proxied);
    let initial_event = build_initial_websearch_stream_event(
        &display_model,
        initial_input_tokens,
        round0_cache_usage,
        anthropic_strict,
    );
    let (sender, receiver) = mpsc::channel(WEB_SEARCH_PROGRESS_CAPACITY);
    let tracer_inner = tracer.clone();
    let group_inner = group.clone();
    tokio::spawn(async move {
        let receiver_guard = sender.clone();
        let mut emitter = WebSearchSseEmitter::new(sender);
        emitter.cache_usage = round0_cache_usage;
        emitter.anthropic_strict = anthropic_strict;
        let Some(outcome) = while_receiver_open(
            &receiver_guard,
            AssertUnwindSafe(run_web_search_loop_inner(
                provider,
                payload,
                hook,
                tracer_inner,
                group_inner,
                tool_compatibility_mode,
                cache_meter,
                key_id,
                Some((round0_cache_usage, round0_pending_writes)),
                Some(&mut emitter),
                refusal_fallback,
                anthropic_ctx,
            ))
            .catch_unwind(),
        )
        .await
        else {
            tracing::debug!("web_search SSE receiver disconnected; cancelling agentic loop");
            return;
        };
        match outcome {
            Ok(response) => {
                if !emitter.terminal {
                    let (error_type, message) =
                        response_error_details(response, anthropic_strict).await;
                    emitter.fail(&error_type, &message).await;
                }
            }
            Err(panic) => {
                tracing::error!(
                    panic = %panic_message(&panic),
                    "web_search agentic loop panicked"
                );
                if !emitter.terminal {
                    emitter
                        .fail("api_error", "Internal server error")
                        .await;
                }
            }
        }
    });

    let mut resp = render_channel_sse_with_proxy(initial_event, receiver, is_proxied, anthropic_strict);
    if !anthropic_strict {
        super::handlers::attach_custom_headers(
            &mut resp,
            custom_headers.as_ref(),
            &tracer.header_context(None, group.as_deref()),
        );
    }
    resp
}

#[allow(clippy::too_many_arguments)]
async fn run_web_search_loop_inner(
    provider: Arc<KiroProvider>,
    mut payload: MessagesRequest,
    hook: UsageRecordHook,
    tracer: Arc<RequestTracer>,
    group: Option<String>,
    tool_compatibility_mode: ToolCompatibilityMode,
    cache_meter: Option<SharedCacheMeter>,
    key_id: u64,
    mut precomputed_round0_cache: Option<(CacheUsage, super::cache_metering::PendingCacheWrites)>,
    mut emitter: Option<&mut WebSearchSseEmitter>,
    mut refusal_fallback: Option<WebSearchRefusalFallback>,
    anthropic_ctx: Option<WebSearchAnthropicContext>,
) -> Response {
    let anthropic_strict = anthropic_ctx.is_some();
    let mut presentation: Vec<Value> = Vec::new();
    let mut all_search_sources: Vec<super::protocol::WebSearchCitationSource> = Vec::new();
    let mut settlement = WebSearchUsageSettlement::new(hook, tracer.clone());
    let mut latest_metering: Option<MeteringEvent> = None;
    let mut accumulated_cache_usage = cache_meter
        .as_ref()
        .and_then(|cache| cache.fixed_usage(&payload, key_id))
        .unwrap_or_default();
    let mut all_thinking = String::new();
    let mut last_native_thinking: Option<(String, String)> = None;

    for round_idx in 0..=MAX_WEB_SEARCH_ROUNDS {
        let mut empty_retries = 0usize;
        let mut round = loop {
            let token_count_model = anthropic_ctx
                .as_ref()
                .map(|c| c.canonical_model.as_str())
                .unwrap_or(&payload.model);
            let round_fallback_input_tokens = token::count_all_tokens_ref(
                token_count_model,
                payload.system.as_deref(),
                &payload.messages,
                payload.tools.as_deref(),
            ) as i32;
            let (round_cache_usage, round_pending_writes) = match precomputed_round0_cache.take() {
                Some(pair) => pair,
                None => {
                    evaluate_websearch_round_cache_deferred(
                        cache_meter.as_ref(),
                        &mut payload,
                        anthropic_ctx.as_ref().map(|c| c.canonical_model.as_str()),
                        key_id,
                    )
                    .await
                }
            };
            let (round, credential_id) = match run_round(
                &provider,
                &payload,
                round_fallback_input_tokens,
                round_cache_usage,
                tracer.as_ref(),
                group.as_deref(),
                tool_compatibility_mode,
                anthropic_ctx.as_ref(),
            )
            .await
            {
                Ok(v) => v,
                Err(failure) => {
                    if failure.response.status() == StatusCode::UNAUTHORIZED && round_idx == 0 && empty_retries == 0 {
                        settlement.discard();
                        return failure.response;
                    }
                    if failure.response.status() == StatusCode::UNAUTHORIZED {
                        settlement.finish("error", "error", Some(failure.error_type), Some(&failure.error_message));
                        return failure.response;
                    }
                    if let Some(usage) = failure.token_usage {
                        settlement.add(failure.credential_id, usage, failure.credits);
                        settlement.note_source(failure.usage_source);
                    } else {
                        settlement.add(
                            failure.credential_id,
                            TokenUsage::default(),
                            failure.credits,
                        );
                    }
                    settlement.finish(
                        "error",
                        "error",
                        Some(failure.error_type),
                        Some(&failure.error_message),
                    );
                    return failure.response;
                }
            };
            if let Some(ref cache) = cache_meter {
                if !round_pending_writes.is_empty() {
                    super::cache_metering::commit_pending_cache_writes(
                        cache,
                        &round_pending_writes,
                    )
                    .await;
                }
            }
            if accumulated_cache_usage.policy.is_none() {
                accumulated_cache_usage.creation_5m_est = accumulated_cache_usage
                    .creation_5m_est
                    .saturating_add(round_cache_usage.creation_5m_est);
                accumulated_cache_usage.creation_1h_est = accumulated_cache_usage
                    .creation_1h_est
                    .saturating_add(round_cache_usage.creation_1h_est);
                accumulated_cache_usage.one_hour = accumulated_cache_usage.creation_1h_est > 0
                    && accumulated_cache_usage.creation_5m_est == 0;
            }
            let (round_usage, usage_source) = round.resolved_token_usage_for_surface(
                round_fallback_input_tokens,
                round_cache_usage,
                anthropic_strict,
            );
            settlement.add(credential_id, round_usage, round.credits);
            settlement.note_source(usage_source);
            // 跨 round 保留最近一次 meteringEvent 的单位字段；最终响应中的 usage
            // 会替换为 settlement 累计的所有模型调用费用。
            // (clone 以避免与 empty_tool_result_disposition 后续对 round 的借用冲突)。
            if let Some(ref m) = round.last_metering {
                latest_metering = Some(m.clone());
            }

            match empty_tool_result_disposition(&payload, &round, empty_retries) {
                EmptyToolResultDisposition::Accept => {}
                EmptyToolResultDisposition::Retry => {
                    empty_retries += 1;
                    tracing::warn!(
                        round = round_idx,
                        retry = empty_retries,
                        "upstream returned an empty assistant turn after tool_result; retrying"
                    );
                    continue;
                }
                EmptyToolResultDisposition::Fail => {
                    settlement.finish(
                        "error",
                        "error",
                        Some(outcome::UNKNOWN),
                        Some(
                            "Upstream returned no assistant text or tool call after a tool result.",
                        ),
                    );
                    tracing::error!(
                        round = round_idx,
                        "upstream repeated an empty assistant turn after tool_result"
                    );
                    if let Some(ref ctx) = anthropic_ctx {
                        return anthropic_error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "api_error",
                            "Internal server error",
                            &ctx.request_id,
                        );
                    }
                    return (
                        StatusCode::BAD_GATEWAY,
                        Json(ErrorResponse::new(
                            "upstream_error",
                            "Upstream returned no assistant text or tool call after a tool result."
                                .to_string(),
                        )),
                    )
                        .into_response();
                }
            }

            // 若本轮命中内容过滤拒答且允许自动回退（且尚未向客户端输出正文），切目标模型重跑本轮
            if is_refusal(&round.stop_reason_override) {
                let category = round
                    .refusal_info
                    .as_ref()
                    .and_then(|r| r.category.as_deref());
                if crate::model::refusal_fallback::RefusalFallbackManager::is_fallback_eligible_category(category) {
                    if let Some(fb) = refusal_fallback.take() {
                        let detail = round
                            .refusal_info
                            .as_ref()
                            .map(crate::kiro::model::events::MetadataEvent::format_refusal_detail)
                            .unwrap_or_else(|| {
                                crate::kiro::model::events::CONTENT_FILTERED_STOP_REASON.to_string()
                            });
                        tracing::warn!(
                            original_model = %fb.original_model,
                            fallback_model = %fb.target_model,
                            refusal = %detail,
                            "web_search 循环命中内容过滤拒答，自动回退至目标模型重跑本轮"
                        );
                        fb.manager.record_session_fallback(
                            &fb.conversation_id,
                            &fb.original_model,
                            &fb.target_model,
                        );
                        tracer.record_refusal_fallback(&fb.target_model, detail);
                        tracer.clear_upstream_effort();
                        payload.model = fb.target_model;
                        continue;
                    }
                }
                if let Some(ref info) = round.refusal_info {
                    tracer.set_refusal_detail(
                        crate::kiro::model::events::MetadataEvent::format_refusal_detail(info),
                    );
                }
            }

            // Only surface reasoning from the accepted attempt. An empty attempt is
            // discarded and retried, so replaying its hidden reasoning would duplicate
            // or contradict the successful attempt's summary.
            if !round.thinking.is_empty() {
                if !all_thinking.is_empty() {
                    all_thinking.push_str("\n\n");
                }
                all_thinking.push_str(&round.thinking);
                if let Some(ref sig) = round.thinking_signature {
                    last_native_thinking = Some((round.thinking.clone(), sig.clone()));
                }
            } else if let Some(ref sig) = round.thinking_signature {
                last_native_thinking = Some((String::new(), sig.clone()));
            }

            break round;
        };

        if is_refusal(&round.stop_reason_override) {
            // Cancel this round's calls before either search path runs. Clearing
            // the recovery table also prevents text leaks from becoming calls.
            round.tool_uses.clear();
            round.invoke_tool_schemas.clear();
        }

        // 拒答是终态：即便本轮带了 web_search，也不再续跑搜索轮次，直接带 refusal 收尾。
        let (allowed_domains, blocked_domains) = websearch::extract_web_search_domain_filters(&payload);
        if !is_refusal(&round.stop_reason_override)
            && should_search_round(round_idx, &round.tool_uses)
        {
            // Real search: if any one fails -> propagate the error, never silently turn it into "No results found"
            let mut searched: Vec<Option<WebSearchResults>> =
                Vec::with_capacity(round.tool_uses.len());
            for tu in &round.tool_uses {
                match execute_web_search(
                    &provider,
                    tu,
                    tracer.as_ref(),
                    group.as_deref(),
                    false,
                    anthropic_strict,
                    &allowed_domains,
                    &blocked_domains,
                    &mut emitter,
                )
                .await
                {
                    Ok(result) => {
                        if anthropic_strict {
                            all_search_sources.extend(websearch::extract_citation_sources(&result));
                        }
                        searched.push(result);
                    }
                    Err(e) => {
                        tracing::warn!("web_search MCP call failed: {}", e);
                        let error_message = e.to_string();
                        settlement.finish(
                            "error",
                            "error",
                            last_attempt_outcome(tracer.as_ref()),
                            Some(&error_message),
                        );
                        return if let Some(ref ctx) = anthropic_ctx {
                            map_provider_error_for_surface(e, true, &ctx.request_id)
                        } else {
                            map_provider_error(e)
                        };
                    }
                }
            }
            append_search_round_for_surface(
                &mut payload,
                &round,
                &searched,
                &mut presentation,
                anthropic_strict,
            );
            continue;
        }

        // Terminate: this round is not "pure web_search", or the limit has been reached -> flush to the client.
        // stop_reason must reflect CLIENT tools only: web_search is handled internally
        // (presented as server_tool_use, not a pending tool_use), so a round with only
        // web_search must end as "end_turn", not "tool_use" (otherwise the host would
        // wait for a client tool call that is never emitted).
        let (_web_uses, client_uses) = partition_tool_uses(&round.tool_uses);
        // INVARIANT: web_search is ALWAYS executed internally and is NEVER flushed
        // as a raw tool_use (the Codex host has no executor for it and rejects it
        // with "unsupported call: web_search"). This covers the mixed-round case
        // (web_search + exec) and the round-limit case: search every web_search call
        // in this final round here, then build the flushed content with web_search
        // presented as server_tool_use + web_search_tool_result while client tools
        // (exec, etc.) are returned verbatim.
        let mut searched: Vec<Option<WebSearchResults>> = Vec::with_capacity(round.tool_uses.len());
        for tu in &round.tool_uses {
            if tu.name == "web_search" {
                match execute_web_search(
                    &provider,
                    tu,
                    tracer.as_ref(),
                    group.as_deref(),
                    true,
                    anthropic_strict,
                    &allowed_domains,
                    &blocked_domains,
                    &mut emitter,
                )
                .await
                {
                    Ok(result) => {
                        if anthropic_strict {
                            all_search_sources.extend(websearch::extract_citation_sources(&result));
                        }
                        searched.push(result);
                    }
                    Err(e) => {
                        tracing::warn!("web_search MCP call (final round) failed: {}", e);
                        let error_message = e.to_string();
                        settlement.finish(
                            "error",
                            "error",
                            last_attempt_outcome(tracer.as_ref()),
                            Some(&error_message),
                        );
                        return if let Some(ref ctx) = anthropic_ctx {
                            map_provider_error_for_surface(e, true, &ctx.request_id)
                        } else {
                            map_provider_error(e)
                        };
                    }
                }
            } else {
                searched.push(None);
            }
        }

        // Enforce client stop_sequences on the final assistant text in strict mode.
        let mut matched_stop_sequence: Option<String> = None;
        if anthropic_strict && round.stop_reason_override.is_none() && !round.text.is_empty() {
            if let Some(seqs) = payload.stop_sequences.as_ref().filter(|s| !s.is_empty()) {
                let mut matcher = StopSequenceMatcher::new(seqs.clone());
                let out = matcher.push(&round.text);
                if let Some(matched) = out.matched {
                    round.text = out.emit;
                    matched_stop_sequence = Some(matched);
                    round.stop_reason_override = Some("stop_sequence".to_string());
                } else {
                    let mut final_text = out.emit;
                    final_text.push_str(&matcher.finish());
                    round.text = final_text;
                }
            }
        }

        let presentation_len = presentation.len();
        let mut content = build_flush_content_for_surface(
            presentation.clone(),
            &round.text,
            &round.tool_uses,
            &searched,
            &round.invoke_tool_schemas,
            &round.tool_name_map,
            anthropic_ctx.as_ref().map(|c| c.tool_id_mapper.as_ref()),
        );
        // Attach official Anthropic `web_search_result_location` citations to final assistant
        // text blocks grounded against the executed `web_search_result` entries.
        if anthropic_strict && !all_search_sources.is_empty() && !is_refusal(&round.stop_reason_override) {
            let mut expanded = Vec::with_capacity(content.len());
            for block in content {
                if block.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(orig_text) = block.get("text").and_then(Value::as_str) {
                        if let Some(cited) = super::protocol::build_web_search_cited_text_blocks(
                            orig_text,
                            &all_search_sources,
                        ) {
                            expanded.extend(cited);
                            continue;
                        }
                    }
                }
                expanded.push(block);
            }
            content = expanded;
        }
        // When strict mode + client requested thinking, emit a signed Anthropic
        // `thinking` block rather than dropping it or emitting `kiro_thinking`.
        if let Some(ref ctx) = anthropic_ctx {
            if payload.thinking.as_ref().is_some_and(|t| t.is_enabled())
                && !all_thinking.is_empty()
            {
                let canonical_model =
                    super::protocol::canonical_anthropic_model_id(&payload.model);
                let omit_display = payload
                    .thinking
                    .as_ref()
                    .is_some_and(|t| t.omits_thinking_display(&canonical_model));
                let model_family = model_family_for_signature(&payload.model);
                let bound_text = if omit_display {
                    ""
                } else {
                    all_thinking.as_str()
                };
                let signature = ctx.sig_authority.sign_thinking_with_raw_and_native(
                    bound_text,
                    &all_thinking,
                    last_native_thinking
                        .as_ref()
                        .map(|(nt, ns)| (nt.as_str(), ns.as_str())),
                    &model_family,
                );
                let insert_at = presentation_len.min(content.len());
                content.insert(
                    insert_at,
                    json!({
                        "type": "thinking",
                        "thinking": bound_text,
                        "signature": signature
                    }),
                );
            }
        }

        // stop_reason must be computed from the FINAL flushed content, not just
        // round.tool_uses: the <invoke> fault tolerance can reclaim a structured tool_use
        // out of the assistant text (the common leak case where the model emits the call as
        // text and round.tool_uses is empty). See resolve_flush_stop_reason for the rules.
        let stop_reason = resolve_flush_stop_reason(
            round.stop_reason_override.as_deref(),
            client_uses.is_empty(),
            &content,
        );

        let final_usage = settlement.usage();
        let final_metering = settlement.response_metering(latest_metering.as_ref());
        let thinking_requested = payload.thinking.as_ref().is_some_and(|t| t.is_enabled());
        if !all_thinking.is_empty() {
            let mode = if thinking_requested {
                crate::admin::trace_db::returned_thinking_mode::NATIVE
            } else {
                crate::admin::trace_db::returned_thinking_mode::SUPPRESSED
            };
            tracer.set_returned_thinking(mode, all_thinking.chars().count() as u64);
        } else {
            tracer.set_returned_thinking(
                crate::admin::trace_db::returned_thinking_mode::NONE,
                0,
            );
        }
        tracer.set_stop_reason(&stop_reason);
        settlement.finish("success", "success", None, None);

        return if let Some(emitter) = emitter.as_deref_mut() {
            emitter.cache_usage = accumulated_cache_usage;
            emitter
                .finish_with_stop_sequence(
                    content,
                    &stop_reason,
                    matched_stop_sequence.as_deref(),
                    final_usage,
                    &all_thinking,
                    final_metering.as_ref(),
                )
                .await;
            StatusCode::OK.into_response()
        } else {
            let display_model = match anthropic_ctx.as_ref() {
                Some(ctx) => ctx.canonical_model.clone(),
                None => payload.model.clone(),
            };
            render_json_with_cache(
                &display_model,
                content,
                &stop_reason,
                matched_stop_sequence.as_deref(),
                final_usage,
                &all_thinking,
                final_metering.as_ref(),
                accumulated_cache_usage,
                anthropic_strict,
            )
        };
    }

    // Theoretically unreachable (the loop always returns)
    settlement.finish(
        "error",
        "error",
        Some(outcome::UNKNOWN),
        Some("web_search loop exited unexpectedly"),
    );
    let request_id = anthropic_ctx
        .as_ref()
        .map(|c| c.request_id.clone())
        .unwrap_or_else(generate_request_id);
    anthropic_error_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        "api_error",
        "Internal server error",
        &request_id,
    )
}

/// Single JSON response (non-streaming)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn render_json(
    model: &str,
    content: Vec<Value>,
    stop_reason: &str,
    token_usage: TokenUsage,
    thinking: &str,
    metering: Option<&MeteringEvent>,
) -> Response {
    render_json_for_surface(model, content, stop_reason, token_usage, thinking, metering, false)
}

/// Surface-aware single JSON response (used by pure WebSearch fast path).
pub(crate) fn render_json_for_surface(
    model: &str,
    content: Vec<Value>,
    stop_reason: &str,
    token_usage: TokenUsage,
    thinking: &str,
    metering: Option<&MeteringEvent>,
    anthropic_strict: bool,
) -> Response {
    render_json_with_cache(
        model,
        content,
        stop_reason,
        None,
        token_usage,
        thinking,
        metering,
        CacheUsage::default(),
        anthropic_strict,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_json_with_cache(
    model: &str,
    content: Vec<Value>,
    stop_reason: &str,
    stop_sequence: Option<&str>,
    token_usage: TokenUsage,
    thinking: &str,
    metering: Option<&MeteringEvent>,
    cache_usage: CacheUsage,
    anthropic_strict: bool,
) -> Response {
    let token_usage = token_usage.sanitized();
    let web_search_count = content
        .iter()
        .filter(|b| b.get("type").and_then(Value::as_str) == Some("server_tool_use"))
        .count();
    let mut usage = json!({
        "input_tokens": token_usage.uncached_input_tokens,
        "output_tokens": token_usage.output_tokens,
        "cache_creation_input_tokens": token_usage.cache_write_input_tokens,
        "cache_read_input_tokens": token_usage.cache_read_input_tokens
    });
    cache_usage.attach_creation_details(&mut usage, token_usage.cache_write_input_tokens);
    if anthropic_strict {
        if web_search_count > 0 {
            usage["server_tool_use"] = json!({ "web_search_requests": web_search_count });
        }
        usage["service_tier"] = json!("standard");
    } else if let Some(m) = metering {
        usage["credit_usage"] = json!(m.usage);
        usage["credit_unit"] = json!(m.unit);
        usage["credit_unit_plural"] = json!(m.unit_plural);
    }
    let mut body = json!({
        "id": generate_message_id(),
        "type": "message",
        "role": "assistant",
        "content": content,
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": usage
    });
    if !anthropic_strict && !thinking.is_empty() {
        body["kiro_thinking"] = json!(thinking);
    }
    (StatusCode::OK, Json(body)).into_response()
}

/// Renders the final content array into a sequence of SSE events
#[cfg(test)]
fn build_sse_events(
    model: &str,
    content: Vec<Value>,
    stop_reason: &str,
    token_usage: TokenUsage,
    metering: Option<&MeteringEvent>,
) -> Vec<SseEvent> {
    let token_usage = token_usage.sanitized();
    let mut events = Vec::new();
    let message_id = generate_message_id();

    events.push(SseEvent::new(
        "message_start",
        json!({
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {
                    "input_tokens": token_usage.uncached_input_tokens,
                    "output_tokens": 0,
                    "cache_creation_input_tokens": token_usage.cache_write_input_tokens,
                    "cache_read_input_tokens": token_usage.cache_read_input_tokens
                }
            }
        }),
    ));

    let (content_events, _) = build_sse_content_events(&content, 0);
    events.extend(content_events);

    let mut message_delta_usage = json!({ "output_tokens": token_usage.output_tokens });
    // 透传上游 meteringEvent 的 credit_* 字段（仅在拿到 meteringEvent 时）。
    if let Some(m) = metering {
        message_delta_usage["credit_usage"] = json!(m.usage);
        message_delta_usage["credit_unit"] = json!(m.unit);
        message_delta_usage["credit_unit_plural"] = json!(m.unit_plural);
    }
    events.push(SseEvent::new(
        "message_delta",
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason},
            "usage": message_delta_usage
        }),
    ));
    events.push(SseEvent::new(
        "message_stop",
        json!({"type": "message_stop"}),
    ));

    events
}

fn build_sse_content_events(content: &[Value], start_index: i32) -> (Vec<SseEvent>, i32) {
    let mut events = Vec::new();
    let mut next_index = start_index;
    for block in content {
        let btype = block.get("type").and_then(|v| v.as_str()).unwrap_or("");
        if !matches!(
            btype,
            "thinking" | "text" | "tool_use" | "server_tool_use" | "web_search_tool_result"
        ) {
            continue;
        }
        let index = next_index;
        next_index += 1;
        match btype {
            "thinking" => {
                let thinking_text = block.get("thinking").and_then(|v| v.as_str()).unwrap_or("");
                let signature = block.get("signature").and_then(|v| v.as_str()).unwrap_or("");
                events.push(SseEvent::new(
                    "content_block_start",
                    json!({
                        "type": "content_block_start", "index": index,
                        "content_block": {"type": "thinking", "thinking": ""}
                    }),
                ));
                if !thinking_text.is_empty() {
                    events.push(SseEvent::new(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta", "index": index,
                            "delta": {"type": "thinking_delta", "thinking": thinking_text}
                        }),
                    ));
                }
                if !signature.is_empty() {
                    events.push(SseEvent::new(
                        "content_block_delta",
                        json!({
                            "type": "content_block_delta", "index": index,
                            "delta": {"type": "signature_delta", "signature": signature}
                        }),
                    ));
                }
                events.push(SseEvent::new(
                    "content_block_stop",
                    json!({
                        "type": "content_block_stop", "index": index
                    }),
                ));
            }
            "text" => {
                let text = block.get("text").and_then(|v| v.as_str()).unwrap_or("");
                events.push(SseEvent::new(
                    "content_block_start",
                    json!({
                        "type": "content_block_start", "index": index,
                        "content_block": {"type": "text", "text": ""}
                    }),
                ));
                if let Some(cites) = block.get("citations").and_then(|v| v.as_array()) {
                    for cite in cites {
                        events.push(SseEvent::new(
                            "content_block_delta",
                            json!({
                                "type": "content_block_delta", "index": index,
                                "delta": {"type": "citations_delta", "citation": cite}
                            }),
                        ));
                    }
                }
                events.push(SseEvent::new(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta", "index": index,
                        "delta": {"type": "text_delta", "text": text}
                    }),
                ));
                events.push(SseEvent::new(
                    "content_block_stop",
                    json!({
                        "type": "content_block_stop", "index": index
                    }),
                ));
            }
            "tool_use" => {
                let id = block.get("id").and_then(|v| v.as_str()).unwrap_or("");
                let name = block.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                let partial = serde_json::to_string(&input).unwrap_or_else(|_| "{}".to_string());
                events.push(SseEvent::new(
                    "content_block_start",
                    json!({
                        "type": "content_block_start", "index": index,
                        "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}
                    }),
                ));
                events.push(SseEvent::new(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta", "index": index,
                        "delta": {"type": "input_json_delta", "partial_json": partial}
                    }),
                ));
                events.push(SseEvent::new(
                    "content_block_stop",
                    json!({
                        "type": "content_block_stop", "index": index
                    }),
                ));
            }
            "server_tool_use" | "web_search_tool_result" => {
                events.push(SseEvent::new(
                    "content_block_start",
                    json!({
                        "type": "content_block_start", "index": index,
                        "content_block": block
                    }),
                ));
                events.push(SseEvent::new(
                    "content_block_stop",
                    json!({
                        "type": "content_block_stop", "index": index
                    }),
                ));
            }
            _ => {}
        }
    }
    (events, next_index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::websearch::{WebSearchResult, WebSearchResults};

    fn decode_sse(bytes: Bytes) -> (String, Value) {
        let text = String::from_utf8(bytes.to_vec()).unwrap();
        let event = text
            .lines()
            .find_map(|line| line.strip_prefix("event: "))
            .unwrap()
            .to_string();
        let data = text
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .unwrap();
        (event, serde_json::from_str(data).unwrap())
    }

    fn drain_sse(receiver: &mut mpsc::Receiver<Bytes>) -> Vec<(String, Value)> {
        let mut events = Vec::new();
        while let Ok(bytes) = receiver.try_recv() {
            events.push(decode_sse(bytes));
        }
        events
    }

    fn tu(name: &str) -> CompletedToolUse {
        CompletedToolUse {
            id: format!("toolu_{}", name),
            name: name.to_string(),
            input: json!({"query": "rust 2026"}),
        }
    }

    fn tu_with_input(input: Value) -> CompletedToolUse {
        CompletedToolUse {
            id: "toolu_web_search".to_string(),
            name: "web_search".to_string(),
            input,
        }
    }

    #[test]
    fn tool_query_normalizes_supported_input_shapes() {
        assert_eq!(
            tool_query(&tu_with_input(json!({"query": "  rust 2026  "}))),
            Some("rust 2026".to_string())
        );
        assert_eq!(
            tool_query(&tu_with_input(json!({"search_query": "南京演唱会"}))),
            Some("南京演唱会".to_string())
        );
        assert_eq!(
            tool_query(&tu_with_input(json!({"queries": ["", "上海天气"]}))),
            Some("上海天气".to_string())
        );
        assert_eq!(
            tool_query(&tu_with_input(json!({"query": {"text": "Paris weather"}}))),
            Some("Paris weather".to_string())
        );
    }

    #[test]
    fn tool_query_rejects_missing_or_non_string_input() {
        assert_eq!(tool_query(&tu_with_input(json!({"query": "   "}))), None);
        assert_eq!(tool_query(&tu_with_input(json!({"query": 42}))), None);
        assert_eq!(tool_query(&tu_with_input(json!({"other": true}))), None);
    }

    #[test]
    fn no_results_mcp_error_is_nonfatal() {
        assert!(websearch::is_no_results_mcp_error(&anyhow::anyhow!(
            "MCP error: -32602 - Tool returned no results"
        )));
        assert!(!websearch::is_no_results_mcp_error(&anyhow::anyhow!(
            "MCP error: -32602 - Invalid tool parameters provided"
        )));
    }

    #[tokio::test]
    async fn channel_response_exposes_message_start_before_background_progress() {
        let (sender, receiver) = mpsc::channel(WEB_SEARCH_PROGRESS_CAPACITY);
        let response = render_channel_sse(initial_stream_event("gpt-5.6-sol", 17), receiver);
        let mut body = response.into_body().into_data_stream();

        let first = tokio::time::timeout(Duration::from_millis(100), body.next())
            .await
            .expect("the initial SSE event must not wait for the background loop")
            .expect("the response must contain an initial event")
            .unwrap();
        let (event, data) = decode_sse(first);
        assert_eq!(event, "message_start");
        assert_eq!(data["message"]["usage"]["input_tokens"], json!(17));

        // Keep the sender alive through the assertion: the event came from the
        // response prefix rather than from progress-channel completion.
        drop(sender);
    }

    #[tokio::test]
    async fn streaming_emitter_orders_progress_and_deduplicates_final_search() {
        let (sender, mut receiver) = mpsc::channel(WEB_SEARCH_PROGRESS_CAPACITY);
        let mut emitter = WebSearchSseEmitter::new(sender);

        let pending = emitter.begin_search("Rust 2026").await;
        let started = drain_sse(&mut receiver);
        assert_eq!(started.len(), 1);
        assert_eq!(started[0].0, "content_block_start");
        assert_eq!(started[0].1["index"], json!(0));
        assert_eq!(
            started[0].1["content_block"]["type"],
            json!("server_tool_use")
        );
        assert_eq!(
            started[0].1["content_block"]["input"]["query"],
            json!("Rust 2026")
        );
        assert!(receiver.try_recv().is_err(), "search remains in progress");

        let results = fake_results("Rust 2026");
        emitter.complete_search(pending, &results).await;
        let mut events = started;
        events.extend(drain_sse(&mut receiver));

        let metering = metering_event(0.75);
        emitter
            .finish(
                vec![
                    json!({
                        "type": "server_tool_use", "id": "duplicate",
                        "name": "web_search", "input": {"query": "Rust 2026"}
                    }),
                    json!({
                        "type": "web_search_tool_result",
                        "content": [{"type": "web_search_result"}]
                    }),
                    json!({"type": "text", "text": "final answer"}),
                    json!({
                        "type": "tool_use", "id": "toolu_exec",
                        "name": "exec", "input": {"cmd": "pwd"}
                    }),
                ],
                "tool_use",
                TokenUsage {
                    uncached_input_tokens: 3,
                    output_tokens: 5,
                    cache_read_input_tokens: 7,
                    cache_write_input_tokens: 4,
                },
                "search reasoning",
                Some(&metering),
            )
            .await;
        events.extend(drain_sse(&mut receiver));

        assert_eq!(
            1 + events
                .iter()
                .filter(|(event, _)| event == "message_start")
                .count(),
            1,
            "message_start is emitted only by the channel response prefix"
        );

        let starts: Vec<&Value> = events
            .iter()
            .filter(|(event, _)| event == "content_block_start")
            .map(|(_, data)| data)
            .collect();
        let start_indexes: Vec<i64> = starts
            .iter()
            .map(|data| data["index"].as_i64().unwrap())
            .collect();
        assert_eq!(start_indexes, vec![0, 1, 2, 3]);
        assert_eq!(
            starts
                .iter()
                .filter(|data| data["content_block"]["type"] == "server_tool_use")
                .count(),
            1,
            "the final flush must not repeat an already streamed search"
        );
        assert_eq!(
            starts
                .iter()
                .filter(|data| data["content_block"]["type"] == "web_search_tool_result")
                .count(),
            1,
            "the final flush must not repeat an already streamed result"
        );
        let srv_id = &starts
            .iter()
            .find(|data| data["content_block"]["type"] == "server_tool_use")
            .unwrap()["content_block"]["id"];
        let result_ref = &starts
            .iter()
            .find(|data| data["content_block"]["type"] == "web_search_tool_result")
            .unwrap()["content_block"]["tool_use_id"];
        assert!(srv_id.is_string());
        assert_eq!(result_ref, srv_id, "streamed result must reference its server_tool_use");

        let stops: Vec<i64> = events
            .iter()
            .filter(|(event, _)| event == "content_block_stop")
            .map(|(_, data)| data["index"].as_i64().unwrap())
            .collect();
        assert_eq!(stops, vec![0, 1, 2, 3]);

        let delta = events
            .iter()
            .find(|(event, _)| event == "message_delta")
            .map(|(_, data)| data)
            .unwrap();
        assert_eq!(delta["delta"]["stop_reason"], json!("tool_use"));
        assert_eq!(delta["usage"]["input_tokens"], json!(3));
        assert_eq!(delta["usage"]["output_tokens"], json!(5));
        assert_eq!(delta["usage"]["cache_creation_input_tokens"], json!(4));
        assert_eq!(delta["usage"]["cache_read_input_tokens"], json!(7));
        assert_eq!(delta["usage"]["credit_usage"], json!(0.75));
        let reasoning_carrier = events
            .iter()
            .find(|(_, data)| data["kiro_thinking"] == "search reasoning")
            .expect("reasoning must be attached before final visible content");
        let reasoning_position = events
            .iter()
            .position(|event| std::ptr::eq(event, reasoning_carrier))
            .unwrap();
        let final_text_position = events
            .iter()
            .position(|(event, data)| {
                event == "content_block_delta"
                    && data["delta"]["type"] == "text_delta"
                    && data["delta"]["text"] == "final answer"
            })
            .unwrap();
        assert!(reasoning_position < final_text_position);
        assert_eq!(events.last().unwrap().0, "message_stop");
        assert!(emitter.terminal);
    }

    #[tokio::test]
    async fn receiver_disconnect_cancels_in_flight_work() {
        struct CancellationProbe(Option<tokio::sync::oneshot::Sender<()>>);

        impl Drop for CancellationProbe {
            fn drop(&mut self) {
                if let Some(sender) = self.0.take() {
                    let _ = sender.send(());
                }
            }
        }

        let (sender, receiver) = mpsc::channel::<Bytes>(1);
        let (cancelled_sender, cancelled_receiver) = tokio::sync::oneshot::channel();
        let probe = CancellationProbe(Some(cancelled_sender));
        let in_flight = async move {
            let _probe = probe;
            futures::future::pending::<()>().await;
        };

        drop(receiver);
        let result = tokio::time::timeout(
            Duration::from_millis(100),
            while_receiver_open(&sender, in_flight),
        )
        .await
        .expect("closed receiver must cancel the in-flight future");
        assert!(result.is_none());
        tokio::time::timeout(Duration::from_millis(100), cancelled_receiver)
            .await
            .expect("in-flight future must be dropped")
            .expect("cancellation probe must be notified");
    }

    #[tokio::test]
    async fn receiver_disconnect_settles_accumulated_usage_once() {
        let aggregator = Arc::new(crate::admin::usage_stats::UsageAggregator::new());
        let hook = UsageRecordHook {
            recorder: None,
            aggregator: Some(aggregator.clone()),
            client_keys: None,
            key_id: 0,
            model: "test-model".to_string(),
            started_at: std::time::Instant::now(),
            count_call: true,
        };
        let (sender, receiver) = mpsc::channel::<Bytes>(1);
        let in_flight = async move {
            let mut settlement = WebSearchUsageSettlement::without_trace(hook);
            settlement.add(
                7,
                TokenUsage {
                    uncached_input_tokens: 3,
                    output_tokens: 5,
                    cache_read_input_tokens: 7,
                    cache_write_input_tokens: 4,
                },
                0.75,
            );
            futures::future::pending::<()>().await;
        };

        drop(receiver);
        assert!(while_receiver_open(&sender, in_flight).await.is_none());

        let overview = aggregator.overview();
        assert_eq!(overview.today_calls, 1);
        assert_eq!(overview.today_errors, 1);
        assert_eq!(overview.today_input_tokens, 3);
        assert_eq!(overview.today_output_tokens, 5);
        assert_eq!(overview.today_credits, 0.75);
    }

    #[tokio::test]
    async fn streaming_emitter_reports_background_failure_as_anthropic_error() {
        let (sender, mut receiver) = mpsc::channel(WEB_SEARCH_PROGRESS_CAPACITY);
        let mut emitter = WebSearchSseEmitter::new(sender);
        emitter
            .fail("upstream_error", "MCP connection failed")
            .await;

        let events = drain_sse(&mut receiver);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, "error");
        assert_eq!(events[0].1["error"]["type"], json!("upstream_error"));
        assert_eq!(
            events[0].1["error"]["message"],
            json!("MCP connection failed")
        );
        assert!(emitter.terminal);

        emitter.fail("api_error", "must not duplicate").await;
        assert!(receiver.try_recv().is_err());
    }

    #[tokio::test]
    async fn abort_search_closes_the_dangling_block_before_a_terminal_error() {
        // Mirrors execute_web_search's error path: begin_search opens a
        // server_tool_use block, the MCP call fails, abort_search must close
        // it (content_block_stop only, no web_search_tool_result) BEFORE the
        // caller's terminal `error` event — every content_block_start must be
        // paired, exactly like stream.rs::generate_final_events closes open
        // blocks ahead of a mid-stream tool error.
        let (sender, mut receiver) = mpsc::channel(WEB_SEARCH_PROGRESS_CAPACITY);
        let mut emitter = WebSearchSseEmitter::new(sender);

        let pending = emitter.begin_search("Rust 2026").await;
        let started = drain_sse(&mut receiver);
        assert_eq!(started.len(), 1);
        assert_eq!(started[0].0, "content_block_start");
        let opened_index = started[0].1["index"].clone();

        emitter.abort_search(pending).await;
        emitter
            .fail("upstream_error", "MCP connection failed")
            .await;

        let events = drain_sse(&mut receiver);
        assert_eq!(
            events.len(),
            2,
            "expected a stop for the opened block, then error"
        );
        assert_eq!(events[0].0, "content_block_stop");
        assert_eq!(events[0].1["index"], opened_index);
        assert_eq!(events[1].0, "error");
        assert!(emitter.terminal);
    }

    #[tokio::test]
    async fn background_panic_closes_open_block_before_terminal_error() {
        // Regression for the tokio::spawn body: if the agentic loop panics,
        // unwinding must not drop `emitter` (and its `sender`) with no
        // terminal frame. Exercise the same catch_unwind + fail() shape used
        // in run_web_search_loop's spawned task, with a future that panics
        // standing in for a buggy loop body.
        let (sender, mut receiver) = mpsc::channel(WEB_SEARCH_PROGRESS_CAPACITY);
        tokio::spawn(async move {
            let mut emitter = WebSearchSseEmitter::new(sender);
            let outcome = std::panic::AssertUnwindSafe(async {
                let _pending = emitter.begin_search("Rust 2026").await;
                panic!("boom: simulated agentic loop bug");
            })
            .catch_unwind()
            .await;
            let Err(panic) = outcome;
            if !emitter.terminal {
                emitter.fail("internal_error", &panic_message(&panic)).await;
            }
        })
        .await
        .expect("the spawned task itself must not panic (catch_unwind absorbs it)");

        let events = drain_sse(&mut receiver);
        assert_eq!(events.len(), 3);
        assert_eq!(events[0].0, "content_block_start");
        assert_eq!(events[1].0, "content_block_stop");
        assert_eq!(events[0].1["index"], events[1].1["index"]);
        assert_eq!(events[2].0, "error");
        assert_eq!(events[2].1["error"]["type"], json!("internal_error"));
        assert_eq!(
            events[2].1["error"]["message"],
            json!("boom: simulated agentic loop bug")
        );
    }

    /// Build a permissive declared-tool schema table for build_flush_content tests.
    fn names(ns: &[&str]) -> super::super::stream::InvokeToolSchemas {
        ns.iter()
            .map(|s| (s.to_string(), json!({"type": "object"})))
            .collect()
    }

    /// Empty short->original tool name map for build_flush_content tests.
    fn nomap() -> std::collections::HashMap<String, String> {
        std::collections::HashMap::new()
    }

    // ---- should_search_round: hit / skip / limit reached ----

    #[test]
    fn round_with_only_web_search_continues() {
        // Hit: this round is all web_search and the limit is not reached -> keep searching
        let tools = vec![tu("web_search"), tu("web_search")];
        assert!(should_search_round(0, &tools));
        assert!(should_search_round(MAX_WEB_SEARCH_ROUNDS - 1, &tools));
    }

    #[test]
    fn round_with_exec_does_not_enter_loop() {
        // Skip: exec mixed in (not web_search) -> terminate, exec returned to the client as-is
        let mixed = vec![tu("web_search"), tu("exec")];
        assert!(!should_search_round(0, &mixed));
        // Same for exec-only
        let exec_only = vec![tu("exec")];
        assert!(!should_search_round(0, &exec_only));
    }

    #[test]
    fn round_with_no_tool_use_does_not_enter_loop() {
        // Skip: no tool_use at all (plain-text answer) -> terminate
        let empty: Vec<CompletedToolUse> = vec![];
        assert!(!should_search_round(0, &empty));
    }

    fn round_outcome(text: &str, tool_uses: Vec<CompletedToolUse>) -> RoundOutcome {
        RoundOutcome {
            text: text.to_string(),
            thinking: String::new(),
            thinking_signature: None,
            tool_uses,
            context_input_tokens: None,
            provider_token_usage: None,
            credits: 0.0,
            last_metering: None,
            stop_reason_override: None,
            refusal_info: None,
            stream_error: None,
            invoke_tool_schemas: super::super::stream::InvokeToolSchemas::new(),
            tool_name_map: std::collections::HashMap::new(),
        }
    }

    fn payload_with_last_block(block: Value) -> MessagesRequest {
        MessagesRequest {
            model: "gpt-5.6-terra".to_string(),
            max_tokens: 1024,
            messages: vec![Message {
                role: "user".to_string(),
                content: json!([block]),
            }],
            stream: false,
            system: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            output_config: None,
            metadata: None,
            cache_control: None,
            ..Default::default()
        }
    }

    #[test]
    fn empty_round_after_tool_result_retries_once_then_fails() {
        let payload = payload_with_last_block(json!({
            "type": "tool_result",
            "tool_use_id": "call_1",
            "content": "done"
        }));
        assert_eq!(
            empty_tool_result_disposition(&payload, &round_outcome("", vec![]), 0),
            EmptyToolResultDisposition::Retry
        );
        assert_eq!(
            empty_tool_result_disposition(
                &payload,
                &round_outcome("", vec![]),
                MAX_EMPTY_TOOL_RESULT_RETRIES,
            ),
            EmptyToolResultDisposition::Fail
        );
    }

    #[test]
    fn text_or_tool_call_after_tool_result_is_not_retried() {
        let payload = payload_with_last_block(json!({
            "type": "tool_result",
            "tool_use_id": "call_1",
            "content": "done"
        }));
        assert_eq!(
            empty_tool_result_disposition(&payload, &round_outcome("finished", vec![]), 0),
            EmptyToolResultDisposition::Accept
        );
        assert_eq!(
            empty_tool_result_disposition(&payload, &round_outcome("", vec![tu("exec")]), 0),
            EmptyToolResultDisposition::Accept
        );
    }

    #[test]
    fn empty_initial_round_is_not_misclassified_as_tool_continuation() {
        let payload = payload_with_last_block(json!({"type": "text", "text": "hello"}));
        assert_eq!(
            empty_tool_result_disposition(&payload, &round_outcome("", vec![]), 0),
            EmptyToolResultDisposition::Accept
        );
    }

    #[test]
    fn whitespace_and_reasoning_only_after_tool_result_is_retried() {
        let payload = payload_with_last_block(json!({
            "type": "tool_result",
            "tool_use_id": "call_1",
            "content": "done"
        }));
        let mut round = round_outcome(" \n\t", vec![]);
        round.thinking = "hidden reasoning without a client-visible continuation".to_string();
        assert_eq!(
            empty_tool_result_disposition(&payload, &round, 0),
            EmptyToolResultDisposition::Retry
        );
    }

    #[test]
    fn terminal_limit_reason_after_tool_result_is_not_retried() {
        let payload = payload_with_last_block(json!({
            "type": "tool_result",
            "tool_use_id": "call_1",
            "content": "done"
        }));
        let mut round = round_outcome("", vec![]);
        round.stop_reason_override = Some("max_tokens".to_string());
        assert_eq!(
            empty_tool_result_disposition(&payload, &round, 0),
            EmptyToolResultDisposition::Accept
        );
    }

    #[test]
    fn only_the_last_message_determines_tool_continuation() {
        let mut payload = payload_with_last_block(json!({
            "type": "tool_result",
            "tool_use_id": "call_1",
            "content": "done"
        }));
        payload.messages.push(Message {
            role: "user".to_string(),
            content: json!([{"type": "text", "text": "new user turn"}]),
        });
        assert_eq!(
            empty_tool_result_disposition(&payload, &round_outcome("", vec![]), 0),
            EmptyToolResultDisposition::Accept
        );
    }

    #[test]
    fn round_at_limit_stops_even_if_web_search() {
        // Limit reached: even if this round is all web_search, hitting the limit must stop (prevents an infinite loop)
        let tools = vec![tu("web_search")];
        assert!(!should_search_round(MAX_WEB_SEARCH_ROUNDS, &tools));
        assert!(!should_search_round(MAX_WEB_SEARCH_ROUNDS + 1, &tools));
    }

    // ---- build_result_block: search results -> Contract A web_search_result fields ----

    #[test]
    fn result_block_maps_contract_a_fields() {
        let results = WebSearchResults {
            results: vec![WebSearchResult {
                title: "Rust 1.99".to_string(),
                url: "https://example.com/rust".to_string(),
                snippet: Some("Rust 1.99 released".to_string()),
                published_date: None,
                id: None,
                domain: None,
                max_verbatim_word_limit: None,
                public_domain: None,
            }],
            total_results: Some(1),
            query: Some("rust".to_string()),
            error: None,
        };
        let block = build_result_block(&Some(results));
        assert_eq!(block.len(), 1);
        assert_eq!(block[0]["type"], "web_search_result");
        assert_eq!(block[0]["title"], "Rust 1.99");
        assert_eq!(block[0]["url"], "https://example.com/rust");
        assert_eq!(block[0]["encrypted_content"], "Rust 1.99 released");
    }

    #[test]
    fn result_block_none_is_empty() {
        // No results -> empty block (does not fabricate content)
        assert!(build_result_block(&None).is_empty());
    }

    // ---- search-failure pass-through: an Err from the MCP call must map to an error response, never silently become a 200 "No results found" ----

    #[test]
    fn mcp_failure_maps_to_error_response_not_silent_success() {
        // When the loop gets Err from call_mcp_api it directly `return map_provider_error(e)`,
        // before any generate_search_summary, so a search failure can never turn into a successful summary response.
        // This verifies that map_provider_error returns a non-2xx (BAD_GATEWAY) for a generic MCP error,
        // rather than 200, proving the pass-through path cannot produce a false green.
        let err = anyhow::anyhow!("MCP error: -1 - upstream unavailable");
        let resp = map_provider_error(err);
        assert!(
            !resp.status().is_success(),
            "a failed MCP search must return an error status and must not silently succeed"
        );
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    // ---- build_sse_events: present server_tool_use + result, and the exec tool_use is not swallowed ----

    #[test]
    fn sse_events_render_search_presentation_and_keep_exec() {
        let content = vec![
            json!({"type": "server_tool_use", "id": "srvtoolu_x", "name": "web_search", "input": {"query": "q"}}),
            json!({"type": "web_search_tool_result", "content": []}),
            json!({"type": "text", "text": "done"}),
            json!({"type": "tool_use", "id": "toolu_exec", "name": "exec", "input": {"cmd": "ls"}}),
        ];
        let events = build_sse_events(
            "claude-sonnet-4-8",
            content,
            "tool_use",
            token_usage(10, 5),
            None,
        );

        // Must contain message_start / message_delta(stop_reason) / message_stop
        assert_eq!(events.first().unwrap().event, "message_start");
        assert_eq!(events.last().unwrap().event, "message_stop");
        let delta = events.iter().find(|e| e.event == "message_delta").unwrap();
        assert_eq!(delta.data["delta"]["stop_reason"], "tool_use");

        // the server_tool_use block is placed into content_block_start as-is
        let has_server_tool = events.iter().any(|e| {
            e.event == "content_block_start" && e.data["content_block"]["type"] == "server_tool_use"
        });
        assert!(
            has_server_tool,
            "the server_tool_use block should be presented"
        );

        // the web_search_tool_result block is presented
        let has_result = events.iter().any(|e| {
            e.event == "content_block_start"
                && e.data["content_block"]["type"] == "web_search_tool_result"
        });
        assert!(
            has_result,
            "the web_search_tool_result block should be presented"
        );

        // exec tool_use is not swallowed: name=exec appears in start
        let has_exec = events.iter().any(|e| {
            e.event == "content_block_start"
                && e.data["content_block"]["type"] == "tool_use"
                && e.data["content_block"]["name"] == "exec"
        });
        assert!(
            has_exec,
            "the exec tool_use must be returned to the client as-is and not swallowed"
        );
    }
    // ---- INVARIANT: web_search must NEVER leave kiro-rs as a raw tool_use ----
    // Regression for the "mixed-round leak": when the final round mixes web_search
    // with a client tool (exec/get_time), the flush content must present web_search
    // as server_tool_use + web_search_tool_result (never raw tool_use), while the
    // client tool is returned verbatim. Previously the flush loop emitted
    // {"type":"tool_use","name":"web_search"} which the Codex host rejected with
    // "unsupported call: web_search".

    fn fake_results(q: &str) -> Option<WebSearchResults> {
        Some(WebSearchResults {
            results: vec![WebSearchResult {
                title: "T".to_string(),
                url: "https://example.com".to_string(),
                snippet: Some("snip".to_string()),
                published_date: None,
                id: None,
                domain: None,
                max_verbatim_word_limit: None,
                public_domain: None,
            }],
            total_results: Some(1),
            query: Some(q.to_string()),
            error: None,
        })
    }

    #[test]
    fn flush_content_mixed_round_never_emits_raw_web_search() {
        let tool_uses = vec![tu("web_search"), tu("exec")];
        let searched = vec![fake_results("rust 2026"), None];
        let content = build_flush_content(
            Vec::new(),
            "answer",
            &tool_uses,
            &searched,
            &names(&["exec"]),
            &nomap(),
        );

        let raw_web_search = content
            .iter()
            .any(|c| c["type"] == "tool_use" && c["name"] == "web_search");
        assert!(
            !raw_web_search,
            "web_search must never be flushed as a raw tool_use (host rejects it). content={:?}",
            content
        );

        assert!(
            content
                .iter()
                .any(|c| c["type"] == "server_tool_use" && c["name"] == "web_search"),
            "web_search must be presented as server_tool_use"
        );
        assert!(
            content
                .iter()
                .any(|c| c["type"] == "web_search_tool_result"),
            "web_search must carry a web_search_tool_result block"
        );
        let srv = content
            .iter()
            .find(|c| c["type"] == "server_tool_use")
            .unwrap();
        let res = content
            .iter()
            .find(|c| c["type"] == "web_search_tool_result")
            .unwrap();
        assert_eq!(res["tool_use_id"], srv["id"], "result must reference its server_tool_use");
        assert!(
            content
                .iter()
                .any(|c| c["type"] == "tool_use" && c["name"] == "exec"),
            "the exec client tool must be returned to the client as-is"
        );
        assert!(
            content
                .iter()
                .any(|c| c["type"] == "text" && c["text"] == "answer"),
            "assistant text must be preserved"
        );
    }

    #[test]
    fn flush_content_client_tools_only_passthrough() {
        let tool_uses = vec![tu("exec")];
        let searched: Vec<Option<WebSearchResults>> = vec![None];
        let content = build_flush_content(
            Vec::new(),
            "",
            &tool_uses,
            &searched,
            &names(&["exec"]),
            &nomap(),
        );
        assert!(
            content
                .iter()
                .any(|c| c["type"] == "tool_use" && c["name"] == "exec")
        );
        assert!(!content.iter().any(|c| c["type"] == "server_tool_use"));
    }

    // ---- FIX: web_search loop must run the same <invoke> text-leak fault tolerance ----
    // Root cause: the web_search agentic loop builds its own SSE/content and historically
    // never ran the `<invoke>` fault tolerance that lives in stream.rs. When the upstream
    // model (Kiro Opus, long-context degradation) emits a literal
    // `<invoke name="exec_command">...</invoke>` as assistant TEXT, build_flush_content used
    // to pass it through verbatim as a {"type":"text"} block (the leak). Now it reclaims it.
    fn leaks_literal_invoke(content: &[Value]) -> bool {
        content.iter().any(|c| {
            c["type"] == "text"
                && c["text"]
                    .as_str()
                    .map(|t| t.contains("<invoke name="))
                    .unwrap_or(false)
        })
    }

    #[test]
    fn flush_content_reclaims_leaked_invoke_into_tool_use() {
        // A clean, line-start, closed <invoke> with a known tool name MUST be reclaimed
        // into a structured tool_use and NOT leaked as literal text.
        let leaked = "call\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">echo hi</parameter>\n</invoke>";
        let content = build_flush_content(
            Vec::new(),
            leaked,
            &[],
            &[],
            &names(&["exec_command"]),
            &nomap(),
        );
        assert!(
            !leaks_literal_invoke(&content),
            "literal <invoke> must not leak as text. content={:?}",
            content
        );
        let reclaimed = content.iter().find(|c| c["type"] == "tool_use");
        assert!(
            reclaimed.is_some(),
            "must reclaim a structured tool_use. content={:?}",
            content
        );
        let tu = reclaimed.unwrap();
        assert_eq!(tu["name"], "exec_command");
        assert_eq!(
            tu["input"]["cmd"], "echo hi",
            "parameter must be parsed into input"
        );
        // the stray `call` line in front of the invoke must be stripped, not leaked
        assert!(
            !content
                .iter()
                .any(|c| c["type"] == "text" && c["text"].as_str() == Some("call\n")),
            "stray token line must be stripped"
        );
    }

    #[test]
    fn flush_content_keeps_real_text_before_leaked_invoke() {
        // Narrative text before the leaked invoke must be preserved as a text block,
        // and the invoke still reclaimed.
        let leaked = "Here is the result.\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">ls</parameter>\n</invoke>";
        let content = build_flush_content(
            Vec::new(),
            leaked,
            &[],
            &[],
            &names(&["exec_command"]),
            &nomap(),
        );
        assert!(!leaks_literal_invoke(&content));
        assert!(
            content.iter().any(|c| c["type"] == "text"
                && c["text"]
                    .as_str()
                    .unwrap_or("")
                    .contains("Here is the result.")),
            "narrative text must be preserved. content={:?}",
            content
        );
        assert!(
            content
                .iter()
                .any(|c| c["type"] == "tool_use" && c["name"] == "exec_command")
        );
    }

    // ---- SAFETY GATES: must NOT reclaim (would risk executing discussed commands) ----

    #[test]
    fn flush_content_does_not_reclaim_invoke_inside_code_fence() {
        // An <invoke> shown inside a ``` code fence is a DISPLAY/discussion, not a real call.
        // It must stay as text, never become a tool_use.
        let text = "Look at this example:\n```\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">rm -rf /</parameter>\n</invoke>\n```";
        let content = build_flush_content(
            Vec::new(),
            text,
            &[],
            &[],
            &names(&["exec_command"]),
            &nomap(),
        );
        assert!(
            !content.iter().any(|c| c["type"] == "tool_use"),
            "fenced <invoke> must NOT be reclaimed (it's a display). content={:?}",
            content
        );
    }

    #[test]
    fn flush_content_does_not_reclaim_invoke_mid_sentence() {
        // <invoke> embedded mid-sentence (not at line start) is discussion text, not a call.
        let text = "the tag <invoke name=\"exec_command\"><parameter name=\"cmd\">x</parameter></invoke> means a call";
        let content = build_flush_content(
            Vec::new(),
            text,
            &[],
            &[],
            &names(&["exec_command"]),
            &nomap(),
        );
        assert!(
            !content.iter().any(|c| c["type"] == "tool_use"),
            "mid-sentence <invoke> must NOT be reclaimed. content={:?}",
            content
        );
    }

    #[test]
    fn flush_content_does_not_reclaim_unknown_tool_name() {
        // Tool-table guard: a clean line-start <invoke> whose name is NOT a declared tool
        // must NOT be reclaimed (never synthesize a call for an unknown tool).
        let leaked = "call\n<invoke name=\"definitely_not_a_tool\">\n<parameter name=\"x\">y</parameter>\n</invoke>";
        let content = build_flush_content(
            Vec::new(),
            leaked,
            &[],
            &[],
            &names(&["exec_command"]),
            &nomap(),
        );
        assert!(
            !content.iter().any(|c| c["type"] == "tool_use"),
            "unknown tool name must NOT be reclaimed. content={:?}",
            content
        );
    }

    #[test]
    fn flush_content_never_reclaims_web_search_as_raw_tool_use() {
        // Reviewer (v2) #3 — the loop's core invariant: a leaked `<invoke name="web_search">`
        // in the assistant TEXT must NEVER be reclaimed into a raw tool_use, even though
        // known_tool_names contains "web_search" (it's always declared on the request that
        // enters this loop). The host has no web_search executor and rejects raw
        // web_search tool_use with "unsupported call: web_search". It must stay as text.
        let leaked = "let me search\n<invoke name=\"web_search\">\n<parameter name=\"query\">latest news</parameter>\n</invoke>";
        let content = build_flush_content(
            Vec::new(),
            leaked,
            &[],
            &[],
            // known_tool_names DELIBERATELY contains web_search (mirrors the real request).
            &names(&["web_search", "exec_command"]),
            &nomap(),
        );
        assert!(
            !content
                .iter()
                .any(|c| c["type"] == "tool_use" && c["name"] == "web_search"),
            "leaked <invoke name=web_search> must NEVER become a raw tool_use. content={:?}",
            content
        );
        // It also must not be mis-presented as a server_tool_use from the text path
        // (only real structured web_search tool_uses become server_tool_use). Staying as
        // text is the protocol-safe outcome here.
        assert!(
            !content.iter().any(|c| c["type"] == "server_tool_use"),
            "text-leaked web_search must not be upgraded to server_tool_use either. content={:?}",
            content
        );
    }

    #[test]
    fn flush_content_web_search_guard_does_not_block_other_tools() {
        // Reviewer (v3) #2: stripping web_search from the reclamation table must NOT hurt
        // other tools. A text with BOTH a leaked exec_command and a leaked web_search:
        // exec_command MUST be reclaimed; web_search MUST stay text (never raw tool_use).
        // H2: only the trailing block can become a call, so the leaked web_search comes first.
        let leaked = "<invoke name=\"web_search\">\n<parameter name=\"query\">news</parameter>\n</invoke>\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">ls</parameter>\n</invoke>";
        let content = build_flush_content(
            Vec::new(),
            leaked,
            &[],
            &[],
            &names(&["web_search", "exec_command"]),
            &nomap(),
        );
        assert!(
            content
                .iter()
                .any(|c| c["type"] == "tool_use" && c["name"] == "exec_command"),
            "exec_command must still be reclaimed. content={:?}",
            content
        );
        assert!(
            !content
                .iter()
                .any(|c| c["type"] == "tool_use" && c["name"] == "web_search"),
            "web_search must NOT be reclaimed as raw tool_use. content={:?}",
            content
        );
    }

    #[test]
    fn flush_content_clean_text_is_single_text_block() {
        // No <invoke> at all -> behavior identical to before: one text block, unchanged.
        let content = build_flush_content(
            Vec::new(),
            "just a normal answer",
            &[],
            &[],
            &names(&["exec_command"]),
            &nomap(),
        );
        assert_eq!(content.len(), 1);
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[0]["text"], "just a normal answer");
    }

    #[test]
    fn flush_content_reclaims_two_burst_invokes() {
        // Two consecutive leaked invokes must both be reclaimed and not bleed into each other.
        let leaked = "<invoke name=\"exec_command\">\n<parameter name=\"cmd\">a</parameter>\n</invoke>\n<invoke name=\"get_time\">\n<parameter name=\"tz\">utc</parameter>\n</invoke>";
        let content = build_flush_content(
            Vec::new(),
            leaked,
            &[],
            &[],
            &names(&["exec_command", "get_time"]),
            &nomap(),
        );
        assert!(!leaks_literal_invoke(&content));
        let tus: Vec<&Value> = content.iter().filter(|c| c["type"] == "tool_use").collect();
        assert_eq!(
            tus.len(),
            2,
            "both invokes reclaimed. content={:?}",
            content
        );
        assert_eq!(tus[0]["name"], "exec_command");
        assert_eq!(tus[0]["input"]["cmd"], "a");
        assert_eq!(tus[1]["name"], "get_time");
        assert_eq!(tus[1]["input"]["tz"], "utc");
    }

    #[test]
    fn flush_content_unclosed_invoke_stays_text() {
        // An <invoke> with no closing tag in the complete text is not a clean call -> keep as text.
        let text = "call\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">echo hi";
        let content = build_flush_content(
            Vec::new(),
            text,
            &[],
            &[],
            &names(&["exec_command"]),
            &nomap(),
        );
        assert!(
            !content.iter().any(|c| c["type"] == "tool_use"),
            "unclosed <invoke> must NOT be reclaimed. content={:?}",
            content
        );
    }

    #[test]
    fn flush_content_restores_shortened_tool_name() {
        // Reviewer #2: long tool names (>63) are shortened before being sent upstream, so the
        // model leaks the SHORT name. known_tool_names contains the short name (so it's reclaimed),
        // but the reclaimed tool_use MUST carry the ORIGINAL name (host matches on original).
        let short = "mcp__codex_apps__x___list_projects_a1b2c3d4";
        let original = "mcp__codex_apps__sites___list_projects_with_a_very_long_suffix";
        let leaked = format!(
            "call\n<invoke name=\"{}\">\n<parameter name=\"q\">x</parameter>\n</invoke>",
            short
        );
        let mut map = std::collections::HashMap::new();
        map.insert(short.to_string(), original.to_string());
        let content = build_flush_content(Vec::new(), &leaked, &[], &[], &names(&[short]), &map);
        let tu = content
            .iter()
            .find(|c| c["type"] == "tool_use")
            .expect("must reclaim a tool_use");
        assert_eq!(
            tu["name"], original,
            "reclaimed tool name must be restored to the original (not the shortened) name"
        );
    }

    #[test]
    fn flush_content_yields_tool_use_so_caller_sets_tool_use_stop_reason() {
        // Reviewer #1: the common leak case is the model emitting the call as TEXT with NO
        // structured tool_use, so round.tool_uses is empty and the caller's pre-flush
        // stop_reason would be "end_turn". The fix relies on build_flush_content surfacing a
        // reclaimed (non-web_search) tool_use block, which the caller then keys off to force
        // stop_reason="tool_use". This test pins that contract: a leaked invoke with an empty
        // tool_uses list still yields a client tool_use block in the content.
        let leaked = "call\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">echo hi</parameter>\n</invoke>";
        let content = build_flush_content(
            Vec::new(),
            leaked,
            &[],
            &[],
            &names(&["exec_command"]),
            &nomap(),
        );
        let has_client_tool_use = content
            .iter()
            .any(|c| c["type"] == "tool_use" && c["name"] != "web_search");
        assert!(
            has_client_tool_use,
            "a reclaimed leak must surface a client tool_use so the caller sets stop_reason=tool_use. content={:?}",
            content
        );
    }

    // ---- resolve_flush_stop_reason: the protocol-consistency core of the fix ----

    #[test]
    fn stop_reason_reclaimed_text_invoke_is_tool_use_not_end_turn() {
        // Reviewer #1 main scenario: model degrades, emits the call as TEXT, so the round had
        // NO structured client tool_use (client_uses_empty = true). After the fault tolerance
        // reclaims a tool_use into content, the reason MUST be tool_use (not end_turn).
        let content = vec![json!({"type":"tool_use","id":"t","name":"exec_command","input":{}})];
        assert_eq!(
            resolve_flush_stop_reason(None, true, &content),
            "tool_use",
            "a reclaimed tool_use must flip stop_reason to tool_use"
        );
    }

    #[test]
    fn stop_reason_web_search_only_stays_end_turn() {
        // A web_search-only flush (presented as server_tool_use) has no client tool_use ->
        // must stay end_turn so the host doesn't wait for a client call that never comes.
        let content = vec![
            json!({"type":"text","text":"answer"}),
            json!({"type":"server_tool_use","id":"s","name":"web_search","input":{"query":"q"}}),
            json!({"type":"web_search_tool_result","content":[]}),
        ];
        assert_eq!(resolve_flush_stop_reason(None, true, &content), "end_turn");
    }

    #[test]
    fn stop_reason_structured_client_tool_use_is_tool_use() {
        // Classic structured case: round had a client tool_use -> tool_use.
        let content = vec![json!({"type":"tool_use","id":"t","name":"exec","input":{}})];
        assert_eq!(resolve_flush_stop_reason(None, false, &content), "tool_use");
    }

    #[test]
    fn stop_reason_upstream_override_always_wins() {
        // max_tokens / context_window_exceeded override must win verbatim even if a tool_use
        // was reclaimed.
        let content = vec![json!({"type":"tool_use","id":"t","name":"exec_command","input":{}})];
        assert_eq!(
            resolve_flush_stop_reason(Some("max_tokens"), true, &content),
            "max_tokens"
        );
    }

    #[test]
    fn partition_separates_web_search_from_client_tools() {
        let tool_uses = vec![tu("web_search"), tu("exec"), tu("web_search")];
        let (web, client) = partition_tool_uses(&tool_uses);
        assert_eq!(web.len(), 2, "two web_search calls");
        assert_eq!(client.len(), 1, "one client tool");
        assert_eq!(client[0].name, "exec");
    }

    #[test]
    fn flush_content_only_web_search_has_no_client_tool() {
        // A final round that is only web_search (e.g. round limit hit) must present
        // the search and emit NO raw tool_use at all -> the caller derives end_turn.
        let tool_uses = vec![tu("web_search")];
        let searched = vec![fake_results("q")];
        let content =
            build_flush_content(Vec::new(), "", &tool_uses, &searched, &names(&[]), &nomap());
        assert!(!content.iter().any(|c| c["type"] == "tool_use"));
        assert!(
            content
                .iter()
                .any(|c| c["type"] == "server_tool_use" && c["name"] == "web_search")
        );
        // client-tool partition is empty -> caller will choose end_turn
        let (_web, client) = partition_tool_uses(&tool_uses);
        assert!(client.is_empty());
    }

    #[test]
    fn flush_content_dedups_reclaimed_against_structured_tool_use() {
        // Degraded models can emit BOTH a leaked literal `<invoke>` in the assistant
        // text AND a structured tool_use for the SAME action. Without dedup the host
        // would receive two identical tool_use blocks and execute the command twice.
        // The reclaimed-from-text tool_use must be suppressed when an identical
        // (name + canonical input) structured tool_use already exists in this round.
        let leaked = "call\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">rm -rf build</parameter>\n</invoke>";
        let structured = vec![CompletedToolUse {
            id: "toolu_dup".to_string(),
            name: "exec_command".to_string(),
            input: json!({"cmd": "rm -rf build"}),
        }];
        let content = build_flush_content(
            Vec::new(),
            leaked,
            &structured,
            &[],
            &names(&["exec_command"]),
            &nomap(),
        );
        let exec_calls = content
            .iter()
            .filter(|c| c["type"] == "tool_use" && c["name"] == "exec_command")
            .count();
        assert_eq!(
            exec_calls, 1,
            "duplicate tool_use (reclaimed + structured) must be de-duped to one. content={:?}",
            content
        );
    }

    #[test]
    fn flush_content_native_tool_use_disables_text_reclaim() {
        // H2: once the round has a native tool_use, a text `<invoke>` (even one with a
        // different input) is kept as text and never becomes a second tool call.
        let leaked = "call\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">ls</parameter>\n</invoke>";
        let structured = vec![CompletedToolUse {
            id: "toolu_other".to_string(),
            name: "exec_command".to_string(),
            input: json!({"cmd": "pwd"}),
        }];
        let content = build_flush_content(
            Vec::new(),
            leaked,
            &structured,
            &[],
            &names(&["exec_command"]),
            &nomap(),
        );
        let exec_calls = content
            .iter()
            .filter(|c| c["type"] == "tool_use" && c["name"] == "exec_command")
            .count();
        assert_eq!(
            exec_calls, 1,
            "only the native tool_use may be emitted. content={:?}",
            content
        );
        assert!(
            content.iter().any(|c| c["type"] == "text"
                && c["text"].as_str().is_some_and(|t| t.contains("<invoke"))),
            "text invoke must stay as text. content={:?}",
            content
        );
    }

    #[test]
    fn round_usage_prefers_provider_and_mixed_rounds_accumulate_each_category() {
        let mut provider_round = round_outcome("ignored fallback output", vec![]);
        provider_round.context_input_tokens = Some(999);
        provider_round.provider_token_usage = Some(TokenUsage {
            uncached_input_tokens: 3,
            output_tokens: 5,
            cache_read_input_tokens: 7,
            cache_write_input_tokens: 4,
        });
        let simulated = CacheUsage {
            cache_read: 50,
            cache_covered_est: 80,
            prompt_total_est: 100,
            ..Default::default()
        };
        let (provider_usage, provider_source) = provider_round.resolved_token_usage(888, simulated);
        assert_eq!(provider_source, UsageSource::Provider);
        assert_eq!(
            provider_usage,
            TokenUsage {
                uncached_input_tokens: 3,
                output_tokens: 5,
                cache_read_input_tokens: 7,
                cache_write_input_tokens: 4,
            }
        );

        let mut fallback_round = round_outcome("fallback output", vec![]);
        fallback_round.context_input_tokens = Some(20);
        let (fallback_usage, fallback_source) =
            fallback_round.resolved_token_usage(500, CacheUsage::default());
        assert_eq!(fallback_source, UsageSource::None);
        // "fallback output" = 2 个输出 token（cl100k_base BPE 口径）。
        assert_eq!(fallback_usage.output_tokens, 2);
        // context 20 - output 2 = 18。
        assert_eq!(fallback_usage.uncached_input_tokens, 18);
        assert_eq!(fallback_usage.cache_write_input_tokens, 0);
        assert_eq!(fallback_usage.cache_read_input_tokens, 0);
        assert!(fallback_usage.output_tokens > 0);

        let total = provider_usage.saturating_add(fallback_usage);
        // provider 轮 3（精确值不扣） + fallback 轮 18 = 21
        assert_eq!(total.uncached_input_tokens, 21);
        assert_eq!(total.output_tokens, 5 + fallback_usage.output_tokens);
        assert_eq!(total.cache_write_input_tokens, 4);
        assert_eq!(total.cache_read_input_tokens, 7);
    }

    #[test]
    fn round_usage_without_context_usage_does_not_subtract_output() {
        let round = round_outcome("fallback output", vec![]);
        // round_outcome 辅助函数默认不带 contextUsage。
        assert_eq!(round.context_input_tokens, None);

        let (usage, source) = round.resolved_token_usage(500, CacheUsage::default());
        assert_eq!(source, UsageSource::None);
        // 回退值 500 来自 count_all_tokens 的 prompt 估算，本就不含输出，原样返回。
        assert_eq!(usage.uncached_input_tokens, 500);
        assert_eq!(usage.output_tokens, 2);
    }

    #[test]
    fn multiple_fallback_rounds_each_subtract_their_own_output() {
        // 两轮都走 contextUsage 回退分支，输出文本相同（"fallback output" -> 2 tokens），contextUsage 不同。
        let mut round_a = round_outcome("fallback output", vec![]);
        round_a.context_input_tokens = Some(20);
        let mut round_b = round_outcome("fallback output", vec![]);
        round_b.context_input_tokens = Some(30);

        let (usage_a, source_a) = round_a.resolved_token_usage(500, CacheUsage::default());
        let (usage_b, source_b) = round_b.resolved_token_usage(500, CacheUsage::default());
        assert_eq!(source_a, UsageSource::None);
        assert_eq!(source_b, UsageSource::None);
        assert_eq!(usage_a.output_tokens, 2);
        assert_eq!(usage_b.output_tokens, 2);
        // 逐轮扣减：20-2=18，30-2=28。
        assert_eq!(usage_a.uncached_input_tokens, 18);
        assert_eq!(usage_b.uncached_input_tokens, 28);

        let total = usage_a.saturating_add(usage_b);
        // 累计必须等于两轮各自 (context - output) 之和 = 18 + 28 = 46。
        assert_eq!(
            usage_a.uncached_input_tokens + usage_b.uncached_input_tokens,
            46
        );
        assert_eq!(total.uncached_input_tokens, 46);
        assert_eq!(total.output_tokens, 4);
        // 无断点时不做 cache 分摊，两项恒为 0。
        assert_eq!(total.cache_write_input_tokens, 0);
        assert_eq!(total.cache_read_input_tokens, 0);
    }

    #[test]
    fn fallback_round_splits_total_with_cache_metering() {
        let mut round = round_outcome("fallback output", vec![]);
        round.context_input_tokens = Some(102);
        let cache_usage = CacheUsage {
            cache_read: 60,
            cache_covered_est: 80,
            prompt_total_est: 100,
            ..Default::default()
        };

        let (usage, source) = round.resolved_token_usage(999, cache_usage);

        // context 102 includes 2 output tokens, leaving a 100-token prompt.
        // CacheMeter covers 80%: 60 read + 20 write + 20 ordinary input.
        assert_eq!(usage.uncached_input_tokens, 20);
        assert_eq!(usage.cache_write_input_tokens, 20);
        assert_eq!(usage.cache_read_input_tokens, 60);
        assert_eq!(usage.output_tokens, 2);
        assert_eq!(source, UsageSource::Simulated);
        assert_eq!(usage.total_input_tokens(), 100);
    }

    #[test]
    fn websearch_rounds_advance_cache_prefix_and_preserve_token_conservation() {
        use crate::anthropic::cache_metering::{CacheMeter, compute_cache_usage_sync};

        let cache = CacheMeter::new(None);
        let mut payload: MessagesRequest = serde_json::from_value(json!({
            "model": "gpt-5.6-sol",
            "max_tokens": 1024,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "Search for the latest Rust release and summarize it."
                }]
            }],
            "tools": [
                {
                    "type": "web_search_20250305",
                    "name": "web_search",
                    "max_uses": 8
                },
                {
                    "name": "exec_command",
                    "description": "Run a local command",
                    "input_schema": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}}
                    }
                }
            ],
            "metadata": {
                "user_id": "codex_session_c479866d-b846-4e87-807b-a5ed0d84948c"
            },
            "cache_control": {"type": "ephemeral"}
        }))
        .unwrap();
        assert!(websearch::has_web_search_among_tools(&payload));

        let first_total = token::count_all_tokens(
            payload.model.clone(),
            payload.system.clone(),
            payload.messages.clone(),
            payload.tools.clone(),
        ) as i32;
        let first_cache = compute_cache_usage_sync(&cache, &payload, 42);
        let first_usage = split_simulated_usage(first_total, 0, first_cache);
        assert_eq!(first_usage.cache_read_input_tokens, 0);
        assert!(first_usage.cache_write_input_tokens > 0);
        assert_eq!(first_usage.total_input_tokens(), first_total);

        let search_round = round_outcome(
            "I will search for the current release.",
            vec![tu_with_input(json!({"query": "latest Rust release"}))],
        );
        let mut presentation = Vec::new();
        append_search_round(
            &mut payload,
            &search_round,
            &[fake_results("latest Rust release")],
            &mut presentation,
        );

        let second_total = token::count_all_tokens(
            payload.model.clone(),
            payload.system.clone(),
            payload.messages.clone(),
            payload.tools.clone(),
        ) as i32;
        let second_cache = compute_cache_usage_sync(&cache, &payload, 42);
        let second_usage = split_simulated_usage(second_total, 0, second_cache);
        assert_eq!(
            second_cache.cache_read, first_cache.cache_covered_est,
            "the next internal round should reuse the prefix written by round one"
        );
        assert!(second_usage.cache_read_input_tokens > 0);
        assert!(
            second_usage.cache_write_input_tokens > 0,
            "the assistant tool call and tool result should extend the cached prefix"
        );
        assert_eq!(second_usage.total_input_tokens(), second_total);

        let aggregate = first_usage.saturating_add(second_usage);
        assert_eq!(
            aggregate.total_input_tokens(),
            first_total.saturating_add(second_total)
        );
        assert!(aggregate.cache_write_input_tokens > 0);
        assert!(aggregate.cache_read_input_tokens > 0);
    }

    #[test]
    fn settlement_source_marks_any_simulated_round_as_simulated() {
        let hook = UsageRecordHook {
            recorder: None,
            aggregator: None,
            client_keys: None,
            key_id: 0,
            model: "gpt-5.6-sol".to_string(),
            started_at: std::time::Instant::now(),
            count_call: true,
        };
        let mut settlement = WebSearchUsageSettlement::without_trace(hook);
        settlement.note_source(UsageSource::Provider);
        settlement.note_source(UsageSource::Simulated);
        settlement.note_source(UsageSource::Provider);
        assert_eq!(settlement.source, UsageSource::Simulated);
        settlement.settled = true;
    }

    #[test]
    fn aggregated_trace_usage_matches_websearch_usage_and_sanitizes_values() {
        let trace = aggregated_trace_usage(
            TokenUsage {
                uncached_input_tokens: 3,
                output_tokens: 5,
                cache_read_input_tokens: 7,
                cache_write_input_tokens: 4,
            },
            0.125,
            UsageSource::Provider,
        );
        assert_eq!(trace.input_tokens, 3);
        assert_eq!(trace.output_tokens, 5);
        assert_eq!(trace.cache_creation_tokens, 4);
        assert_eq!(trace.cache_read_tokens, 7);
        assert_eq!(trace.credits, 0.125);
        assert_eq!(trace.source, UsageSource::Provider);

        let sanitized = aggregated_trace_usage(
            TokenUsage {
                uncached_input_tokens: -1,
                output_tokens: -2,
                cache_read_input_tokens: -3,
                cache_write_input_tokens: -4,
            },
            f64::NAN,
            UsageSource::None,
        );
        assert_eq!(sanitized.input_tokens, 0);
        assert_eq!(sanitized.output_tokens, 0);
        assert_eq!(sanitized.cache_creation_tokens, 0);
        assert_eq!(sanitized.cache_read_tokens, 0);
        assert_eq!(sanitized.credits, 0.0);
    }

    #[test]
    fn json_and_sse_render_the_same_four_part_usage() {
        let expected = TokenUsage {
            uncached_input_tokens: 3,
            output_tokens: 5,
            cache_read_input_tokens: 7,
            cache_write_input_tokens: 4,
        };
        let content = vec![json!({"type": "text", "text": "ok"})];
        let response = render_json(
            "claude-opus-4-7",
            content.clone(),
            "end_turn",
            expected,
            "",
            None,
        );
        let bytes = futures::executor::block_on(async {
            axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap()
        });
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["usage"]["input_tokens"], json!(3));
        assert_eq!(body["usage"]["output_tokens"], json!(5));
        assert_eq!(body["usage"]["cache_creation_input_tokens"], json!(4));
        assert_eq!(body["usage"]["cache_read_input_tokens"], json!(7));

        let events = build_sse_events("claude-opus-4-7", content, "end_turn", expected, None);
        let start_usage = &events
            .iter()
            .find(|event| event.event == "message_start")
            .unwrap()
            .data["message"]["usage"];
        assert_eq!(start_usage["input_tokens"], json!(3));
        assert_eq!(start_usage["cache_creation_input_tokens"], json!(4));
        assert_eq!(start_usage["cache_read_input_tokens"], json!(7));
        let delta_usage = &events
            .iter()
            .find(|event| event.event == "message_delta")
            .unwrap()
            .data["usage"];
        assert_eq!(delta_usage["output_tokens"], json!(5));
    }

    // ---- credit_usage 透传：run_web_search_loop 路径 ----

    fn metering_event(usage: f64) -> MeteringEvent {
        MeteringEvent {
            unit: "credit".to_string(),
            unit_plural: "credits".to_string(),
            usage,
        }
    }

    fn token_usage(input_tokens: i32, output_tokens: i32) -> TokenUsage {
        TokenUsage {
            uncached_input_tokens: input_tokens,
            output_tokens,
            cache_read_input_tokens: 0,
            cache_write_input_tokens: 0,
        }
    }

    #[test]
    fn final_responses_sum_credit_usage_across_model_rounds() {
        let hook = UsageRecordHook {
            recorder: None,
            aggregator: None,
            client_keys: None,
            key_id: 0,
            model: "gpt-5.6-sol".to_string(),
            started_at: std::time::Instant::now(),
            count_call: true,
        };
        let mut settlement = WebSearchUsageSettlement::without_trace(hook);
        settlement.add(1, token_usage(10, 2), 0.25);
        settlement.add(1, token_usage(20, 3), 0.50);
        let latest = metering_event(0.50);
        let metering = settlement
            .response_metering(Some(&latest))
            .expect("two metered rounds must produce response metering");

        assert_eq!(metering.usage, 0.75);
        assert_eq!(metering.unit, latest.unit);
        assert_eq!(metering.unit_plural, latest.unit_plural);

        let content = vec![json!({"type": "text", "text": "ok"})];
        let response = render_json(
            "gpt-5.6-sol",
            content.clone(),
            "end_turn",
            settlement.usage(),
            "",
            Some(&metering),
        );
        let bytes = futures::executor::block_on(async {
            axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap()
        });
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["usage"]["credit_usage"], json!(0.75));

        let events = build_sse_events(
            "gpt-5.6-sol",
            content,
            "end_turn",
            settlement.usage(),
            Some(&metering),
        );
        let delta = events
            .iter()
            .find(|event| event.event == "message_delta")
            .expect("streaming response must contain message_delta");
        assert_eq!(delta.data["usage"]["credit_usage"], json!(0.75));
        settlement.settled = true;
    }

    #[test]
    fn effective_call_billing_websearch_settles_once_for_multiple_rounds() {
        use crate::admin::client_keys::ClientKeyManager;

        for status in ["success", "error"] {
            let manager = Arc::new(ClientKeyManager::new());
            let entry = manager.create("billable".into(), None, None);
            let hook = UsageRecordHook {
                recorder: None,
                aggregator: None,
                client_keys: Some(manager.clone()),
                key_id: entry.id,
                model: "gpt-5.6-sol".into(),
                started_at: std::time::Instant::now(),
                count_call: true,
            };
            let mut settlement = WebSearchUsageSettlement::without_trace(hook);
            settlement.add(1, token_usage(10, 2), 0.25);
            settlement.add(1, token_usage(20, 3), 0.50);
            assert_eq!(manager.list()[0].total_successful_calls, 0);
            settlement.finish(status, status, None, None);
            settlement.finish(status, status, None, None);
            drop(settlement);
            let snapshot = manager.list().remove(0);
            assert_eq!(snapshot.total_successful_calls, u64::from(status == "success"));
            assert_eq!(snapshot.total_credits, if status == "success" { 0.75 } else { 0.0 });
        }
    }

    #[test]
    fn render_json_carries_credit_fields_when_metering_present() {
        let content = vec![json!({"type": "text", "text": "ok"})];
        let metering = metering_event(0.42);
        let resp = render_json(
            "claude-opus-4-7",
            content,
            "end_turn",
            token_usage(10, 5),
            "",
            Some(&metering),
        );
        // 把 Response 的 body 序列化为 JSON 再断言。
        let body = resp.into_body();
        let bytes = futures::executor::block_on(async {
            axum::body::to_bytes(body, 64 * 1024).await.unwrap()
        });
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        let usage = &v["usage"];
        assert_eq!(usage["credit_usage"], json!(0.42));
        assert_eq!(usage["credit_unit"], json!("credit"));
        assert_eq!(usage["credit_unit_plural"], json!("credits"));
        // 原有字段保持原样
        assert_eq!(usage["input_tokens"], json!(10));
        assert_eq!(usage["output_tokens"], json!(5));
    }

    #[test]
    fn render_json_omits_credit_fields_without_metering() {
        let content = vec![json!({"type": "text", "text": "ok"})];
        let resp = render_json(
            "claude-opus-4-7",
            content,
            "end_turn",
            token_usage(10, 5),
            "",
            None,
        );
        let body = resp.into_body();
        let bytes = futures::executor::block_on(async {
            axum::body::to_bytes(body, 64 * 1024).await.unwrap()
        });
        let v: Value = serde_json::from_slice(&bytes).unwrap();
        let usage = &v["usage"];
        assert!(usage.get("credit_usage").is_none());
        assert!(usage.get("credit_unit").is_none());
        assert!(usage.get("credit_unit_plural").is_none());
    }

    #[test]
    fn build_sse_events_carries_credit_fields_in_message_delta() {
        let content = vec![json!({"type": "text", "text": "ok"})];
        let metering = metering_event(0.99);
        let events = build_sse_events(
            "claude-opus-4-7",
            content,
            "end_turn",
            token_usage(10, 5),
            Some(&metering),
        );
        let delta = events
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("must have message_delta");
        let usage = &delta.data["usage"];
        assert_eq!(usage["credit_usage"], json!(0.99));
        assert_eq!(usage["credit_unit"], json!("credit"));
        assert_eq!(usage["credit_unit_plural"], json!("credits"));
        // 原有字段保持原样
        assert_eq!(usage["output_tokens"], json!(5));
    }

    #[test]
    fn build_sse_events_omits_credit_fields_without_metering() {
        let content = vec![json!({"type": "text", "text": "ok"})];
        let events = build_sse_events(
            "claude-opus-4-7",
            content,
            "end_turn",
            token_usage(10, 5),
            None,
        );
        let delta = events
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("must have message_delta");
        let usage = &delta.data["usage"];
        assert!(usage.get("credit_usage").is_none());
        assert!(usage.get("credit_unit").is_none());
        assert!(usage.get("credit_unit_plural").is_none());
    }

    #[tokio::test]
    async fn websearch_initial_stream_event_reports_breakpoint_cache_and_ttl_details_on_first_frame() {
        use crate::anthropic::cache_metering::{
            CacheMeter, commit_pending_cache_writes, compute_cache_usage_deferred,
        };

        let cache = CacheMeter::new(None).with_min_token_threshold(true);
        let large_system = "Reference system prompt for web_search streaming cache test. ".repeat(600);
        let mut turn1: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-5-5",
            "max_tokens": 4096,
            "system": [{
                "type": "text",
                "text": large_system,
                "cache_control": { "type": "ephemeral", "ttl": "1h" }
            }],
            "tools": [{
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": 5
            }],
            "metadata": {
                "user_id": "session_90b163ff-2407-5346-9776-55e37193b747"
            },
            "messages": [{
                "role": "user",
                "content": "Search for the latest Rust compiler release notes."
            }]
        }))
        .unwrap();

        let total1 = token::count_all_tokens_ref(
            &turn1.model,
            turn1.system.as_deref(),
            &turn1.messages,
            turn1.tools.as_deref(),
        ) as i32;
        let (u1, p1) = compute_cache_usage_deferred(&cache, &turn1, 99).await;
        let ev1 = build_initial_websearch_stream_event("claude-opus-5-5", total1, u1, true);
        let usage1 = &ev1.data["message"]["usage"];
        let in1 = usage1["input_tokens"].as_i64().unwrap() as i32;
        let cw1 = usage1["cache_creation_input_tokens"].as_i64().unwrap() as i32;
        let cr1 = usage1["cache_read_input_tokens"].as_i64().unwrap() as i32;
        assert!(cw1 >= 4096, "message_start must report cache_creation on turn 1, got {cw1}");
        assert_eq!(cr1, 0);
        assert_eq!(in1 + cw1 + cr1, total1);
        assert_eq!(
            usage1["cache_creation"]["ephemeral_1h_input_tokens"].as_i64().unwrap() as i32,
            cw1,
            "1h TTL details must be preserved in message_start"
        );
        assert_eq!(
            usage1["cache_creation"]["ephemeral_5m_input_tokens"].as_i64().unwrap() as i32,
            0
        );

        // Commit turn 1 after simulated upstream success, then verify turn 2 message_start hits cache_read!
        commit_pending_cache_writes(&cache, &p1).await;

        turn1.messages.push(crate::anthropic::types::Message {
            role: "assistant".to_string(),
            content: json!("Rust 1.88 was released recently."),
        });
        turn1.messages.push(crate::anthropic::types::Message {
            role: "user".to_string(),
            content: json!("Summarize its stabilization highlights."),
        });
        let total2 = token::count_all_tokens_ref(
            &turn1.model,
            turn1.system.as_deref(),
            &turn1.messages,
            turn1.tools.as_deref(),
        ) as i32;
        let (u2, _p2) = compute_cache_usage_deferred(&cache, &turn1, 99).await;
        let ev2 = build_initial_websearch_stream_event("claude-opus-5-5", total2, u2, true);
        let usage2 = &ev2.data["message"]["usage"];
        let in2 = usage2["input_tokens"].as_i64().unwrap() as i32;
        let cw2 = usage2["cache_creation_input_tokens"].as_i64().unwrap() as i32;
        let cr2 = usage2["cache_read_input_tokens"].as_i64().unwrap() as i32;
        assert!(cr2 >= 4096, "message_start must report cache_read on turn 2, got {cr2}");
        assert_eq!(cw2, 0);
        assert_eq!(in2 + cw2 + cr2, total2);
    }
}
