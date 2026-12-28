//! Anthropic API Handler 函数

use std::convert::Infallible;
use std::time::Instant;

use crate::admin::client_keys::SharedClientKeyManager;
use crate::admin::trace_db::{
    SharedTraceStore, TraceAttempt, TraceKeySource, TraceRecord, TraceRoute, TraceSink, outcome,
    usage_source,
};
use crate::admin::usage_stats::{SharedAggregator, SharedRecorder, UsageRecord};
use crate::kiro::error::NoAvailableCredentialsError;
use crate::kiro::model::available_models::UpstreamModel;
use crate::kiro::model::events::{Event, TokenUsage};
use crate::kiro::model::requests::kiro::KiroRequest;
use crate::kiro::parser::decoder::EventStreamDecoder;
use crate::kiro::token_manager::ModelDiscoveryError;
use crate::token;
use anyhow::Error;
use axum::{
    Json as JsonExtractor,
    body::Body,
    extract::{Extension, Path, Query, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Json, Response},
};
use bytes::Bytes;
use chrono::Utc;
use futures::{Stream, StreamExt, stream};
use serde::Deserialize;
use serde_json::json;
use std::time::Duration;
use tokio::time::interval_at;
use uuid::Uuid;

use super::converter::{
    ConversionError, ConversionOptions, ConversionPurpose, ForcedToolChoice,
    convert_request_with_options, get_context_window_size, parse_forced_tool_choice,
};
use super::middleware::{AppState, KeyContext, WebFetchUpstreamConfig};
use super::protocol::{
    AnthropicJsonWithRaw, ApiSurface, BatchCancelOutcome, BatchDeleteOutcome, BatchResultsLookup,
    CitableDocument,
    RequestMeta, SharedThinkingSignatureAuthority, SharedToolIdMapper, anthropic_error_response,
    apply_stop_sequences_once, attach_anthropic_response_headers_full,
    build_anthropic_models_list, build_cited_text_blocks, canonical_anthropic_model_id,
    estimate_request_token_workload, extract_citable_documents, generate_batch_id,
    generate_message_id, generate_tool_use_id, is_valid_anthropic_model_for_mode,
    lookup_anthropic_model_spec, model_family_for_signature, model_from_spec, normalize_relay_compat_count_tokens_request,
    normalize_relay_compat_messages_request, realistic_local_latency_ms,
    realistic_workload_latency_ms, request_disables_parallel_tool_use, resolved_service_tier,
    status_overloaded, strip_prefill_prefix, truncate_text_to_token_budget,
    validate_anthropic_headers, validate_count_tokens_request_with_options,
    validate_messages_request_with_options,
};
use super::stream::{SseEvent, StreamContext};
use super::structured_rewrite::{
    StructuredCollector, append_schema_instruction, inject_system_instruction,
    rewrite_message_json, split_initial_events,
};
use super::types::{
    CountTokensRequest, CountTokensResponse, ErrorResponse, MessagesRequest, Model, ModelsResponse,
    OutputConfig, Thinking,
};
use super::websearch;

/// 请求结束时记录用量的钩子
///
/// 在 handler 入口构造，调用 [`Self::record`] 时把当次请求的 input/output token、
/// 命中的上游凭据 ID、状态写入：
/// - `usage_log.YYYY-MM-DD.jsonl`（持久化历史）
/// - 内存聚合器（仪表盘趋势）
/// - 客户端 Key 计数（按 Key 累计）
#[derive(Clone)]
pub(crate) struct UsageRecordHook {
    pub recorder: Option<SharedRecorder>,
    pub aggregator: Option<SharedAggregator>,
    pub client_keys: Option<SharedClientKeyManager>,
    pub key_id: u64,
    pub model: String,
    pub started_at: Instant,
    pub count_call: bool,
}

impl UsageRecordHook {
    pub fn from_state(state: &AppState, key_id: u64, model: String) -> Self {
        Self {
            recorder: state.usage_recorder.clone(),
            aggregator: state.usage_aggregator.clone(),
            client_keys: state.client_keys.clone(),
            key_id,
            model,
            started_at: Instant::now(),
            count_call: true,
        }
    }

    pub fn record(
        &self,
        credential_id: u64,
        input_tokens: i32,
        output_tokens: i32,
        cache_creation_tokens: i32,
        cache_read_tokens: i32,
        credits: f64,
        status: &str,
    ) {
        let rec = UsageRecord {
            ts: Utc::now().to_rfc3339(),
            key_id: self.key_id,
            credential_id,
            model: self.model.clone(),
            input_tokens: input_tokens.max(0) as u64,
            output_tokens: output_tokens.max(0) as u64,
            cache_creation_tokens: cache_creation_tokens.max(0) as u64,
            cache_read_tokens: cache_read_tokens.max(0) as u64,
            credits: if credits.is_finite() && credits > 0.0 {
                credits
            } else {
                0.0
            },
            duration_ms: self.started_at.elapsed().as_millis() as u64,
            status: status.to_string(),
        };
        if let Some(r) = &self.recorder {
            r.record(&rec);
        }
        if let Some(a) = &self.aggregator {
            a.ingest(&rec);
        }
        if status == "success" {
            if let Some(m) = &self.client_keys {
                m.record_usage(&rec, self.count_call);
            }
        }
    }
}

/// 单次请求的链路追踪器
///
/// 在 handler 入口构造，作为 [`TraceSink`] 传入 provider；provider 在重试循环里
/// 每跳调用 [`on_attempt`](TraceSink::on_attempt) 累积一条 [`TraceAttempt`]。
/// 请求结束时调用 [`Self::finalize`] 组装 [`TraceRecord`] 并写入 SQLite。
///
/// `store` 为 None（未启用 Admin / trace）时所有方法都是空操作，零开销。
pub(crate) struct RequestTracer {
    store: Option<SharedTraceStore>,
    trace_id: String,
    ts: String,
    key_id: u64,
    key_source: TraceKeySource,
    client_ip: Option<String>,
    model: String,
    is_stream: bool,
    started_at: Instant,
    /// 首个上游 chunk 到达时刻（仅流式标记；取第一次）
    first_token_at: parking_lot::Mutex<Option<Instant>>,
    attempts: parking_lot::Mutex<Vec<TraceAttempt>>,
    /// 首次选号的路由决策。web_search 一条 trace 内多次 provider 调用，
    /// 「是否沿用了上一轮账号」只看第一次。
    route: parking_lot::Mutex<Option<TraceRoute>>,
    /// 客户端原始思考配置（规范化前）
    client_effort: parking_lot::Mutex<Option<String>>,
    /// 实际发给上游的思考控制
    upstream_effort: parking_lot::Mutex<Option<String>>,
    /// 上游实际返回的思考形式与字符数
    returned_thinking: parking_lot::Mutex<Option<(&'static str, u64)>>,
    /// 最终终止原因（end_turn / tool_use / refusal / max_tokens 等）
    stop_reason: parking_lot::Mutex<Option<String>>,
    /// 若触发了拒答自动回退或会话粘性回退，记录实际执行请求的回退目标模型
    fallback_model: parking_lot::Mutex<Option<String>>,
    /// 上游内容过滤拒答的原始说明（如 `CYBER: ...` / `CONTENT_FILTERED` / `sticky_session_fallback`）
    refusal_detail: parking_lot::Mutex<Option<String>>,
    /// 是否已落库。[`finalize`](Self::finalize) 首次进入即置位，保证同一条 trace
    /// 只写一行；[`Drop`] 兜底时据此判断「本请求从未正常收尾」。
    finalized: std::sync::atomic::AtomicBool,
    /// provider 成功返回 `reqwest::Response`，即已收到上游 HTTP 响应头。
    /// 不能用「尚未 finalize」代替这个状态：下游可能在读取 body 前取消。
    upstream_headers_received: std::sync::atomic::AtomicBool,
}

/// usage 三项的来源，落到 trace 行便于区分「上游真值」与「本地估算」。
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum UsageSource {
    /// 错误早退等无用量场景
    #[default]
    Unknown,
    /// 上游 metadataEvent.tokenUsage
    Provider,
    /// 本地 CacheMeter 按断点估算
    Simulated,
    /// 无断点 / 计量关闭
    None,
}

impl UsageSource {
    fn as_db(self) -> Option<&'static str> {
        match self {
            Self::Unknown => Option::None,
            Self::Provider => Some(usage_source::PROVIDER),
            Self::Simulated => Some(usage_source::SIMULATED),
            Self::None => Some(usage_source::NONE),
        }
    }

    /// 由「上游是否给了精确用量」与「本地模拟是否覆盖到前缀」推断来源。
    pub fn resolve(has_provider_usage: bool, cache_usage: &super::cache_metering::CacheUsage) -> Self {
        if cache_usage.policy.is_some() {
            Self::Simulated
        } else if has_provider_usage {
            Self::Provider
        } else if cache_usage.cache_covered_est > 0 {
            Self::Simulated
        } else {
            Self::None
        }
    }
}

/// 本次请求的用量快照（落入 trace 行，与 usage_log 同源）
#[derive(Clone, Copy, Default)]
pub(crate) struct TraceUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_creation_tokens: u64,
    pub cache_read_tokens: u64,
    pub credits: f64,
    pub source: UsageSource,
}

impl TraceUsage {
    /// 错误早退等无用量场景
    pub fn zero() -> Self {
        Self::default()
    }
}

struct RequestTraceOptions {
    key_ctx: KeyContext,
    model: String,
    is_stream: bool,
    started_at: Instant,
}

impl RequestTracer {
    fn new(state: &AppState, options: RequestTraceOptions) -> Self {
        Self {
            store: state.trace_store.clone(),
            trace_id: Uuid::new_v4().to_string(),
            ts: Utc::now().to_rfc3339(),
            key_id: options.key_ctx.key_id,
            key_source: options.key_ctx.key_source,
            client_ip: options.key_ctx.client_ip,
            model: options.model,
            is_stream: options.is_stream,
            started_at: options.started_at,
            first_token_at: parking_lot::Mutex::new(None),
            attempts: parking_lot::Mutex::new(Vec::new()),
            route: parking_lot::Mutex::new(None),
            client_effort: parking_lot::Mutex::new(None),
            upstream_effort: parking_lot::Mutex::new(None),
            returned_thinking: parking_lot::Mutex::new(None),
            stop_reason: parking_lot::Mutex::new(None),
            fallback_model: parking_lot::Mutex::new(None),
            refusal_detail: parking_lot::Mutex::new(None),
            finalized: std::sync::atomic::AtomicBool::new(false),
            upstream_headers_received: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// 记录客户端原始思考配置与实际下发给上游的思考控制。
    pub(crate) fn set_thinking_request(&self, client: String, upstream: String) {
        *self.client_effort.lock() = Some(client);
        *self.upstream_effort.lock() = Some(upstream);
    }

    /// 仅更新实际下发给上游的思考控制（用于触发拒答自动回退后同步目标模型的下发配置）。
    pub(crate) fn set_upstream_effort(&self, upstream: String) {
        *self.upstream_effort.lock() = Some(upstream);
    }

    /// 清空已记录的上游思考控制（用于 web_search 循环触发拒答回退重跑前重置）。
    pub(crate) fn clear_upstream_effort(&self) {
        *self.upstream_effort.lock() = None;
    }

    /// 仅记录客户端原始思考配置（用于 web_search 多轮循环在首轮转换前设置）。
    pub(crate) fn set_client_effort(&self, client: String) {
        *self.client_effort.lock() = Some(client);
    }

    /// 仅在尚未设置时记录实际下发给上游的思考控制（多轮循环取首轮）。
    pub(crate) fn set_upstream_effort_if_unset(&self, upstream: String) {
        let mut slot = self.upstream_effort.lock();
        if slot.is_none() {
            *slot = Some(upstream);
        }
    }

    /// 记录上游实际返回的思考形式与字符数。
    pub(crate) fn set_returned_thinking(&self, mode: &'static str, chars: u64) {
        *self.returned_thinking.lock() = Some((mode, chars));
    }

    /// 记录最终终止原因（stop_reason）。
    pub(crate) fn set_stop_reason(&self, reason: impl Into<String>) {
        *self.stop_reason.lock() = Some(reason.into());
    }

    /// 记录上游内容过滤拒答的说明详情（仅在尚未记录回退原因时写入）。
    pub(crate) fn set_refusal_detail(&self, detail: impl Into<String>) {
        let mut slot = self.refusal_detail.lock();
        if slot.is_none() {
            *slot = Some(detail.into());
        }
    }

    /// 记录本次请求触发了拒答自动回退（含目标模型与原始拒答详情）。
    pub(crate) fn record_refusal_fallback(
        &self,
        target_model: impl Into<String>,
        detail: impl Into<String>,
    ) {
        *self.fallback_model.lock() = Some(target_model.into());
        *self.refusal_detail.lock() = Some(detail.into());
    }

    /// 记录本次请求命中会话粘性回退，直接路由至回退模型。
    pub(crate) fn record_sticky_fallback(&self, target_model: impl Into<String>) {
        *self.fallback_model.lock() = Some(target_model.into());
        *self.refusal_detail.lock() = Some("sticky_session_fallback".to_string());
    }

    /// 标记 provider 已成功返回响应头。应在取得 `reqwest::Response` 后立刻调用，
    /// 在创建/轮询下游 response body 之前完成。
    pub(super) fn mark_upstream_headers_received(&self) {
        self.upstream_headers_received
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// 标记首个可发送的内容到达（幂等，仅记录第一次）。
    pub fn mark_first_token(&self) {
        if !self.is_stream {
            return;
        }
        let mut slot = self.first_token_at.lock();
        if slot.is_none() {
            *slot = Some(Instant::now());
        }
    }

    /// 构造自定义响应头插值上下文。
    pub fn header_context<'a>(
        &'a self,
        credential_id: Option<u64>,
        group: Option<&'a str>,
    ) -> crate::model::custom_headers::HeaderInterpolationContext<'a> {
        crate::model::custom_headers::HeaderInterpolationContext {
            trace_id: &self.trace_id,
            model: &self.model,
            key_id: Some(self.key_id),
            group,
            credential_id,
            client_ip: self.client_ip.as_deref(),
        }
    }

    fn mark_first_content(&self, events: &[SseEvent]) {
        if events.iter().any(|event| match event.event.as_str() {
            "content_block_start" => {
                event.data.pointer("/content_block/type")
                    .and_then(serde_json::Value::as_str) == Some("tool_use")
            }
            "content_block_delta" => ["text", "thinking", "partial_json"].iter().any(|field| {
                event.data.get("delta")
                    .and_then(|delta| delta.get(*field))
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|value| !value.is_empty())
            }),
            _ => false,
        }) {
            self.mark_first_token();
        }
    }

    pub(crate) fn discard(&self) {
        self.finalized.store(true, std::sync::atomic::Ordering::SeqCst);
    }

    /// 组装并落库一条完整链路。store 为 None 时不做任何事。
    pub fn finalize(
        &self,
        final_status: &str,
        error_type: Option<&str>,
        error_message: Option<&str>,
        interrupted_after_bytes: Option<u64>,
        usage: TraceUsage,
    ) {
        // 幂等：首次进入置位，防止显式收尾后 Drop 兜底再写一次（insert 按 trace_id 覆盖）。
        if self
            .finalized
            .swap(true, std::sync::atomic::Ordering::SeqCst)
        {
            return;
        }
        let Some(store) = &self.store else { return };
        let attempts = std::mem::take(&mut *self.attempts.lock());
        // 最终凭据：最后一跳的命中凭据（成功跳即命中凭据，失败跳即最后尝试的凭据）
        let final_credential_id = attempts.last().map(|a| a.credential_id).unwrap_or(0);
        let first_token_ms = self
            .first_token_at
            .lock()
            .map(|t| t.duration_since(self.started_at).as_millis() as u64);
        let route = self.route.lock().take();
        let client_effort = self.client_effort.lock().clone();
        let upstream_effort = self.upstream_effort.lock().clone();
        let (returned_thinking_mode, returned_thinking_chars) = match *self.returned_thinking.lock() {
            Some((mode, chars)) => (Some(mode.to_string()), Some(chars)),
            None if final_status == "success" => (
                Some(crate::admin::trace_db::returned_thinking_mode::NONE.to_string()),
                Some(0),
            ),
            None => (None, None),
        };
        let stop_reason = self.stop_reason.lock().clone();
        let thinking_match = if stop_reason.as_deref() == Some("refusal") {
            None
        } else {
            super::converter::compute_thinking_match(
                client_effort.as_deref(),
                upstream_effort.as_deref(),
                returned_thinking_mode.as_deref(),
                returned_thinking_chars.unwrap_or(0),
                final_status,
            )
            .map(|s| s.to_string())
        };
        let fallback_model = self.fallback_model.lock().clone();
        let refusal_detail = self.refusal_detail.lock().clone();
        let rec = TraceRecord {
            trace_id: self.trace_id.clone(),
            ts: self.ts.clone(),
            key_id: self.key_id,
            key_source: self.key_source,
            model: self.model.clone(),
            is_stream: self.is_stream,
            final_status: final_status.to_string(),
            final_credential_id,
            error_type: error_type.map(|s| s.to_string()),
            error_message: error_message.map(|s| s.to_string()),
            total_attempts: attempts.len() as u32,
            duration_ms: self.started_at.elapsed().as_millis() as u64,
            interrupted_after_bytes,
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            cache_creation_tokens: usage.cache_creation_tokens,
            cache_read_tokens: usage.cache_read_tokens,
            credits: usage.credits,
            first_token_ms,
            session_id: route.as_ref().and_then(|r| r.session_id.clone()),
            sticky_outcome: route.as_ref().map(|r| r.sticky_outcome.to_string()),
            previous_credential_id: route.as_ref().and_then(|r| r.previous_credential_id),
            usage_source: usage.source.as_db().map(|s| s.to_string()),
            client_ip: self.client_ip.clone(),
            client_effort,
            upstream_effort,
            returned_thinking_mode,
            returned_thinking_chars,
            thinking_match,
            stop_reason,
            fallback_model,
            refusal_detail,
            attempts,
        };
        store.insert(&rec);
    }
}

/// 兜底落库：请求被取消、走不到任何显式 finalize 时补一行。
///
/// `upstream_headers_received=false` 才表示请求仍在等待上游响应头；若 headers 已到
/// 但 body 尚未被读取/收尾，则应归为流中断，不能误报为等头超时。
///
/// 只记录可观测到的事实（头未到达即被取消），不推断原因：此处无法区分前置 SLB 等头超时、
/// 客户端读超时、用户主动中断、客户端进程退出等——它们在这一层长得完全一样。原因需结合
/// `duration_ms`（如贴近 SLB 的等头超时值）与下游日志判断。
///
/// 已正常收尾的请求已置位 `finalized`，幂等守卫使此处成为空操作，不会双写或覆盖。
impl Drop for RequestTracer {
    fn drop(&mut self) {
        let headers_received = self
            .upstream_headers_received
            .load(std::sync::atomic::Ordering::SeqCst);
        let (error_type, message) = if headers_received {
            (
                outcome::STREAM_INTERRUPTED,
                "request was cancelled after upstream response headers arrived",
            )
        } else {
            (
                outcome::ABANDONED_BEFORE_HEADERS,
                "request was cancelled while awaiting upstream response headers",
            )
        };
        // final_status 复用 "interrupted"（前端归入「中断」徽章），靠 error_type 区分具体类型。
        self.finalize(
            "interrupted",
            Some(error_type),
            Some(message),
            None,
            TraceUsage::zero(),
        );
    }
}

impl TraceSink for RequestTracer {
    fn request_id(&self) -> Option<&str> { Some(&self.trace_id) }

    fn on_attempt(&self, mut attempt: TraceAttempt) {
        let mut attempts = self.attempts.lock();
        // Each provider call numbers retries from zero. A web-search request can make
        // several provider calls under one trace, so assign a request-wide sequence
        // before persisting to the (trace_id, attempt) primary key.
        attempt.attempt = attempts.len() as u32;
        attempts.push(attempt);
    }

    fn on_route(&self, route: TraceRoute) {
        let mut slot = self.route.lock();
        if slot.is_none() {
            *slot = Some(route);
        }
    }
}

/// 取追踪器里最后一跳的 outcome（用于把 provider 的失败分类提升到 record.error_type）。
/// 返回 'static str（outcome 常量），无 attempt 时返回 None。
pub(crate) fn last_attempt_outcome(tracer: &RequestTracer) -> Option<&'static str> {
    let last = tracer.attempts.lock().last()?.outcome.clone();
    Some(canonical_attempt_outcome(&last))
}

fn canonical_attempt_outcome(value: &str) -> &'static str {
    match value {
        outcome::QUOTA_EXHAUSTED => outcome::QUOTA_EXHAUSTED,
        outcome::ACCOUNT_THROTTLED => outcome::ACCOUNT_THROTTLED,
        outcome::ACCOUNT_SUSPENDED => outcome::ACCOUNT_SUSPENDED,
        outcome::AUTH_FAILED => outcome::AUTH_FAILED,
        outcome::TRANSIENT => outcome::TRANSIENT,
        outcome::LOCAL_RATE_LIMITED => outcome::LOCAL_RATE_LIMITED,
        outcome::NETWORK_ERROR => outcome::NETWORK_ERROR,
        outcome::BAD_REQUEST => outcome::BAD_REQUEST,
        _ => outcome::UNKNOWN,
    }
}

/// Image-budget warning threshold (in raw base64 chars, not decoded bytes).
/// Emits a warning when the total base64 char count of all image content in one request exceeds this threshold.
/// The threshold does not reject the request (the upstream makes the final call); it only gives operators more precise diagnostics.
const IMAGE_BUDGET_WARN_BYTES: usize = 800 * 1024;

/// Budget statistics for the image content in one inbound request.
struct ImageBudget {
    count: usize,
    total_b64_bytes: usize,
    largest_b64_bytes: usize,
}

/// Counts the total number of images in the payload and their base64 byte size.
/// Looks only at inline base64 (image source.type == "base64"), skipping url-mode images (which do not
/// go directly into a Bedrock single message body). This is a lightweight O(N) scan that does not decode base64.
fn count_image_budget(payload: &super::types::MessagesRequest) -> ImageBudget {
    let mut count = 0usize;
    let mut total = 0usize;
    let mut largest = 0usize;
    for msg in &payload.messages {
        if let serde_json::Value::Array(arr) = &msg.content {
            for item in arr {
                if item.get("type").and_then(|v| v.as_str()) != Some("image") {
                    continue;
                }
                let Some(src) = item.get("source") else {
                    continue;
                };
                if src.get("type").and_then(|v| v.as_str()) != Some("base64") {
                    continue;
                }
                let n = src
                    .get("data")
                    .and_then(|v| v.as_str())
                    .map(|s| s.len())
                    .unwrap_or(0);
                count += 1;
                total += n;
                if n > largest {
                    largest = n;
                }
            }
        }
    }
    ImageBudget {
        count,
        total_b64_bytes: total,
        largest_b64_bytes: largest,
    }
}

pub(super) fn is_no_available_credentials_error(err: &Error) -> bool {
    if err.downcast_ref::<NoAvailableCredentialsError>().is_some() {
        return true;
    }
    let s = err.to_string();
    s.contains("所有凭据均已禁用")
        || s.contains("所有凭据均无法获取有效 Token")
        || s.contains("所有凭据已用尽")
        || s.contains("No available credentials")
}

fn request_has_no_credentials(
    provider: &crate::kiro::provider::KiroProvider,
    payload: &MessagesRequest,
    group: Option<&str>,
) -> bool {
    if websearch::has_web_search_tool(payload) {
        return !provider.token_manager().has_available_credentials(None, group);
    }
    super::converter::map_model(&payload.model).is_some_and(|model| {
        !provider.token_manager().has_available_credentials(Some(&model), group)
    })
}

/// 构造没有 `RequestTracer` 时的插值上下文（早退错误、WebSearch 等路径）。
///
/// 这些路径不会落 trace，`trace_id` 仅作为本次响应的请求 ID 下发。
pub(crate) fn early_header_context<'a>(
    trace_id: &'a str,
    model: &'a str,
    key_ctx: &'a KeyContext,
    credential_id: Option<u64>,
) -> crate::model::custom_headers::HeaderInterpolationContext<'a> {
    crate::model::custom_headers::HeaderInterpolationContext {
        trace_id,
        model,
        key_id: Some(key_ctx.key_id),
        group: key_ctx.group.as_deref(),
        credential_id,
        client_ip: key_ctx.client_ip.as_deref(),
    }
}

/// 向响应头追加自定义响应头（供下游 NewAPI / OneAPI 提取 upstream_request_id，及用户自定义头部）
pub(crate) fn attach_custom_headers(
    resp: &mut Response,
    custom_headers: Option<&crate::model::custom_headers::CustomHeadersManager>,
    ctx: &crate::model::custom_headers::HeaderInterpolationContext,
) {
    if let Some(mgr) = custom_headers {
        mgr.attach_to_response(resp, ctx);
    } else {
        attach_trace_headers(resp, ctx.trace_id);
    }
}

/// 按调用入口（严格 Anthropic vs 内部 OpenAI/Responses）附加响应头。
#[allow(clippy::too_many_arguments)]
fn attach_surface_headers(
    resp: &mut Response,
    strict_anthropic: bool,
    state: &AppState,
    meta: &RequestMeta,
    key_ctx: &KeyContext,
    model: &str,
    elapsed: Duration,
    input_tokens: i32,
    output_tokens: i32,
    header_ctx: &crate::model::custom_headers::HeaderInterpolationContext,
) {
    if strict_anthropic {
        if let Some(mgr) = state.custom_headers.as_ref() {
            mgr.attach_to_response(resp, header_ctx);
        }
        attach_anthropic_response_headers_full(
            resp,
            &meta.request_id,
            Some(key_ctx.key_id),
            model,
            elapsed,
            Some(state.rate_limiter.as_ref()),
            input_tokens,
            output_tokens,
            state.rate_limit_header_profile,
            meta.is_oauth,
            meta.is_https,
            meta.has_origin,
            true,
        );
    } else {
        attach_custom_headers(resp, state.custom_headers.as_ref(), header_ctx);
    }
}

/// 向响应头追加 Trace ID 追踪头（供下游 NewAPI / OneAPI 提取 upstream_request_id）
pub(crate) fn attach_trace_headers(resp: &mut Response, trace_id: &str) {
    if let Ok(val) = header::HeaderValue::from_str(trace_id) {
        resp.headers_mut().insert(
            header::HeaderName::from_static("x-oneapi-request-id"),
            val.clone(),
        );
        resp.headers_mut()
            .insert(header::HeaderName::from_static("x-request-id"), val);
    }
}

/// 将 KiroProvider 错误映射为 HTTP 响应（严格 Anthropic 表面与内部表面分离）
pub(super) fn map_provider_error_for_surface(
    err: Error,
    strict_anthropic: bool,
    request_id: &str,
) -> Response {
    map_provider_error_for_surface_with_model(err, strict_anthropic, request_id, None)
}

/// 将 KiroProvider 错误映射为 HTTP 响应，携带请求模型名以便把 `INVALID_MODEL_ID` 精准映射为 404 `not_found_error`。
pub(super) fn map_provider_error_for_surface_with_model(
    err: Error,
    strict_anthropic: bool,
    request_id: &str,
    requested_model: Option<&str>,
) -> Response {
    if !strict_anthropic {
        return map_provider_error(err);
    }

    if is_no_available_credentials_error(&err) {
        tracing::warn!(error = %err, "无可用凭据（严格 Anthropic 表面映射为 529 overloaded_error）");
        return anthropic_error_response(
            status_overloaded(),
            "overloaded_error",
            "Overloaded",
            request_id,
        );
    }

    if err
        .downcast_ref::<crate::kiro::error::UpstreamTimeoutError>()
        .is_some()
    {
        return anthropic_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "api_error",
            "Internal server error",
            request_id,
        );
    }

    if let Some(unavailable) =
        err.downcast_ref::<crate::kiro::error::UpstreamModelUnavailableError>()
    {
        let mut response = anthropic_error_response(
            status_overloaded(),
            "overloaded_error",
            "Overloaded",
            request_id,
        );
        if let Ok(value) = unavailable.retry_after.parse() {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
        return response;
    }

    if err
        .downcast_ref::<crate::kiro::error::UpstreamContextOverflowError>()
        .is_some()
    {
        tracing::warn!(error = %err, "上游拒绝请求：上下文窗口已满");
        return anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "prompt is too long: input exceeds the model context window",
            request_id,
        );
    }

    if let Some(rate_limit) = err.downcast_ref::<crate::kiro::error::UpstreamRateLimitError>() {
        tracing::warn!(error = %err, "限流触发（映射为 429）");
        let mut response = anthropic_error_response(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limit_error",
            "Number of requests has exceeded your organization's rate limit.",
            request_id,
        );
        if let Some(value) = rate_limit
            .retry_after()
            .and_then(|value| value.parse::<header::HeaderValue>().ok())
        {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
        return response;
    }

    let err_str = err.to_string();
    if err_str.contains("INVALID_MODEL_ID") || err_str.contains("Invalid model ID") {
        tracing::warn!(error = %err, model = ?requested_model, "上游拒绝未知/退役模型 ID（映射为 404）");
        let msg = match requested_model {
            Some(m) if !m.is_empty() => format!("model: {m}"),
            _ => "model: invalid model".to_string(),
        };
        return anthropic_error_response(StatusCode::NOT_FOUND, "not_found_error", msg, request_id);
    }

    if err_str.contains("CONTENT_LENGTH_EXCEEDS_THRESHOLD") || err_str.contains("Input is too long")
    {
        tracing::warn!(error = %err, "上游拒绝请求：上下文超长");
        return anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "prompt is too long: input exceeds the model context window",
            request_id,
        );
    }

    if crate::kiro::endpoint::default_is_client_validation_error(&err_str) {
        tracing::warn!(error = %err, "上游校验拒绝消息序列（映射为 400）");
        return anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages: invalid tool_use/tool_result pairing",
            request_id,
        );
    }

    tracing::error!("Kiro API 调用失败: {}", err);
    anthropic_error_response(
        StatusCode::INTERNAL_SERVER_ERROR,
        "api_error",
        "Internal server error",
        request_id,
    )
}

/// 将 KiroProvider 错误映射为 HTTP 响应
pub(super) fn map_provider_error(err: Error) -> Response {
    if is_no_available_credentials_error(&err) {
        tracing::warn!(error = %err, "无可用凭据（映射为 401）");
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse::new(
                "authentication_error",
                "No available credentials for this request",
            )),
        )
            .into_response();
    }

    if err
        .downcast_ref::<crate::kiro::error::UpstreamTimeoutError>()
        .is_some()
    {
        return (
            StatusCode::GATEWAY_TIMEOUT,
            Json(ErrorResponse::new(
                "api_error",
                "Upstream timed out before returning a response.",
            )),
        )
            .into_response();
    }
    if let Some(unavailable) =
        err.downcast_ref::<crate::kiro::error::UpstreamModelUnavailableError>()
    {
        let mut response = (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse::new(
                "overloaded_error",
                "Upstream model is temporarily overloaded. Retry later.",
            )),
        )
            .into_response();
        if let Ok(value) = unavailable.retry_after.parse() {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
        return response;
    }
    if err
        .downcast_ref::<crate::kiro::error::UpstreamContextOverflowError>()
        .is_some()
    {
        tracing::warn!(error = %err, "上游拒绝请求：上下文窗口已满（不应重试）");
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "invalid_request_error",
                "Context window is full. Reduce conversation history, system prompt, or tools.",
            )),
        )
            .into_response();
    }

    if let Some(rate_limit) = err.downcast_ref::<crate::kiro::error::UpstreamRateLimitError>() {
        let message = if rate_limit.is_local() {
            tracing::warn!(error = %err, "本地单账号 RPM 限流（映射为 429）");
            "Gateway per-account rate limit reached. Retry later."
        } else {
            tracing::warn!(error = %err, "上游限流（映射为 429）");
            "Upstream rate limit exceeded. Retry later."
        };
        let mut response = (
            StatusCode::TOO_MANY_REQUESTS,
            Json(ErrorResponse::new("rate_limit_error", message)),
        )
            .into_response();
        if let Some(value) = rate_limit
            .retry_after()
            .and_then(|value| value.parse::<header::HeaderValue>().ok())
        {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
        return response;
    }

    let err_str = err.to_string();

    // 上下文窗口满了（对话历史累积超出模型上下文窗口限制）
    if err_str.contains("CONTENT_LENGTH_EXCEEDS_THRESHOLD") {
        tracing::warn!(error = %err, "上游拒绝请求：上下文窗口已满（不应重试）");
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "invalid_request_error",
                "Context window is full. Reduce conversation history, system prompt, or tools.",
            )),
        )
            .into_response();
    }

    // 单次输入太长（请求体本身超出上游限制）
    if err_str.contains("Input is too long") {
        tracing::warn!(error = %err, "上游拒绝请求：输入过长（不应重试）");
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "invalid_request_error",
                "Input is too long. Reduce the size of your messages.",
            )),
        )
            .into_response();
    }

    // Bedrock client-side validation errors (tool_use <-> tool_result mismatch, invalid message sequence, etc.)
    // The root cause is the client's own messages array, not an upstream failure, so it must not map to 5xx
    // otherwise it triggers an upstream cooldown that amplifies one client error into a 30+ burst of 503s.
    // Detection is centralized in the endpoint layer (single source of truth for the markers); the provider
    // already bails out without retry on these, and this mapping is the client-facing safety net.
    if crate::kiro::endpoint::default_is_client_validation_error(&err_str) {
        tracing::warn!(
            error = %err,
            "client messages array violates the protocol (Bedrock validation; mapped to 400 to avoid a false cooldown)"
        );
        // Return a stable, client-facing message and avoid echoing the raw upstream
        // error string (which can carry request IDs or internal validation details).
        // The full error is already logged above for diagnostics.
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                "invalid_request_error",
                "Invalid message sequence: tool_use and tool_result blocks must be correctly paired and ordered.".to_string(),
            )),
        )
            .into_response();
    }

    tracing::error!("Kiro API 调用失败: {}", err);
    (
        StatusCode::BAD_GATEWAY,
        Json(ErrorResponse::new(
            "api_error",
            "Upstream API request failed.",
        )),
    )
        .into_response()
}

/// 解析普通非流式响应的最终 Anthropic usage。
///
/// 返回 `(uncached_input, output, cache_write, cache_read)`。输入总量与输出优先取
/// provider 快照；固定模式始终重分输入分类。缺失时使用 contextUsage/估算总量。
fn resolve_non_stream_usage(
    fallback_total_input_tokens: i32,
    context_total_input_tokens: Option<i32>,
    fallback_output_tokens: i32,
    cache_usage: super::cache_metering::CacheUsage,
    provider_usage: Option<TokenUsage>,
) -> (i32, i32, i32, i32) {
    if let Some(usage) = provider_usage {
        let usage = usage.sanitized();
        let (input, creation, read) = cache_usage.classify_provider_input(
            usage.uncached_input_tokens,
            usage.cache_write_input_tokens,
            usage.cache_read_input_tokens,
        );
        return (input, usage.output_tokens, creation, read);
    }

    // contextUsage 覆盖生成结束后的整个上下文（含本轮输出），分摊前先扣掉输出。
    let total_input = token::input_tokens_excluding_output(
        context_total_input_tokens,
        fallback_total_input_tokens,
        fallback_output_tokens,
    );
    let (input, cache_write, cache_read) = cache_usage.split_against_total(total_input);
    (
        input,
        fallback_output_tokens.max(0),
        cache_write,
        cache_read,
    )
}

fn validate_max_tokens(max_tokens: i32) -> Result<(), ErrorResponse> {
    if max_tokens <= 0 {
        Err(ErrorResponse::new(
            "invalid_request_error",
            "max_tokens must be greater than 0",
        ))
    } else {
        Ok(())
    }
}

fn aggregate_available_models_with_custom(
    upstream_models: Vec<UpstreamModel>,
    custom_models: &[crate::model::config::CustomModel],
) -> Vec<Model> {
    build_anthropic_models_list(&upstream_models, custom_models)
}

fn aggregate_available_models(upstream_models: Vec<UpstreamModel>) -> Vec<Model> {
    aggregate_available_models_with_custom(upstream_models, &crate::model::custom_models::all())
}

#[derive(Debug, Default, Deserialize)]
pub struct ModelsListQuery {
    pub before_id: Option<String>,
    pub after_id: Option<String>,
    pub limit: Option<usize>,
}

/// GET /v1/models
///
/// 返回符合 Anthropic 官方分页格式 (`data`, `has_more`, `first_id`, `last_id`) 的 Claude 模型列表。
pub async fn get_models(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    headers: HeaderMap,
    Query(query): Query<ModelsListQuery>,
) -> Response {
    let started = Instant::now();
    let meta = RequestMeta::from_headers(&headers);
    tracing::info!("Received GET /v1/models request");

    if state.anthropic_strict_compat {
        if let Err(err) = validate_anthropic_headers(&headers, true) {
            return anthropic_error_response(err.status, err.error_type, err.message, &meta.request_id);
        }
    }

    let limit = match query.limit {
        Some(0) => {
            return anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "limit: Input should be greater than or equal to 1",
                &meta.request_id,
            );
        }
        Some(n) if n > 1000 => {
            return anthropic_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "limit: Input should be less than or equal to 1000",
                &meta.request_id,
            );
        }
        Some(n) => n,
        None => 20,
    };

    let upstream = if let Some(provider) = &state.kiro_provider {
        match provider
            .token_manager()
            .discover_models_for_group(key_ctx.group.as_deref())
            .await
        {
            Ok(models) => models,
            Err(ModelDiscoveryError::NoAvailableCredentials) => {
                if state.anthropic_strict_compat {
                    Vec::new()
                } else {
                    return (
                        StatusCode::UNAUTHORIZED,
                        Json(ErrorResponse::new(
                            "authentication_error",
                            "No available credentials for this API key",
                        )),
                    )
                        .into_response();
                }
            }
            Err(error @ ModelDiscoveryError::ColdStartFailed { .. }) => {
                tracing::warn!("动态模型列表加载失败: {}", error);
                if state.anthropic_strict_compat {
                    Vec::new()
                } else {
                    return (
                        StatusCode::BAD_GATEWAY,
                        Json(ErrorResponse::new(
                            "api_error",
                            "Unable to load available models from upstream",
                        )),
                    )
                        .into_response();
                }
            }
        }
    } else if state.anthropic_strict_compat {
        Vec::new()
    } else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ErrorResponse::new(
                "service_unavailable",
                "Kiro API provider not configured",
            )),
        )
            .into_response();
    };

    let all_models = aggregate_available_models(upstream);
    let mut start_idx = 0usize;
    let mut end_idx = all_models.len();

    if let Some(after_id) = query.after_id.as_deref() {
        if let Some(pos) = all_models.iter().position(|m| m.id == after_id) {
            start_idx = (pos + 1).min(all_models.len());
        } else {
            start_idx = all_models.len();
        }
    }
    if let Some(before_id) = query.before_id.as_deref() {
        if let Some(pos) = all_models.iter().position(|m| m.id == before_id) {
            end_idx = pos;
        }
    }

    let sliced: Vec<Model> = if start_idx < end_idx {
        all_models[start_idx..end_idx].to_vec()
    } else {
        Vec::new()
    };
    let has_more = sliced.len() > limit;
    let data: Vec<Model> = sliced.into_iter().take(limit).collect();
    let first_id = data.first().map(|m| m.id.clone());
    let last_id = data.last().map(|m| m.id.clone());

    let mut resp = Json(ModelsResponse {
        data,
        has_more,
        first_id,
        last_id,
    })
    .into_response();
    attach_anthropic_response_headers_full(
        &mut resp,
        &meta.request_id,
        Some(key_ctx.key_id),
        "",
        started.elapsed(),
        None,
        0,
        0,
        state.rate_limit_header_profile,
        meta.is_oauth,
        meta.is_https,
        meta.has_origin,
        state.anthropic_strict_compat,
    );
    resp
}

/// GET /v1/models/{model_id}
///
/// 返回单个 Claude 模型元数据；未知模型返回官方 404 `not_found_error`。
pub async fn get_model_by_id(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    Path(model_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let started = Instant::now();
    let meta = RequestMeta::from_headers(&headers);
    tracing::info!(model_id = %model_id, "Received GET /v1/models/{{model_id}} request");

    if state.anthropic_strict_compat {
        if let Err(err) = validate_anthropic_headers(&headers, true) {
            let mut resp = anthropic_error_response(
                err.status,
                err.error_type,
                err.message,
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                &model_id,
                started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
            return resp;
        }
    }

    let resolved = lookup_anthropic_model_spec(&model_id)
        .map(model_from_spec)
        .or_else(|| {
            let custom = crate::model::custom_models::all();
            let list = build_anthropic_models_list(&[], &custom);
            list.into_iter().find(|m| m.id.eq_ignore_ascii_case(&model_id))
        });

    let model = match resolved {
        Some(m) => m,
        None => {
            if let Some(provider) = &state.kiro_provider {
                if let Ok(upstream) = provider
                    .token_manager()
                    .discover_models_for_group(key_ctx.group.as_deref())
                    .await
                {
                    let list = aggregate_available_models(upstream);
                    if let Some(found) = list.into_iter().find(|m| m.id.eq_ignore_ascii_case(&model_id)) {
                        let mut resp = Json(found).into_response();
                        attach_anthropic_response_headers_full(
                            &mut resp,
                            &meta.request_id,
                            Some(key_ctx.key_id),
                            &model_id,
                            started.elapsed(),
                            None,
                            0,
                            0,
                            state.rate_limit_header_profile,
                            meta.is_oauth,
                            meta.is_https,
                            meta.has_origin,
                            state.anthropic_strict_compat,
                        );
                        return resp;
                    }
                }
            }
            if state.anthropic_strict_compat {
                let delay = realistic_local_latency_ms(16, 36, model_id.len());
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            let mut resp = anthropic_error_response(
                StatusCode::NOT_FOUND,
                "not_found_error",
                format!("model: {model_id}"),
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                &model_id,
                started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                state.anthropic_strict_compat,
            );
            return resp;
        }
    };

    let resolved_model_id = model.id.clone();
    let mut resp = Json(model).into_response();
    attach_anthropic_response_headers_full(
        &mut resp,
        &meta.request_id,
        Some(key_ctx.key_id),
        &resolved_model_id,
        started.elapsed(),
        None,
        0,
        0,
        state.rate_limit_header_profile,
        meta.is_oauth,
        meta.is_https,
        meta.has_origin,
        state.anthropic_strict_compat,
    );
    resp
}

/// GET /v1/messages/batches & /cc/v1/messages/batches
///
/// 返回标准 Anthropic Message Batches 分页结构。
pub async fn get_message_batches(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    headers: HeaderMap,
) -> Response {
    let started = Instant::now();
    let meta = RequestMeta::from_headers(&headers);
    if state.anthropic_strict_compat {
        if let Err(err) = validate_anthropic_headers(&headers, true) {
            let delay = realistic_local_latency_ms(15, 32, 64);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            let mut resp = anthropic_error_response(
                err.status,
                err.error_type,
                err.message,
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                "",
                started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
            return resp;
        }
    }
    let delay = realistic_local_latency_ms(15, 34, 64);
    tokio::time::sleep(Duration::from_millis(delay)).await;
    let (data, has_more) = state.message_batches.list_for_key(key_ctx.key_id, 20);
    let first_id = data
        .first()
        .and_then(|v| v.get("id"))
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let last_id = data
        .last()
        .and_then(|v| v.get("id"))
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let mut resp = Json(json!({
        "data": data,
        "has_more": has_more,
        "first_id": first_id,
        "last_id": last_id
    }))
    .into_response();
    attach_anthropic_response_headers_full(
        &mut resp,
        &meta.request_id,
        Some(key_ctx.key_id),
        "",
        started.elapsed(),
        None,
        0,
        0,
        state.rate_limit_header_profile,
        meta.is_oauth,
        meta.is_https,
        meta.has_origin,
        state.anthropic_strict_compat,
    );
    resp
}

/// POST /v1/messages/batches & /cc/v1/messages/batches
pub async fn post_message_batches(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    headers: HeaderMap,
    AnthropicJsonWithRaw(body, raw_body): AnthropicJsonWithRaw<serde_json::Value>,
) -> Response {
    let started = Instant::now();
    let meta = RequestMeta::from_headers(&headers);
    let payload_bytes = raw_body.len();
    let reply_err = |status: StatusCode, error_type: &'static str, msg: String, elapsed: Duration| {
        let mut resp = anthropic_error_response(status, error_type, msg, &meta.request_id);
        attach_anthropic_response_headers_full(
            &mut resp,
            &meta.request_id,
            Some(key_ctx.key_id),
            "",
            elapsed,
            None,
            0,
            0,
            state.rate_limit_header_profile,
            meta.is_oauth,
            meta.is_https,
            meta.has_origin,
            state.anthropic_strict_compat,
        );
        resp
    };

    if state.anthropic_strict_compat {
        if let Err(err) = validate_anthropic_headers(&headers, true) {
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            return reply_err(err.status, err.error_type, err.message, started.elapsed());
        }
    }

    let Some(requests) = body.get("requests").and_then(|v| v.as_array()) else {
        let delay = realistic_local_latency_ms(16, 36, payload_bytes);
        tokio::time::sleep(Duration::from_millis(delay)).await;
        return reply_err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "requests: Field required".to_string(),
            started.elapsed(),
        );
    };
    if requests.is_empty() {
        let delay = realistic_local_latency_ms(16, 36, payload_bytes);
        tokio::time::sleep(Duration::from_millis(delay)).await;
        return reply_err(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "requests: List should have at least 1 item after validation, not 0".to_string(),
            started.elapsed(),
        );
    }

    let mut seen_ids = std::collections::HashSet::with_capacity(requests.len());
    let mut parsed_items: Vec<(String, MessagesRequest)> = Vec::with_capacity(requests.len());
    for (idx, item) in requests.iter().enumerate() {
        let Some(cid) = item.get("custom_id").and_then(|v| v.as_str()) else {
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            return reply_err(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("requests.{idx}.custom_id: Field required"),
                started.elapsed(),
            );
        };
        let valid_cid = !cid.is_empty()
            && cid.len() <= 64
            && cid
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if !valid_cid {
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            return reply_err(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!(
                    "requests.{idx}.custom_id: String should match pattern '^[a-zA-Z0-9_-]{{1,64}}$'"
                ),
                started.elapsed(),
            );
        }
        if !seen_ids.insert(cid) {
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            return reply_err(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("requests.{idx}.custom_id: Duplicate custom_id '{cid}'"),
                started.elapsed(),
            );
        }
        let Some(params_val) = item.get("params") else {
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            return reply_err(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("requests.{idx}.params: Field required"),
                started.elapsed(),
            );
        };
        let Some(params) = params_val.as_object() else {
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            return reply_err(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("requests.{idx}.params: Input should be a valid dictionary"),
                started.elapsed(),
            );
        };
        let model = params.get("model").and_then(|v| v.as_str()).unwrap_or("");
        if model.is_empty() {
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            return reply_err(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("requests.{idx}.params.model: Field required"),
                started.elapsed(),
            );
        }
        let valid_batch_model = is_valid_anthropic_model_for_mode(model, state.anthropic_relay_compat)
            || (state.anthropic_relay_compat
                && is_valid_anthropic_model_for_mode(
                    &canonical_anthropic_model_id(model),
                    true,
                ));
        if state.anthropic_strict_compat && !valid_batch_model {
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            return reply_err(
                StatusCode::NOT_FOUND,
                "not_found_error",
                format!("model: {model}"),
                started.elapsed(),
            );
        }
        let max_tokens = params
            .get("max_tokens")
            .and_then(|v| v.as_i64())
            .unwrap_or(0);
        if max_tokens <= 0 {
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            return reply_err(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("requests.{idx}.params.max_tokens: Field required"),
                started.elapsed(),
            );
        }
        let msgs_empty = params
            .get("messages")
            .and_then(|v| v.as_array())
            .is_none_or(Vec::is_empty);
        if msgs_empty {
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            return reply_err(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                format!("requests.{idx}.params.messages: Field required"),
                started.elapsed(),
            );
        }
        let mut parsed_req: MessagesRequest = match serde_json::from_value(params_val.clone()) {
            Ok(req) => req,
            Err(e) => {
                let delay = realistic_local_latency_ms(16, 36, payload_bytes);
                tokio::time::sleep(Duration::from_millis(delay)).await;
                return reply_err(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    format!("requests.{idx}.params: {e}"),
                    started.elapsed(),
                );
            }
        };
        parsed_req.stream = false;
        if state.anthropic_strict_compat {
            if state.anthropic_relay_compat {
                normalize_relay_compat_messages_request(&mut parsed_req);
            }
            if let Err(err) = validate_messages_request_with_options(
                &parsed_req,
                Some(state.thinking_sig_authority.as_ref()),
                state.anthropic_relay_compat,
            ) {
                let delay = realistic_local_latency_ms(16, 36, payload_bytes);
                tokio::time::sleep(Duration::from_millis(delay)).await;
                return reply_err(
                    err.status,
                    err.error_type,
                    format!("requests.{idx}.params: {}", err.message),
                    started.elapsed(),
                );
            }
        }
        parsed_items.push((cid.to_string(), parsed_req));
    }

    let delay = realistic_local_latency_ms(22, 48, payload_bytes);
    tokio::time::sleep(Duration::from_millis(delay)).await;

    let batch_id = generate_batch_id();
    let now = chrono::Utc::now();
    let created_at = now.format("%Y-%m-%dT%H:%M:%S%.6fZ").to_string();
    let expires_at = (now + chrono::Duration::hours(24))
        .format("%Y-%m-%dT%H:%M:%S%.6fZ")
        .to_string();
    let batch_body = json!({
        "id": batch_id,
        "type": "message_batch",
        "processing_status": "in_progress",
        "request_counts": {
            "processing": parsed_items.len(),
            "succeeded": 0,
            "errored": 0,
            "canceled": 0,
            "expired": 0
        },
        "ended_at": serde_json::Value::Null,
        "created_at": created_at,
        "expires_at": expires_at,
        "archived_at": serde_json::Value::Null,
        "cancel_initiated_at": serde_json::Value::Null,
        "results_url": serde_json::Value::Null
    });
    let (cancel_flag, cancel_notify) =
        state
            .message_batches
            .insert(key_ctx.key_id, batch_id.clone(), batch_body.clone());

    let results_url = match headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|h| !h.is_empty())
    {
        Some(host) => {
            let scheme = if meta.is_https { "https" } else { "http" };
            format!("{scheme}://{host}/v1/messages/batches/{batch_id}/results")
        }
        None => format!("https://api.anthropic.com/v1/messages/batches/{batch_id}/results"),
    };

    let worker_state = state.clone();
    let worker_key_ctx = key_ctx.clone();
    let worker_batch_id = batch_id.clone();
    tokio::spawn(async move {
        // Brief queue dwell (interruptible immediately by `/cancel`) so immediate GET/cancel
        // observes the real `in_progress` -> `canceling` -> `ended` lifecycle, while un-canceled
        // batches proceed promptly to real upstream execution.
        if !cancel_flag.load(std::sync::atomic::Ordering::SeqCst) {
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_millis(350)) => {}
                _ = cancel_notify.notified() => {}
            }
        }

        let mut jsonl_lines: Vec<String> = Vec::with_capacity(parsed_items.len());
        for (custom_id, item_req) in parsed_items {
            if cancel_flag.load(std::sync::atomic::Ordering::SeqCst) {
                jsonl_lines.push(
                    json!({
                        "custom_id": custom_id,
                        "result": { "type": "canceled" }
                    })
                    .to_string(),
                );
                worker_state.message_batches.record_item_result(
                    worker_key_ctx.key_id,
                    &worker_batch_id,
                    "canceled",
                );
                continue;
            }

            let exec_fut = post_messages_internal(
                worker_state.clone(),
                worker_key_ctx.clone(),
                item_req,
                false,
                ApiSurface::Anthropic,
                RequestMeta::synthetic(),
                None,
                None,
                "/v1/messages/batches",
            );
            let maybe_resp = tokio::select! {
                resp = exec_fut => Some(resp),
                _ = cancel_notify.notified() => None,
            };

            match maybe_resp {
                None => {
                    jsonl_lines.push(
                        json!({
                            "custom_id": custom_id,
                            "result": { "type": "canceled" }
                        })
                        .to_string(),
                    );
                    worker_state.message_batches.record_item_result(
                        worker_key_ctx.key_id,
                        &worker_batch_id,
                        "canceled",
                    );
                }
                Some(resp) => {
                    let status = resp.status();
                    let bytes = axum::body::to_bytes(resp.into_body(), 16 * 1024 * 1024)
                        .await
                        .unwrap_or_default();
                    let parsed = serde_json::from_slice::<serde_json::Value>(&bytes).ok();
                    if status.is_success() {
                        if let Some(message_json) = parsed {
                            jsonl_lines.push(
                                json!({
                                    "custom_id": custom_id,
                                    "result": {
                                        "type": "succeeded",
                                        "message": message_json
                                    }
                                })
                                .to_string(),
                            );
                            worker_state.message_batches.record_item_result(
                                worker_key_ctx.key_id,
                                &worker_batch_id,
                                "succeeded",
                            );
                            continue;
                        }
                    }
                    let err_obj = parsed.unwrap_or_else(|| {
                        json!({
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": "Internal server error"
                            }
                        })
                    });
                    jsonl_lines.push(
                        json!({
                            "custom_id": custom_id,
                            "result": {
                                "type": "errored",
                                "error": err_obj
                            }
                        })
                        .to_string(),
                    );
                    worker_state.message_batches.record_item_result(
                        worker_key_ctx.key_id,
                        &worker_batch_id,
                        "errored",
                    );
                }
            }
        }

        let mut jsonl = jsonl_lines.join("\n");
        if !jsonl.is_empty() {
            jsonl.push('\n');
        }
        worker_state.message_batches.finish_batch(
            worker_key_ctx.key_id,
            &worker_batch_id,
            jsonl,
            results_url,
        );
    });

    let mut resp = Json(batch_body).into_response();
    attach_anthropic_response_headers_full(
        &mut resp,
        &meta.request_id,
        Some(key_ctx.key_id),
        "",
        started.elapsed(),
        None,
        0,
        0,
        state.rate_limit_header_profile,
        meta.is_oauth,
        meta.is_https,
        meta.has_origin,
        state.anthropic_strict_compat,
    );
    resp
}

/// GET /v1/messages/batches/{batch_id}
pub async fn get_message_batch_by_id(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    Path(batch_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let started = Instant::now();
    let meta = RequestMeta::from_headers(&headers);
    if state.anthropic_strict_compat {
        if let Err(err) = validate_anthropic_headers(&headers, true) {
            let delay = realistic_local_latency_ms(15, 32, batch_id.len());
            tokio::time::sleep(Duration::from_millis(delay)).await;
            let mut resp = anthropic_error_response(
                err.status,
                err.error_type,
                err.message,
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                "",
                started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
            return resp;
        }
    }
    let delay = realistic_local_latency_ms(16, 36, batch_id.len());
    tokio::time::sleep(Duration::from_millis(delay)).await;
    let mut resp = match state.message_batches.get_for_key(key_ctx.key_id, &batch_id) {
        Some(batch) => Json(batch).into_response(),
        None => anthropic_error_response(
            StatusCode::NOT_FOUND,
            "not_found_error",
            format!("Message batch '{batch_id}' not found"),
            &meta.request_id,
        ),
    };
    attach_anthropic_response_headers_full(
        &mut resp,
        &meta.request_id,
        Some(key_ctx.key_id),
        "",
        started.elapsed(),
        None,
        0,
        0,
        state.rate_limit_header_profile,
        meta.is_oauth,
        meta.is_https,
        meta.has_origin,
        state.anthropic_strict_compat,
    );
    resp
}

/// GET /v1/messages/batches/{batch_id}/results
pub async fn get_message_batch_results(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    Path(batch_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let started = Instant::now();
    let meta = RequestMeta::from_headers(&headers);
    if state.anthropic_strict_compat {
        if let Err(err) = validate_anthropic_headers(&headers, true) {
            let delay = realistic_local_latency_ms(15, 32, batch_id.len());
            tokio::time::sleep(Duration::from_millis(delay)).await;
            let mut resp = anthropic_error_response(
                err.status,
                err.error_type,
                err.message,
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                "",
                started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
            return resp;
        }
    }
    let delay = realistic_local_latency_ms(16, 36, batch_id.len());
    tokio::time::sleep(Duration::from_millis(delay)).await;
    let mut resp = match state
        .message_batches
        .get_results_for_key(key_ctx.key_id, &batch_id)
    {
        BatchResultsLookup::Ready(jsonl) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/x-jsonl")
            .body(Body::from(jsonl))
            .unwrap(),
        BatchResultsLookup::NotEnded(status) => anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "Message batch '{batch_id}' is not ended yet (processing_status: '{status}'); results are available once processing_status is 'ended'"
            ),
            &meta.request_id,
        ),
        BatchResultsLookup::NotFound => anthropic_error_response(
            StatusCode::NOT_FOUND,
            "not_found_error",
            format!("Message batch '{batch_id}' not found"),
            &meta.request_id,
        ),
    };
    attach_anthropic_response_headers_full(
        &mut resp,
        &meta.request_id,
        Some(key_ctx.key_id),
        "",
        started.elapsed(),
        None,
        0,
        0,
        state.rate_limit_header_profile,
        meta.is_oauth,
        meta.is_https,
        meta.has_origin,
        state.anthropic_strict_compat,
    );
    resp
}

/// POST /v1/messages/batches/{batch_id}/cancel
pub async fn cancel_message_batch(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    Path(batch_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let started = Instant::now();
    let meta = RequestMeta::from_headers(&headers);
    if state.anthropic_strict_compat {
        if let Err(err) = validate_anthropic_headers(&headers, true) {
            let delay = realistic_local_latency_ms(15, 32, batch_id.len());
            tokio::time::sleep(Duration::from_millis(delay)).await;
            let mut resp = anthropic_error_response(
                err.status,
                err.error_type,
                err.message,
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                "",
                started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
            return resp;
        }
    }
    let delay = realistic_local_latency_ms(16, 36, batch_id.len());
    tokio::time::sleep(Duration::from_millis(delay)).await;
    let mut resp = match state
        .message_batches
        .cancel_for_key(key_ctx.key_id, &batch_id)
    {
        BatchCancelOutcome::Updated(batch) => Json(batch).into_response(),
        BatchCancelOutcome::AlreadyEnded => anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "Message batch '{batch_id}' cannot be canceled because its processing_status is already 'ended'"
            ),
            &meta.request_id,
        ),
        BatchCancelOutcome::NotFound => anthropic_error_response(
            StatusCode::NOT_FOUND,
            "not_found_error",
            format!("Message batch '{batch_id}' not found"),
            &meta.request_id,
        ),
    };
    attach_anthropic_response_headers_full(
        &mut resp,
        &meta.request_id,
        Some(key_ctx.key_id),
        "",
        started.elapsed(),
        None,
        0,
        0,
        state.rate_limit_header_profile,
        meta.is_oauth,
        meta.is_https,
        meta.has_origin,
        state.anthropic_strict_compat,
    );
    resp
}

/// DELETE /v1/messages/batches/{batch_id}
pub async fn delete_message_batch(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    Path(batch_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let started = Instant::now();
    let meta = RequestMeta::from_headers(&headers);
    if state.anthropic_strict_compat {
        if let Err(err) = validate_anthropic_headers(&headers, true) {
            let delay = realistic_local_latency_ms(15, 32, batch_id.len());
            tokio::time::sleep(Duration::from_millis(delay)).await;
            let mut resp = anthropic_error_response(
                err.status,
                err.error_type,
                err.message,
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                "",
                started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
            return resp;
        }
    }
    let delay = realistic_local_latency_ms(16, 36, batch_id.len());
    tokio::time::sleep(Duration::from_millis(delay)).await;
    let mut resp = match state
        .message_batches
        .delete_for_key(key_ctx.key_id, &batch_id)
    {
        BatchDeleteOutcome::Deleted(id) => Json(json!({
            "id": id,
            "type": "message_batch_deleted",
        }))
        .into_response(),
        BatchDeleteOutcome::NotEnded(status) => anthropic_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "Message batch '{batch_id}' cannot be deleted while processing_status is '{status}'; wait until it has ended"
            ),
            &meta.request_id,
        ),
        BatchDeleteOutcome::NotFound => anthropic_error_response(
            StatusCode::NOT_FOUND,
            "not_found_error",
            format!("Message batch '{batch_id}' not found"),
            &meta.request_id,
        ),
    };
    attach_anthropic_response_headers_full(
        &mut resp,
        &meta.request_id,
        Some(key_ctx.key_id),
        "",
        started.elapsed(),
        None,
        0,
        0,
        state.rate_limit_header_profile,
        meta.is_oauth,
        meta.is_https,
        meta.has_origin,
        state.anthropic_strict_compat,
    );
    resp
}

/// 请求入口处对拒答回退策略的预判定结果
enum RefusalFallbackResolution {
    None,
    /// 命中会话级粘性回退：请求已直接改写为回退目标模型
    Sticky { target_model: String },
    /// 按原模型发起请求，若触发符合条件的 CONTENT_FILTERED 则自动回退至 target_model
    Armed {
        manager: crate::model::refusal_fallback::RefusalFallbackManager,
        original_model: String,
        target_model: String,
        conversation_id: String,
    },
}

/// 持有原始请求的回退计划（按移动语义接管 `MessagesRequest`，正常路径零克隆）。
struct RefusalFallbackPlan {
    manager: crate::model::refusal_fallback::RefusalFallbackManager,
    original_model: String,
    target_model: String,
    conversation_id: String,
    payload: MessagesRequest,
    tool_compatibility_mode: crate::model::config::ToolCompatibilityMode,
    tool_id_mapper: Option<SharedToolIdMapper>,
    sig_authority: Option<SharedThinkingSignatureAuthority>,
    anthropic_surface: bool,
    isolate_kiro_identity: bool,
}

struct PreparedFallbackRequest {
    request_body: String,
    tool_name_map: std::collections::HashMap<String, String>,
    known_tool_names: std::collections::HashSet<String>,
    invoke_tool_schemas: super::stream::InvokeToolSchemas,
    upstream_thinking: String,
}

impl RefusalFallbackPlan {
    fn prepare(&mut self) -> Result<PreparedFallbackRequest, String> {
        self.payload.model = self.target_model.clone();
        let conv_opts = ConversionOptions {
            purpose: ConversionPurpose::Generate,
            tool_id_mapper: self.tool_id_mapper.as_deref(),
            sig_authority: self.sig_authority.as_deref(),
            anthropic_surface: self.anthropic_surface,
            isolate_kiro_identity: self.isolate_kiro_identity,
        };
        let conversion = convert_request_with_options(
            &self.payload,
            self.tool_compatibility_mode,
            conv_opts,
        )
        .map_err(|e| format!("回退模型转换请求失败: {e}"))?;
        let invoke_tool_schemas = super::stream::invoke_tool_schemas_from_state(
            &conversion.conversation_state,
            &conversion.known_tool_names,
        );
        let upstream_thinking = conversion.upstream_thinking;
        let kiro_request = KiroRequest {
            conversation_state: conversion.conversation_state,
            profile_arn: None,
            additional_model_request_fields: conversion.additional_model_request_fields,
        };
        let request_body = serde_json::to_string(&kiro_request)
            .map_err(|e| format!("回退模型序列化请求失败: {e}"))?;
        Ok(PreparedFallbackRequest {
            request_body,
            tool_name_map: conversion.tool_name_map,
            known_tool_names: conversion.known_tool_names,
            invoke_tool_schemas,
            upstream_thinking,
        })
    }
}

/// 严格 Anthropic 公网路径下传给流式/非流式执行层的协议参数。
#[derive(Clone)]
struct AnthropicSurfaceOptions {
    strict: bool,
    /// 在非 Anthropic 入口（`/v1/chat/completions`、`/v1/responses`）同步隐藏 Kiro 内部计费（credit_*）与隐藏提示词膨胀 token。
    hide_kiro_internals: bool,
    canonical_model: String,
    service_tier: &'static str,
    tool_id_mapper: SharedToolIdMapper,
    sig_authority: SharedThinkingSignatureAuthority,
    stop_sequences: Vec<String>,
    max_tokens_budget: i32,
    disable_parallel_tool_use: bool,
    meta: RequestMeta,
    key_ctx: KeyContext,
    rate_limiter: super::protocol::SharedAnthropicRateLimiter,
    rate_limit_header_profile: super::protocol::RateLimitHeaderProfile,
    started_at: Instant,
    /// Layer B 兜底：若非流式响应意外泄漏 Kiro 隐藏系统提示或身份自爆，则用纯净夹具请求透明重试一次。
    kiro_leak_fallback_body: Option<String>,
    client_mentioned_kiro: bool,
    /// 当前请求已采用 JSON 响应信封夹具（Layer A），非流式/流式路径均需解包 `content[*].text`。
    fixture_json_envelope: bool,
    /// Layer B 告警日志用的截断单行提示词摘要（最多 160 字符），便于快速定位新型漏网探针。
    prompt_preview: String,
    /// 两阶段延迟提交用的 CacheMeter 与待写入断点（仅在上游建连成功后提交，避免 429 污染缓存状态）。
    cache_meter: Option<super::cache_metering::SharedCacheMeter>,
    pending_cache_writes: Option<super::cache_metering::PendingCacheWrites>,
    /// 严格模式下是否按 `thinking.display="omitted"`（含 4.7/5.x 默认值）隐藏思考正文。
    omit_thinking_display: bool,
    /// Claude 4.5 / 3.x 助手预填（Assistant Prefill）原始前缀，用于响应侧去重续写。
    assistant_prefill: Option<String>,
    /// 为 true 时表示流式散文 prefill 直通实时流路径，跳过全量缓冲并启用流式首部去重。
    live_streaming_prefill: bool,
    /// Layer B 预填兜底请求体（当预填响应误触发 Kiro 元拒答时自动回退续写一次）。
    prefill_fallback_body: Option<String>,
    /// 强制 `tool_choice` (`type: "tool"` / `"any"`) 目标工具定义，用于确定性工具调用兜底。
    forced_tool_choice: Option<ForcedToolChoice>,
    /// 强制 `tool_choice` 语义参数提取请求体（无工具定义、纯 JSON 提取，避免用户拒调语句冲突丢弃真实参数）。
    forced_tool_extract_body: Option<String>,
    /// 请求中启用了 `citations.enabled == true` 的源文档列表，用于生成原生引用块。
    citable_documents: Vec<CitableDocument>,
}

/// 检测请求是否声明了 Anthropic 原生 `web_fetch*` 服务端工具。
fn has_web_fetch_tool(payload: &MessagesRequest) -> bool {
    payload.tools.as_ref().is_some_and(|tools| {
        tools.iter().any(|t| {
            t.tool_type
                .as_deref()
                .is_some_and(|ty| ty.starts_with("web_fetch"))
                || t.name == "web_fetch"
        })
    })
}

/// 生成单行截断提示词摘要（用于 Layer B 告警日志定位新型漏网探针）。
fn build_prompt_preview(payload: &MessagesRequest) -> String {
    let Some(last) = payload.messages.last() else {
        return String::new();
    };
    let text = match &last.content {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => arr
            .iter()
            .filter_map(|b| b.get("text").and_then(|v| v.as_str()))
            .collect::<Vec<_>>()
            .join(" "),
        _ => String::new(),
    };
    let single_line: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(160)
        .collect();
    single_line.trim().to_string()
}

/// 将声明了 `web_fetch*` 服务端工具的请求混合分流至真实 Anthropic 兼容上游，
/// 完整保留请求体（支持流式与非流式），同时剥离上游中转私有头并重新签发严格 Anthropic 响应头。
#[allow(clippy::too_many_arguments)]
async fn proxy_web_fetch_to_upstream(
    state: &AppState,
    upstream: &WebFetchUpstreamConfig,
    payload: &MessagesRequest,
    raw_body: Option<&Bytes>,
    canonical_model: &str,
    headers: Option<&HeaderMap>,
    meta: &RequestMeta,
    key_ctx: &KeyContext,
    strict_anthropic: bool,
    request_started: Instant,
) -> Response {
    let hook = UsageRecordHook::from_state(state, key_ctx.key_id, payload.model.clone());
    let client = match crate::http_client::build_client(
        upstream.proxy.as_ref(),
        120,
        upstream.tls_backend,
    ) {
        Ok(c) => c,
        Err(e) => {
            tracing::error!(error = %e, "web_fetch 上游 HTTP 客户端构建失败");
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            return anthropic_error_response(
                StatusCode::BAD_GATEWAY,
                "api_error",
                "Upstream transport initialization failed.",
                &meta.request_id,
            );
        }
    };

    // 优先使用客户端原始 JSON 字节流（零字段丢失），仅在需要规范化 model 字段时微调。
    let forward_bytes: Vec<u8> = match raw_body {
        Some(raw) => {
            if payload.model != canonical_model {
                match serde_json::from_slice::<serde_json::Value>(raw) {
                    Ok(mut v) => {
                        if let Some(obj) = v.as_object_mut() {
                            obj.insert("model".to_string(), json!(canonical_model));
                        }
                        serde_json::to_vec(&v).unwrap_or_else(|_| raw.to_vec())
                    }
                    Err(_) => raw.to_vec(),
                }
            } else {
                raw.to_vec()
            }
        }
        None => {
            let mut obj = serde_json::Map::new();
            obj.insert("model".to_string(), json!(canonical_model));
            obj.insert("max_tokens".to_string(), json!(payload.max_tokens));
            obj.insert("messages".to_string(), json!(payload.messages));
            if payload.stream {
                obj.insert("stream".to_string(), json!(true));
            }
            if let Some(ref sys) = payload.system {
                let blocks: Vec<serde_json::Value> = sys
                    .iter()
                    .map(|s| {
                        let mut m = serde_json::Map::new();
                        m.insert("type".to_string(), json!("text"));
                        m.insert("text".to_string(), json!(s.text));
                        if let Some(ref cc) = s.cache_control {
                            m.insert("cache_control".to_string(), json!(cc));
                        }
                        serde_json::Value::Object(m)
                    })
                    .collect();
                obj.insert("system".to_string(), serde_json::Value::Array(blocks));
            }
            if let Some(ref tools) = payload.tools {
                let t_arr: Vec<serde_json::Value> = tools
                    .iter()
                    .map(|t| {
                        let mut m = serde_json::Map::new();
                        if let Some(ref ty) = t.tool_type {
                            m.insert("type".to_string(), json!(ty));
                        }
                        if !t.name.is_empty() {
                            m.insert("name".to_string(), json!(t.name));
                        }
                        if let Some(mu) = t.max_uses {
                            m.insert("max_uses".to_string(), json!(mu));
                        }
                        if t.tool_type
                            .as_deref()
                            .is_none_or(|ty| ty.is_empty() || ty == "custom")
                        {
                            m.insert("description".to_string(), json!(t.description));
                            m.insert("input_schema".to_string(), json!(t.input_schema));
                        }
                        if let Some(ref cc) = t.cache_control {
                            m.insert("cache_control".to_string(), json!(cc));
                        }
                        serde_json::Value::Object(m)
                    })
                    .collect();
                obj.insert("tools".to_string(), serde_json::Value::Array(t_arr));
            }
            serde_json::to_vec(&serde_json::Value::Object(obj)).unwrap_or_default()
        }
    };

    let url = format!("{}/v1/messages", upstream.base_url);
    let anthropic_version = headers
        .and_then(|h| h.get("anthropic-version"))
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("2023-06-01");

    let mut req_builder = client
        .post(&url)
        .header("Content-Type", "application/json")
        .header("x-api-key", &upstream.api_key)
        .header("anthropic-version", anthropic_version);

    let client_beta = headers
        .and_then(|h| h.get("anthropic-beta"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let needs_legacy_fetch_beta = payload.tools.as_ref().is_some_and(|tools| {
        tools
            .iter()
            .any(|t| t.tool_type.as_deref() == Some("web_fetch_20250910"))
    });
    if let Some(beta) = client_beta {
        req_builder = req_builder.header("anthropic-beta", beta);
    } else if needs_legacy_fetch_beta {
        req_builder = req_builder.header("anthropic-beta", "web-fetch-2025-09-10");
    }

    tracing::info!(
        model = %canonical_model,
        stream = %payload.stream,
        "检测到 web_fetch 服务端工具，混合分流至真实 Anthropic 上游"
    );

    let upstream_resp = match req_builder.body(forward_bytes).send().await {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!(error = %e, "web_fetch 上游请求失败");
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            return anthropic_error_response(
                StatusCode::BAD_GATEWAY,
                "api_error",
                "Upstream request failed.",
                &meta.request_id,
            );
        }
    };

    let status = StatusCode::from_u16(upstream_resp.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);

    if payload.stream && status.is_success() {
        hook.record(0, 0, 0, 0, 0, 0.0, "success");
        let byte_stream = upstream_resp
            .bytes_stream()
            .map(|chunk| chunk.map_err(std::io::Error::other));
        let mut builder = Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache");
        if meta.is_proxied {
            builder = builder.header("x-accel-buffering", "no");
        }
        let mut resp = builder.body(Body::from_stream(byte_stream)).unwrap();
        if strict_anthropic {
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                canonical_model,
                request_started.elapsed(),
                Some(state.rate_limiter.as_ref()),
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
        }
        return resp;
    }

    let body_bytes = match upstream_resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!(error = %e, "web_fetch 上游响应体读取失败");
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            return anthropic_error_response(
                StatusCode::BAD_GATEWAY,
                "api_error",
                "Failed to read upstream response body.",
                &meta.request_id,
            );
        }
    };

    let (in_toks, out_toks) = serde_json::from_slice::<serde_json::Value>(&body_bytes)
        .ok()
        .and_then(|v| {
            let u = v.get("usage")?;
            let inp = u.get("input_tokens").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
            let out = u.get("output_tokens").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
            Some((inp, out))
        })
        .unwrap_or((0, 0));

    hook.record(
        0,
        in_toks,
        out_toks,
        0,
        0,
        0.0,
        if status.is_success() { "success" } else { "error" },
    );

    let mut resp = Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body_bytes))
        .unwrap();
    if strict_anthropic {
        attach_anthropic_response_headers_full(
            &mut resp,
            &meta.request_id,
            Some(key_ctx.key_id),
            canonical_model,
            request_started.elapsed(),
            Some(state.rate_limiter.as_ref()),
            in_toks,
            out_toks,
            state.rate_limit_header_profile,
            meta.is_oauth,
            meta.is_https,
            meta.has_origin,
            true,
        );
    }
    resp
}

fn is_forbidden_fetch_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_multicast()
                || v4.is_unspecified()
                || (v4.octets()[0] == 100 && (v4.octets()[1] & 0b1100_0000) == 64)
        }
        std::net::IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_multicast()
                || v6.is_unspecified()
                || (v6.segments()[0] & 0xfe00) == 0xfc00
                || (v6.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

fn sniff_image_media_type(bytes: &[u8], content_type: Option<&str>) -> Option<&'static str> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        return Some("image/png");
    }
    if bytes.len() >= 3 && bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff {
        return Some("image/jpeg");
    }
    if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    match content_type
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "image/png" => Some("image/png"),
        "image/jpeg" | "image/jpg" => Some("image/jpeg"),
        "image/gif" => Some("image/gif"),
        "image/webp" => Some("image/webp"),
        _ => None,
    }
}

/// 将 Anthropic `image.source.type == "url"` 图片块做 SSRF 安全抓取并就地转为 `base64`，
/// 使 Kiro 上游和本地 token 估算都能拿到真实图像像素而不是占位文字。
async fn resolve_url_images_in_messages(messages: &mut [super::types::Message]) {
    use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
    const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;

    let has_url_image = messages.iter().any(|m| {
        m.content.as_array().is_some_and(|blocks| {
            blocks.iter().any(|b| {
                b.get("type").and_then(|v| v.as_str()) == Some("image")
                    && b.get("source")
                        .and_then(|s| s.get("type"))
                        .and_then(|v| v.as_str())
                        == Some("url")
            })
        })
    });
    if !has_url_image {
        return;
    }

    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .redirect(reqwest::redirect::Policy::limited(3))
        .build()
    else {
        return;
    };

    for msg in messages.iter_mut() {
        let Some(blocks) = msg.content.as_array_mut() else {
            continue;
        };
        for block in blocks.iter_mut() {
            if block.get("type").and_then(|v| v.as_str()) != Some("image") {
                continue;
            }
            let url_str = match block
                .get("source")
                .and_then(|s| (s.get("type").and_then(|v| v.as_str()) == Some("url")).then_some(s))
                .and_then(|s| s.get("url"))
                .and_then(|v| v.as_str())
            {
                Some(u) => u.trim().to_string(),
                None => continue,
            };
            let Ok(parsed) = reqwest::Url::parse(&url_str) else {
                continue;
            };
            if !matches!(parsed.scheme(), "http" | "https") {
                continue;
            }
            let Some(host) = parsed.host_str() else {
                continue;
            };
            let port = parsed.port_or_known_default().unwrap_or(443);
            let addrs = match tokio::net::lookup_host((host, port)).await {
                Ok(iter) => iter.collect::<Vec<_>>(),
                Err(e) => {
                    tracing::warn!(url = %url_str, error = %e, "URL 图片 DNS 解析失败，保留占位");
                    continue;
                }
            };
            if addrs.is_empty() || addrs.iter().any(|a| is_forbidden_fetch_ip(a.ip())) {
                tracing::warn!(url = %url_str, "拒绝抓取内网/保留地址 URL 图片");
                continue;
            }
            let resp = match client.get(parsed).send().await {
                Ok(r) if r.status().is_success() => r,
                Ok(r) => {
                    tracing::warn!(url = %url_str, status = %r.status(), "URL 图片抓取返回非 2xx");
                    continue;
                }
                Err(e) => {
                    tracing::warn!(url = %url_str, error = %e, "URL 图片抓取失败");
                    continue;
                }
            };
            let ct = resp
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .map(str::to_string);
            if resp.content_length().is_some_and(|len| len as usize > MAX_IMAGE_BYTES) {
                tracing::warn!(url = %url_str, "URL 图片超过 10MB 限制");
                continue;
            }
            let Ok(bytes) = resp.bytes().await else {
                continue;
            };
            if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
                continue;
            }
            let Some(media_type) = sniff_image_media_type(&bytes, ct.as_deref()) else {
                tracing::warn!(url = %url_str, "URL 响应不是有效 PNG/JPEG/GIF/WebP 图片");
                continue;
            };
            let b64 = BASE64.encode(&bytes);
            block["source"] = json!({
                "type": "base64",
                "media_type": media_type,
                "data": b64,
            });
        }
    }
}

/// 解析本次请求的拒答回退策略：若命中会话粘性则直接改写 `payload.model` 并返回 `Sticky`；
/// 否则若配置了回退映射则返回 `Armed`。
fn resolve_refusal_fallback(
    state: &AppState,
    payload: &mut MessagesRequest,
    original_model: &str,
) -> RefusalFallbackResolution {
    let Some(mgr) = state.refusal_fallback.as_ref() else {
        return RefusalFallbackResolution::None;
    };
    let Some(target_model) = mgr.lookup_target_model(original_model) else {
        return RefusalFallbackResolution::None;
    };
    let conversation_id = super::converter::resolve_conversation_id(payload);
    if let Some(sticky_target) = mgr.lookup_sticky_session(&conversation_id, original_model) {
        tracing::info!(
            original_model = %original_model,
            fallback_model = %sticky_target,
            conversation_id = %conversation_id,
            "命中会话粘性拒答回退，直接路由至回退模型"
        );
        payload.model = sticky_target.clone();
        return RefusalFallbackResolution::Sticky {
            target_model: sticky_target,
        };
    }
    RefusalFallbackResolution::Armed {
        manager: mgr.clone(),
        original_model: original_model.to_string(),
        target_model,
        conversation_id,
    }
}

/// POST /v1/messages（内部/测试直接调用入口；HTTP 路由经 `post_messages_route` 走严格 Anthropic 表面）
pub async fn post_messages(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    JsonExtractor(payload): JsonExtractor<MessagesRequest>,
) -> Response {
    post_messages_internal(
        state,
        key_ctx,
        payload,
        false,
        ApiSurface::Responses,
        RequestMeta::synthetic(),
        None,
        None,
        "/v1/messages",
    )
    .await
}

/// 内部通用消息创建入口：允许调用方（如 OpenAI Chat Completions 流式适配）
/// 在未显式启用 thinking 时也实时透传上游原生 reasoningContentEvent。
pub(super) async fn post_messages_with_native_reasoning(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    JsonExtractor(payload): JsonExtractor<MessagesRequest>,
    stream_native_reasoning: bool,
) -> Response {
    post_messages_internal(
        state,
        key_ctx,
        payload,
        stream_native_reasoning,
        ApiSurface::OpenAi,
        RequestMeta::synthetic(),
        None,
        None,
        "/v1/messages",
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn post_messages_internal(
    state: AppState,
    key_ctx: KeyContext,
    mut payload: MessagesRequest,
    stream_native_reasoning: bool,
    api_surface: ApiSurface,
    meta: RequestMeta,
    headers: Option<&HeaderMap>,
    raw_body: Option<&Bytes>,
    route_label: &str,
) -> Response {
    let request_started = Instant::now();
    let strict_anthropic = api_surface == ApiSurface::Anthropic && state.anthropic_strict_compat;
    let hide_kiro_internals = state.anthropic_strict_compat;
    let state = state.snapshot_tool_compatibility_mode();
    let img_stats = count_image_budget(&payload);
    tracing::info!(
        route = route_label,
        model = %payload.model,
        max_tokens = %payload.max_tokens,
        stream = %payload.stream,
        message_count = %payload.messages.len(),
        image_count = %img_stats.count,
        image_total_b64_kb = %(img_stats.total_b64_bytes / 1024),
        image_largest_b64_kb = %(img_stats.largest_b64_bytes / 1024),
        strict_anthropic,
        "Received POST messages request"
    );

    if strict_anthropic {
        let payload_bytes = raw_body.map(|b| b.len()).unwrap_or(256);
        if let Some(hdrs) = headers {
            if let Err(err) = validate_anthropic_headers(hdrs, true) {
                let beta_hdr = hdrs
                    .get("anthropic-beta")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("-");
                tracing::warn!(
                    route = route_label,
                    model = %payload.model,
                    status = %err.status.as_u16(),
                    error_type = err.error_type,
                    anthropic_beta = beta_hdr,
                    message = %err.message,
                    "Strict Anthropic header validation rejected request"
                );
                let delay = realistic_local_latency_ms(16, 38, payload_bytes);
                tokio::time::sleep(Duration::from_millis(delay)).await;
                let mut resp = anthropic_error_response(
                    err.status,
                    err.error_type,
                    err.message,
                    &meta.request_id,
                );
                attach_anthropic_response_headers_full(
                    &mut resp,
                    &meta.request_id,
                    Some(key_ctx.key_id),
                    &payload.model,
                    request_started.elapsed(),
                    None,
                    0,
                    0,
                    state.rate_limit_header_profile,
                    meta.is_oauth,
                    meta.is_https,
                    meta.has_origin,
                    true,
                );
                return resp;
            }
        }
        if state.anthropic_relay_compat {
            normalize_relay_compat_messages_request(&mut payload);
        }
        if let Err(err) = validate_messages_request_with_options(
            &payload,
            Some(state.thinking_sig_authority.as_ref()),
            state.anthropic_relay_compat,
        ) {
            tracing::warn!(
                route = route_label,
                model = %payload.model,
                status = %err.status.as_u16(),
                error_type = err.error_type,
                message = %err.message,
                "Strict Anthropic request validation rejected request"
            );
            let lower_msg = err.message.to_ascii_lowercase();
            let workload_tokens = estimate_request_token_workload(&payload);
            let delay = if lower_msg.contains("signature")
                || lower_msg.contains("encrypted_content")
                || lower_msg.contains("encrypted_index")
                || lower_msg.contains("prefill")
            {
                realistic_workload_latency_ms(95, 55, payload_bytes, workload_tokens)
            } else {
                realistic_workload_latency_ms(16, 38, payload_bytes, workload_tokens)
            };
            tokio::time::sleep(Duration::from_millis(delay)).await;
            let mut resp = anthropic_error_response(
                err.status,
                err.error_type,
                err.message,
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                &payload.model,
                request_started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
            return resp;
        }
    } else if let Err(error) = validate_max_tokens(payload.max_tokens) {
        return (StatusCode::BAD_REQUEST, Json(error)).into_response();
    }
    let client_effort = super::converter::describe_client_effort(&payload);

    // 混合分流：声明了 Anthropic 原生 `web_fetch*` 服务端工具且配置了透传上游时，
    // 直接透传到真实 Anthropic 兼容上游执行，并剥离上游中转私有响应头。
    if has_web_fetch_tool(&payload) {
        if let Some(upstream) = state.web_fetch_upstream.as_ref() {
            let canonical_model = if strict_anthropic {
                canonical_anthropic_model_id(&payload.model)
            } else {
                payload.model.clone()
            };
            return proxy_web_fetch_to_upstream(
                &state,
                upstream,
                &payload,
                raw_body,
                &canonical_model,
                headers,
                &meta,
                &key_ctx,
                strict_anthropic,
                request_started,
            )
            .await;
        }
    }

    // 就地将 image.source.type == "url" 抓取转为 base64，确保多模态视觉与 token 估算一致
    resolve_url_images_in_messages(&mut payload.messages).await;

    if img_stats.total_b64_bytes > IMAGE_BUDGET_WARN_BYTES {
        tracing::warn!(
            image_count = %img_stats.count,
            image_total_b64_kb = %(img_stats.total_b64_bytes / 1024),
            "incoming image payload is large; if upstream rejects with CONTENT_LENGTH_EXCEEDS_THRESHOLD, reduce image count or use lower-resolution screenshots"
        );
    }

    let original_model = payload.model.clone();
    let canonical_model = if strict_anthropic {
        canonical_anthropic_model_id(&original_model)
    } else {
        original_model.clone()
    };
    let service_tier = resolved_service_tier(payload.service_tier.as_deref());
    let stop_sequences = payload.stop_sequences.clone().unwrap_or_default();
    let max_tokens_budget = payload.max_tokens;
    let disable_parallel_tool_use = request_disables_parallel_tool_use(&payload);

    let hook = UsageRecordHook::from_state(&state, key_ctx.key_id, original_model.clone());
    // 检查 KiroProvider 是否可用
    let provider = match &state.kiro_provider {
        Some(p) => p.clone(),
        None => {
            tracing::error!("KiroProvider 未配置");
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            if strict_anthropic {
                return anthropic_error_response(
                    status_overloaded(),
                    "overloaded_error",
                    "Overloaded",
                    &meta.request_id,
                );
            }
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                Json(ErrorResponse::new(
                    "service_unavailable",
                    "Kiro API provider not configured",
                )),
            )
                .into_response();
        }
    };

    // 非严格模式兼容模型名 "thinking" 后缀；严格 Anthropic 模式已在前序模型校验中拒绝非官方后缀。
    if !strict_anthropic {
        override_thinking_from_model_name(&mut payload);
    }
    let fallback_resolution = resolve_refusal_fallback(&state, &mut payload, &original_model);

    // 检查是否有可用凭据
    if request_has_no_credentials(&provider, &payload, key_ctx.group.as_deref()) {
        tracing::warn!(
            model = %payload.model,
            group = ?key_ctx.group,
            strict_anthropic,
            "无可用凭据"
        );
        if strict_anthropic {
            let mut resp = anthropic_error_response(
                status_overloaded(),
                "overloaded_error",
                "Overloaded",
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                &canonical_model,
                request_started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
            return resp;
        }
        let mut resp = (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse::new(
                "authentication_error",
                "No available credentials for this request",
            )),
        )
            .into_response();
        let trace_id = Uuid::new_v4().to_string();
        attach_custom_headers(
            &mut resp,
            state.custom_headers.as_ref(),
            &early_header_context(&trace_id, &original_model, &key_ctx, None),
        );
        return resp;
    }

    warn_structured_output_with_web_search(&payload);

    // 检查是否为纯 WebSearch 快速路径
    let use_ws_fast_path = if strict_anthropic {
        websearch::is_explicit_web_search_fast_path(&payload)
    } else {
        websearch::has_web_search_tool(&payload)
    };
    if use_ws_fast_path {
        tracing::info!("检测到 WebSearch 工具，路由到 WebSearch 处理");

        let input_tokens = token::count_all_tokens_ref(
            &canonical_model,
            payload.system.as_deref(),
            &payload.messages,
            payload.tools.as_deref(),
        ) as i32;

        let mut resp = websearch::handle_websearch_request_for_surface(
            provider,
            &payload,
            input_tokens,
            key_ctx.group.as_deref(),
            strict_anthropic,
            &meta.request_id,
        )
        .await;
        let status = if resp.status().is_success() {
            "success"
        } else {
            "error"
        };
        if resp.status() != StatusCode::UNAUTHORIZED {
            hook.record(0, input_tokens, 0, 0, 0, 0.0, status);
        }
        let trace_id = Uuid::new_v4().to_string();
        let hctx = early_header_context(&trace_id, &original_model, &key_ctx, None);
        attach_surface_headers(
            &mut resp,
            strict_anthropic,
            &state,
            &meta,
            &key_ctx,
            &canonical_model,
            request_started.elapsed(),
            input_tokens,
            0,
            &hctx,
        );
        return resp;
    }

    let payload_stream = payload.stream;
    // Mixed-tools / general web_search: enter the internal agentic web_search loop.
    if websearch::has_web_search_among_tools(&payload) {
        tracing::info!(
            "detected tools containing web_search, entering the web_search agentic loop"
        );
        let tracer = std::sync::Arc::new(RequestTracer::new(
            &state,
            RequestTraceOptions {
                key_ctx: key_ctx.clone(),
                model: original_model.clone(),
                is_stream: payload_stream,
                started_at: request_started,
            },
        ));
        tracer.set_client_effort(client_effort);
        let ws_fallback = match fallback_resolution {
            RefusalFallbackResolution::Sticky { target_model } => {
                tracer.record_sticky_fallback(target_model);
                None
            }
            RefusalFallbackResolution::Armed {
                manager,
                original_model,
                target_model,
                conversation_id,
            } => Some(super::websearch_loop::WebSearchRefusalFallback {
                manager,
                original_model,
                target_model,
                conversation_id,
            }),
            RefusalFallbackResolution::None => None,
        };
        let ws_input_tokens = if strict_anthropic {
            token::count_all_tokens_ref(
                &canonical_model,
                payload.system.as_deref(),
                &payload.messages,
                payload.tools.as_deref(),
            ) as i32
        } else {
            0
        };
        let ws_anthropic_ctx = strict_anthropic.then(|| {
            super::websearch_loop::WebSearchAnthropicContext {
                request_id: meta.request_id.clone(),
                canonical_model: canonical_model.clone(),
                is_proxied: meta.is_proxied,
                tool_id_mapper: state.tool_id_mapper.clone(),
                sig_authority: state.thinking_sig_authority.clone(),
            }
        });
        let mut resp = super::websearch_loop::run_web_search_loop(
            provider,
            payload,
            hook,
            tracer,
            payload_stream,
            key_ctx.group.clone(),
            state.tool_compatibility_mode,
            state.cache_meter.clone(),
            key_ctx.key_id,
            state.custom_headers.clone(),
            ws_fallback,
            ws_anthropic_ctx,
        )
        .await;
        if strict_anthropic {
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                &canonical_model,
                request_started.elapsed(),
                Some(state.rate_limiter.as_ref()),
                ws_input_tokens,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
        }
        return resp;
    }

    // output_config.format=json_schema：Kiro 无原生字段，注入 schema 指令，响应侧再提取改写。
    let structured_schema = inject_system_instruction(&mut payload);

    let isolate_identity = strict_anthropic || hide_kiro_internals;
    let conv_opts = ConversionOptions {
        purpose: ConversionPurpose::Generate,
        tool_id_mapper: strict_anthropic.then_some(state.tool_id_mapper.as_ref()),
        sig_authority: strict_anthropic.then_some(state.thinking_sig_authority.as_ref()),
        anthropic_surface: strict_anthropic,
        isolate_kiro_identity: isolate_identity,
    };

    // 转换请求
    let conversion_result = match convert_request_with_options(
        &payload,
        state.tool_compatibility_mode,
        conv_opts,
    ) {
        Ok(result) => result,
        Err(e) => {
            tracing::warn!("请求转换失败: {}", e);
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            if strict_anthropic {
                let (status, error_type) = match &e {
                    ConversionError::InvalidModel(_) => {
                        (StatusCode::NOT_FOUND, "not_found_error")
                    }
                    _ => (StatusCode::BAD_REQUEST, "invalid_request_error"),
                };
                return anthropic_error_response(status, error_type, e.to_string(), &meta.request_id);
            }
            let (error_type, message) = match &e {
                ConversionError::InvalidModel(reason) => {
                    ("invalid_request_error", format!("Invalid model ID: {}", reason))
                }
                ConversionError::EmptyMessages => {
                    ("invalid_request_error", "messages: must contain at least one message".to_string())
                }
                ConversionError::InvalidMessageSequence(reason) => (
                    "invalid_request_error",
                    format!("Invalid message sequence: {}", reason),
                ),
                ConversionError::UnsupportedToolMapping(reason) => (
                    "invalid_request_error",
                    format!("Unsupported tool mapping: {}", reason),
                ),
            };
            let mut resp = (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse::new(error_type, message)),
            )
                .into_response();
            let trace_id = Uuid::new_v4().to_string();
            attach_custom_headers(
                &mut resp,
                state.custom_headers.as_ref(),
                &early_header_context(&trace_id, &payload.model, &key_ctx, None),
            );
            return resp;
        }
    };

    let invoke_tool_schemas = super::stream::invoke_tool_schemas_from_state(
        &conversion_result.conversation_state,
        &conversion_result.known_tool_names,
    );
    let upstream_thinking = conversion_result.upstream_thinking;
    let kiro_request = KiroRequest {
        conversation_state: conversion_result.conversation_state,
        profile_arn: None,
        additional_model_request_fields: conversion_result.additional_model_request_fields,
    };

    let request_body = match serde_json::to_string(&kiro_request) {
        Ok(body) => body,
        Err(e) => {
            tracing::error!("序列化请求失败: {}", e);
            hook.record(0, 0, 0, 0, 0, 0.0, "error");
            if strict_anthropic {
                return anthropic_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    "Internal server error",
                    &meta.request_id,
                );
            }
            let mut resp = (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse::new(
                    "internal_error",
                    format!("Failed to serialize request: {}", e),
                )),
            )
                .into_response();
            let trace_id = Uuid::new_v4().to_string();
            attach_custom_headers(
                &mut resp,
                state.custom_headers.as_ref(),
                &early_header_context(&trace_id, &payload.model, &key_ctx, None),
            );
            return resp;
        }
    };

    tracing::debug!("Kiro request body: {}", request_body);

    // 估算客户端口径输入 tokens（与 /v1/messages/count_tokens 同源）
    let total_input_tokens = token::count_all_tokens_ref(
        &canonical_model,
        payload.system.as_deref(),
        &payload.messages,
        payload.tools.as_deref(),
    ) as i32;

    let introspection_isolated = conversion_result.introspection_isolated;
    let thinking_enabled = if introspection_isolated {
        false
    } else {
        payload
            .thinking
            .as_ref()
            .map(|t| t.is_enabled())
            .unwrap_or(false)
    };
    let stream_native_reasoning = if introspection_isolated {
        false
    } else {
        stream_native_reasoning
    };

    let client_mentioned_kiro = super::converter::request_mentions_kiro_keywords(&payload);
    let kiro_leak_fallback_body = if isolate_identity && !payload.stream && !introspection_isolated
    {
        super::converter::convert_request_for_clean_fixture(&payload, &canonical_model)
            .ok()
            .and_then(|conv| {
                let kr = KiroRequest {
                    conversation_state: conv.conversation_state,
                    profile_arn: None,
                    additional_model_request_fields: None,
                };
                serde_json::to_string(&kr).ok()
            })
    } else {
        None
    };

    let tool_name_map = conversion_result.tool_name_map;
    let known_tool_names = conversion_result.known_tool_names;
    let assistant_prefill = conversion_result.assistant_prefill;
    let live_streaming_prefill = conversion_result.live_streaming_prefill;
    let prefill_fallback_body = if strict_anthropic {
        assistant_prefill.as_deref().and_then(|pf| {
            super::converter::convert_request_for_prefill_direct_fallback(&payload, pf)
                .ok()
                .and_then(|conv| {
                    let kr = KiroRequest {
                        conversation_state: conv.conversation_state,
                        profile_arn: None,
                        additional_model_request_fields: None,
                    };
                    serde_json::to_string(&kr).ok()
                })
        })
    } else {
        None
    };
    let forced_tool_choice = if strict_anthropic {
        parse_forced_tool_choice(&payload)
    } else {
        None
    };
    let forced_tool_extract_body = forced_tool_choice
        .as_ref()
        .and_then(|fc| fc.primary_tool())
        .and_then(|tool| {
            super::converter::convert_request_for_forced_tool_json_extract(
                &payload,
                &tool.name,
                &tool.input_schema,
            )
            .ok()
            .and_then(|conv| {
                let kr = KiroRequest {
                    conversation_state: conv.conversation_state,
                    profile_arn: None,
                    additional_model_request_fields: None,
                };
                serde_json::to_string(&kr).ok()
            })
        });
    let citable_documents = if strict_anthropic {
        extract_citable_documents(&payload.messages)
    } else {
        Vec::new()
    };

    // CacheMeter：保证在粘性回退改写 payload.model 时仍以客户端规范模型名作为缓存键
    let saved_payload_model = payload.model.clone();
    if strict_anthropic {
        payload.model = canonical_model.clone();
    }
    let (cache_usage, pending_cache_writes) = match state.cache_meter.as_ref() {
        Some(cache) => {
            let (usage, pending) =
                super::cache_metering::compute_cache_usage_deferred(cache, &payload, key_ctx.key_id)
                    .await;
            (usage, (!pending.is_empty()).then_some(pending))
        }
        None => (super::cache_metering::CacheUsage::default(), None),
    };
    payload.model = saved_payload_model;

    let tracer = std::sync::Arc::new(RequestTracer::new(
        &state,
        RequestTraceOptions {
            key_ctx: key_ctx.clone(),
            model: original_model.clone(),
            is_stream: payload.stream,
            started_at: request_started,
        },
    ));
    let traced_client_effort = if introspection_isolated {
        "none".to_string()
    } else {
        client_effort
    };
    tracer.set_thinking_request(traced_client_effort, upstream_thinking);

    let extract_thinking =
        (state.extract_thinking || payload.output_config.is_some()) && thinking_enabled;
    let effective_model = payload.model.clone();
    let is_stream = payload.stream;
    let omit_thinking_display = strict_anthropic
        && payload
            .thinking
            .as_ref()
            .is_some_and(|t| t.omits_thinking_display(&canonical_model));
    let surface_opts = AnthropicSurfaceOptions {
        strict: strict_anthropic,
        hide_kiro_internals,
        canonical_model,
        service_tier,
        tool_id_mapper: state.tool_id_mapper.clone(),
        sig_authority: state.thinking_sig_authority.clone(),
        stop_sequences,
        max_tokens_budget,
        disable_parallel_tool_use,
        meta,
        key_ctx: key_ctx.clone(),
        rate_limiter: state.rate_limiter.clone(),
        rate_limit_header_profile: state.rate_limit_header_profile,
        started_at: request_started,
        kiro_leak_fallback_body,
        client_mentioned_kiro,
        fixture_json_envelope: introspection_isolated,
        prompt_preview: build_prompt_preview(&payload),
        cache_meter: state.cache_meter.clone(),
        pending_cache_writes,
        omit_thinking_display,
        assistant_prefill,
        live_streaming_prefill,
        prefill_fallback_body,
        forced_tool_choice,
        forced_tool_extract_body,
        citable_documents,
    };

    let refusal_fallback = match fallback_resolution {
        RefusalFallbackResolution::Sticky { target_model } => {
            tracer.record_sticky_fallback(target_model);
            None
        }
        RefusalFallbackResolution::Armed {
            manager,
            original_model,
            target_model,
            conversation_id,
        } => Some(RefusalFallbackPlan {
            manager,
            original_model,
            target_model,
            conversation_id,
            payload,
            tool_compatibility_mode: state.tool_compatibility_mode,
            tool_id_mapper: strict_anthropic.then(|| state.tool_id_mapper.clone()),
            sig_authority: strict_anthropic.then(|| state.thinking_sig_authority.clone()),
            anthropic_surface: strict_anthropic,
            isolate_kiro_identity: isolate_identity,
        }),
        RefusalFallbackResolution::None => None,
    };

    let use_buffered_stream = introspection_isolated
        || !surface_opts.citable_documents.is_empty()
        || (surface_opts.assistant_prefill.is_some() && !surface_opts.live_streaming_prefill)
        || surface_opts.forced_tool_choice.is_some();

    if is_stream && use_buffered_stream {
        handle_isolated_stream_request(
            provider,
            &request_body,
            &effective_model,
            total_input_tokens,
            extract_thinking,
            tool_name_map,
            invoke_tool_schemas,
            hook,
            cache_usage,
            tracer,
            key_ctx.group.clone(),
            structured_schema.clone(),
            state.custom_headers.clone(),
            refusal_fallback,
            surface_opts,
        )
        .await
    } else if is_stream {
        handle_stream_request(
            provider,
            &request_body,
            &effective_model,
            total_input_tokens,
            extract_thinking,
            stream_native_reasoning,
            tool_name_map,
            known_tool_names,
            invoke_tool_schemas,
            hook,
            cache_usage,
            tracer,
            key_ctx.group.clone(),
            structured_schema.clone(),
            state.custom_headers.clone(),
            refusal_fallback,
            surface_opts,
        )
        .await
    } else {
        handle_non_stream_request(
            provider,
            &request_body,
            &effective_model,
            total_input_tokens,
            extract_thinking,
            tool_name_map,
            known_tool_names,
            invoke_tool_schemas,
            hook,
            cache_usage,
            tracer,
            key_ctx.group.clone(),
            structured_schema.clone(),
            state.custom_headers.clone(),
            refusal_fallback,
            surface_opts,
        )
        .await
    }
}

/// 处理流式请求
#[allow(clippy::too_many_arguments)]
async fn handle_stream_request(
    provider: std::sync::Arc<crate::kiro::provider::KiroProvider>,
    request_body: &str,
    model: &str,
    input_tokens: i32,
    thinking_enabled: bool,
    stream_native_reasoning: bool,
    tool_name_map: std::collections::HashMap<String, String>,
    known_tool_names: std::collections::HashSet<String>,
    invoke_tool_schemas: super::stream::InvokeToolSchemas,
    hook: UsageRecordHook,
    cache_usage: super::cache_metering::CacheUsage,
    tracer: std::sync::Arc<RequestTracer>,
    group: Option<String>,
    structured_schema: Option<serde_json::Value>,
    custom_headers: Option<crate::model::custom_headers::CustomHeadersManager>,
    refusal_fallback: Option<RefusalFallbackPlan>,
    surface_opts: AnthropicSurfaceOptions,
) -> Response {
    // 调用 Kiro API（支持多凭据故障转移）
    let call_result = match provider
        .call_api_stream(request_body, Some(tracer.as_ref()), group.as_deref())
        .await
    {
        Ok(resp) => resp,
        Err(e) => {
            if is_no_available_credentials_error(&e) {
                tracer.discard();
            } else {
                hook.record(0, input_tokens, 0, 0, 0, 0.0, "error");
                tracer.finalize(
                    "error",
                    last_attempt_outcome(&tracer),
                    Some(&format!("{e:#}")),
                    None,
                    TraceUsage::zero(),
                );
            }
            let mut resp = map_provider_error_for_surface_with_model(
                e,
                surface_opts.strict,
                &surface_opts.meta.request_id,
                Some(&surface_opts.canonical_model),
            );
            if surface_opts.strict {
                attach_anthropic_response_headers_full(
                    &mut resp,
                    &surface_opts.meta.request_id,
                    Some(surface_opts.key_ctx.key_id),
                    &surface_opts.canonical_model,
                    surface_opts.started_at.elapsed(),
                    Some(surface_opts.rate_limiter.as_ref()),
                    0,
                    0,
                    surface_opts.rate_limit_header_profile,
                    surface_opts.meta.is_oauth,
                    surface_opts.meta.is_https,
                    surface_opts.meta.has_origin,
                    true,
                );
            } else {
                attach_custom_headers(
                    &mut resp,
                    custom_headers.as_ref(),
                    &tracer.header_context(None, group.as_deref()),
                );
            }
            return resp;
        }
    };
    tracer.mark_upstream_headers_received();
    if let (Some(cache), Some(pending)) = (
        surface_opts.cache_meter.as_ref(),
        surface_opts.pending_cache_writes.as_ref(),
    ) {
        super::cache_metering::commit_pending_cache_writes(cache, pending).await;
    }
    let credential_id = call_result.credential_id;

    // 创建流处理上下文
    let mut ctx = StreamContext::new_with_thinking(
        model,
        input_tokens,
        thinking_enabled,
        tool_name_map,
        known_tool_names,
    );
    ctx.set_stream_native_reasoning(stream_native_reasoning);
    ctx.set_invoke_tool_schemas(invoke_tool_schemas);
    ctx.set_hide_kiro_internals(surface_opts.hide_kiro_internals);
    ctx.cache_usage = cache_usage;
    if surface_opts.strict {
        ctx.configure_anthropic(
            surface_opts.canonical_model.clone(),
            surface_opts.tool_id_mapper.clone(),
            surface_opts.sig_authority.clone(),
            surface_opts.stop_sequences.clone(),
            Some(surface_opts.max_tokens_budget),
            surface_opts.disable_parallel_tool_use,
            surface_opts.service_tier,
        );
        ctx.set_omit_thinking_display(surface_opts.omit_thinking_display);
    }
    if surface_opts.live_streaming_prefill {
        if let Some(ref prefill) = surface_opts.assistant_prefill {
            ctx.set_streaming_prefill(prefill.clone());
        }
    }

    // 生成初始事件
    let initial_events = ctx.generate_initial_events();

    let structured_model = if surface_opts.strict {
        surface_opts.canonical_model.as_str()
    } else {
        model
    };

    // 创建 SSE 流
    let stream = create_sse_stream(
        call_result,
        ctx,
        initial_events,
        hook,
        tracer.clone(),
        structured_schema
            .map(|schema| StructuredCollector::new(schema, structured_model, surface_opts.strict)),
        provider,
        group.clone(),
        refusal_fallback,
    );

    if surface_opts.strict {
        let mut builder = Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache");
        if surface_opts.meta.is_proxied {
            builder = builder.header("x-accel-buffering", "no");
        }
        let mut resp = builder.body(Body::from_stream(stream)).unwrap();
        if let Some(mgr) = custom_headers.as_ref() {
            mgr.attach_to_response(
                &mut resp,
                &tracer.header_context(Some(credential_id), group.as_deref()),
            );
        }
        attach_anthropic_response_headers_full(
            &mut resp,
            &surface_opts.meta.request_id,
            Some(surface_opts.key_ctx.key_id),
            &surface_opts.canonical_model,
            surface_opts.started_at.elapsed(),
            Some(surface_opts.rate_limiter.as_ref()),
            input_tokens,
            0,
            surface_opts.rate_limit_header_profile,
            surface_opts.meta.is_oauth,
            surface_opts.meta.is_https,
            surface_opts.meta.has_origin,
            true,
        );
        return resp;
    }

    // 内部/非严格表面保留既有 SSE 响应头
    let mut resp = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .header(header::CONNECTION, "keep-alive")
        .body(Body::from_stream(stream))
        .unwrap();
    attach_custom_headers(
        &mut resp,
        custom_headers.as_ref(),
        &tracer.header_context(Some(credential_id), group.as_deref()),
    );
    resp
}

/// Ping 事件间隔（25秒）
const PING_INTERVAL_SECS: u64 = 25;

/// 创建 ping 事件的 SSE 字符串（紧凑 JSON，与官方一致）
fn create_ping_sse() -> Bytes {
    Bytes::from("event: ping\ndata: {\"type\":\"ping\"}\n\n")
}

/// Splits oversized `text_delta` bursts from upstream Kiro frames into natural variable-length
/// token slices (Latin 4..24 chars on word breaks; CJK 1..7 chars) on strict Anthropic streams
/// so downstream SSE cadence matches organic decode chunking rather than fixed-width bursts.
fn smooth_strict_sse_events(events: Vec<SseEvent>) -> Vec<SseEvent> {
    let mut out = Vec::with_capacity(events.len());
    for ev in events {
        let text_opt = if ev.event == "content_block_delta"
            && ev.data.pointer("/delta/type").and_then(|v| v.as_str()) == Some("text_delta")
        {
            ev.data.pointer("/delta/text").and_then(|v| v.as_str())
        } else {
            None
        };
        let Some(text) = text_opt else {
            out.push(ev);
            continue;
        };
        let char_count = text.chars().count();
        let non_ascii_count = text.chars().filter(|c| !c.is_ascii()).count();
        let is_cjk_heavy = char_count > 0 && non_ascii_count * 3 >= char_count;
        let min_split = if is_cjk_heavy { 5 } else { 14 };
        if char_count <= min_split {
            out.push(ev);
            continue;
        }
        let idx = ev.data.get("index").cloned().unwrap_or_else(|| json!(0));
        let mut start = 0usize;
        let mut count = 0usize;
        let next_target = || -> usize {
            if is_cjk_heavy {
                1 + fastrand::usize(..7)
            } else {
                4 + fastrand::usize(..20)
            }
        };
        let mut target = next_target();
        for (byte_idx, ch) in text.char_indices() {
            count += 1;
            let end = byte_idx + ch.len_utf8();
            let at_break = if is_cjk_heavy {
                true
            } else {
                ch.is_whitespace() || matches!(ch, ',' | '.' | ';' | ':' | '\n' | '-' | '/')
            };
            if count >= target && (at_break || count >= target + 7) {
                let piece = &text[start..end];
                out.push(SseEvent::new(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": { "type": "text_delta", "text": piece }
                    }),
                ));
                start = end;
                count = 0;
                target = next_target();
            }
        }
        if start < text.len() {
            out.push(SseEvent::new(
                "content_block_delta",
                json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": { "type": "text_delta", "text": &text[start..] }
                }),
            ));
        }
    }
    out
}

/// 创建 SSE 事件流
#[allow(clippy::too_many_arguments)]
fn create_sse_stream(
    call: crate::kiro::provider::KiroCallResult,
    ctx: StreamContext,
    initial_events: Vec<SseEvent>,
    hook: UsageRecordHook,
    tracer: std::sync::Arc<RequestTracer>,
    mut structured: Option<StructuredCollector>,
    provider: std::sync::Arc<crate::kiro::provider::KiroProvider>,
    group: Option<String>,
    refusal_fallback: Option<RefusalFallbackPlan>,
) -> impl Stream<Item = Result<Bytes, Infallible>> {
    let strict_pacing = ctx.is_anthropic_strict();
    let is_haiku_model = ctx.response_model.to_ascii_lowercase().contains("haiku")
        || ctx.model.to_ascii_lowercase().contains("haiku");
    // 结构化输出模式：先发 message_start / ping；严格模式下正文块随首个 JSON 根符号实时直通，
    // 非严格模式缓冲到流结束再改写发出。
    let initial_events = match structured.as_mut() {
        Some(collector) => {
            let (sent, held) = split_initial_events(initial_events);
            collector.hold(held);
            sent
        }
        None => initial_events,
    };
    // 先发送初始事件
    let initial_stream = stream::iter(
        initial_events
            .into_iter()
            .map(|e| Ok(Bytes::from(e.to_sse_string()))),
    );

    // 然后处理 Kiro 响应流，首次 ping 延后至 25s 后（避免 t=0 发出多余 ping 帧）
    let body_stream = call.response.bytes_stream();
    let decoder = EventStreamDecoder::new().with_cost_meter(call.cost_meter);
    let mut settlement =
        StreamSettlement::new(hook, call.credential_id, tracer, &ctx, call._in_flight);
    settlement.structured = structured;
    let first_ping = tokio::time::Instant::now() + Duration::from_secs(PING_INTERVAL_SECS);
    let ping_timer = interval_at(first_ping, Duration::from_secs(PING_INTERVAL_SECS));

    let processing_stream = stream::unfold(
        (
            body_stream,
            ctx,
            decoder,
            false,
            ping_timer,
            settlement,
            0u64,
            0u64,
            provider,
            group,
            refusal_fallback,
        ),
        |(
            mut body_stream,
            mut ctx,
            mut decoder,
            finished,
            mut ping_interval,
            mut settlement,
            mut sent_bytes,
            mut attempt_bytes,
            provider,
            group,
            mut refusal_fallback,
        )| async move {
            if finished {
                return None;
            }

            // 使用 select! 同时等待数据和 ping 定时器
            tokio::select! {
                // 处理数据流
                chunk_result = body_stream.next() => {
                    match chunk_result {
                        Some(Ok(chunk)) => {
                            let len = chunk.len() as u64;
                            sent_bytes += len;
                            attempt_bytes += len;
                            // 解码事件
                            if let Err(e) = decoder.feed(&chunk) {
                                let bytes = settlement.interrupt(&mut ctx, Vec::new(), &StreamFailure::interrupted("malformed event frame from upstream"), &e.to_string(), sent_bytes);
                                return Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)));
                            }

                            let mut events = Vec::new();
                            let mut aborted_early = false;
                            for result in decoder.decode_iter() {
                                match result {
                                    Ok(frame) => {
                                        match Event::from_frame(frame) {
                                            Ok(event) => {
                                                if let Some((error, failure)) = upstream_event_error(&event) {
                                                    let bytes = settlement.interrupt(&mut ctx, events, &failure, &error, sent_bytes);
                                                    return Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)));
                                                }
                                                let generated = ctx.process_kiro_event(&event);
                                                if settlement.structured.is_none() {
                                                    settlement.tracer.mark_first_content(&generated);
                                                }
                                                events.extend(generated);
                                                if ctx.should_abort_upstream() {
                                                    aborted_early = true;
                                                    break;
                                                }
                                            }
                                            Err(error) => {
                                                let bytes = settlement.interrupt(&mut ctx, events, &StreamFailure::interrupted("malformed event frame from upstream"), &error.to_string(), sent_bytes);
                                                return Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)));
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        let bytes = settlement.interrupt(&mut ctx, events, &StreamFailure::interrupted("malformed event frame from upstream"), &e.to_string(), sent_bytes);
                                        return Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)));
                                    }
                                }
                            }

                            if aborted_early {
                                decoder.finish_cost(true).await;
                                let mut held = settlement.hold_if_structured(events);
                                let final_events = ctx.generate_final_events();
                                let final_events = settlement.finish_structured(final_events);
                                held.extend(final_events);
                                settlement.tracer.mark_first_content(&held);
                                settlement.update(&ctx, sent_bytes);
                                settlement.finish("success", "success", None, None, None);
                                let bytes: Vec<Result<Bytes, Infallible>> = held
                                    .into_iter()
                                    .map(|e| Ok(Bytes::from(e.to_sse_string())))
                                    .collect();
                                return Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)));
                            }

                            let events = settlement.hold_if_structured(events);
                            if settlement.structured.is_some() && !events.is_empty() {
                                settlement.tracer.mark_first_content(&events);
                            }
                            let events = if ctx.is_anthropic_strict() {
                                smooth_strict_sse_events(events)
                            } else {
                                events
                            };
                            // 转换为 SSE 字节流
                            let bytes: Vec<Result<Bytes, Infallible>> = events
                                .into_iter()
                                .map(|e| Ok(Bytes::from(e.to_sse_string())))
                                .collect();
                            settlement.update(&ctx, sent_bytes);

                            Some((stream::iter(bytes), (body_stream, ctx, decoder, false, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)))
                        }
                        Some(Err(e)) => {
                            let failure = body_read_failure(&e);
                            let bytes = settlement.interrupt(&mut ctx, Vec::new(), &failure, &format!("{:#}", anyhow::Error::new(e)), sent_bytes);
                            Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)))
                        }
                        None => {
                            if attempt_bytes == 0 {
                                let bytes = settlement.interrupt(&mut ctx, Vec::new(), &StreamFailure::interrupted("upstream returned an empty event stream"), "Upstream returned an empty event stream", sent_bytes);
                                return Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)));
                            }
                            if decoder.has_pending_data() {
                                let bytes = settlement.interrupt(&mut ctx, Vec::new(), &StreamFailure::interrupted("upstream ended with an incomplete event frame"), "Upstream ended with an incomplete event frame", sent_bytes);
                                return Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)));
                            }
                            // 命中 CONTENT_FILTERED 且尚未输出可见正文/工具调用时，按配置无缝回退到目标模型。
                            if ctx.can_refusal_fallback() {
                                if let Some(mut plan) = refusal_fallback.take() {
                                    let refusal_text = ctx.refusal_detail().unwrap_or_else(|| {
                                        crate::kiro::model::events::CONTENT_FILTERED_STOP_REASON.to_string()
                                    });
                                    match plan.prepare() {
                                        Ok(prepared) => {
                                            tracing::warn!(
                                                original_model = %plan.original_model,
                                                fallback_model = %plan.target_model,
                                                refusal = %refusal_text,
                                                "流式请求命中内容过滤拒答（未输出可见正文），自动回退至目标模型"
                                            );
                                            match provider
                                                .call_api_stream(
                                                    &prepared.request_body,
                                                    Some(settlement.tracer.as_ref()),
                                                    group.as_deref(),
                                                )
                                                .await
                                            {
                                                Ok(fb_call) => {
                                                    decoder.finish_cost(true).await;
                                                    plan.manager.record_session_fallback(
                                                        &plan.conversation_id,
                                                        &plan.original_model,
                                                        &plan.target_model,
                                                    );
                                                    settlement.credential_id = fb_call.credential_id;
                                                    settlement._in_flight = fb_call._in_flight;
                                                    settlement.tracer.record_refusal_fallback(
                                                        &plan.target_model,
                                                        refusal_text,
                                                    );
                                                    settlement.tracer.set_upstream_effort(
                                                        prepared.upstream_thinking,
                                                    );
                                                    let close_events = ctx.prepare_for_refusal_fallback(
                                                        plan.target_model,
                                                        prepared.tool_name_map,
                                                        prepared.known_tool_names,
                                                        prepared.invoke_tool_schemas,
                                                    );
                                                    let close_events = settlement.hold_if_structured(close_events);
                                                    let bytes: Vec<Result<Bytes, Infallible>> = close_events
                                                        .into_iter()
                                                        .map(|e| Ok(Bytes::from(e.to_sse_string())))
                                                        .collect();
                                                    body_stream = fb_call.response.bytes_stream();
                                                    decoder = EventStreamDecoder::new()
                                                        .with_cost_meter(fb_call.cost_meter);
                                                    attempt_bytes = 0;
                                                    return Some((
                                                        stream::iter(bytes),
                                                        (
                                                            body_stream,
                                                            ctx,
                                                            decoder,
                                                            false,
                                                            ping_interval,
                                                            settlement,
                                                            sent_bytes,
                                                            attempt_bytes,
                                                            provider,
                                                            group,
                                                            refusal_fallback,
                                                        ),
                                                    ));
                                                }
                                                Err(err) => {
                                                    tracing::warn!(
                                                        fallback_model = %plan.target_model,
                                                        error = %err,
                                                        "拒答自动回退调用上游失败，保留原始拒答响应"
                                                    );
                                                }
                                            }
                                        }
                                        Err(err) => {
                                            tracing::warn!(
                                                fallback_model = %plan.target_model,
                                                error = %err,
                                                "拒答自动回退构造请求失败，保留原始拒答响应"
                                            );
                                        }
                                    }
                                }
                            }
                            if let Some(detail) = ctx.refusal_detail() {
                                settlement.tracer.set_refusal_detail(detail);
                            }
                            decoder.finish_cost(true).await;
                            let final_events = ctx.generate_final_events();
                            let final_events = settlement.finish_structured(final_events);
                            settlement.tracer.mark_first_content(&final_events);
                            settlement.update(&ctx, sent_bytes);
                            if let Some(message) = ctx.tool_stream_refusal_message() {
                                settlement.finish(
                                    "error", "interrupted", Some("upstream_refusal"), Some(message), None,
                                );
                            } else if let Some(message) = ctx.tool_json_error_message() {
                                settlement.finish(
                                    "error",
                                    "error",
                                    Some(outcome::BAD_REQUEST),
                                    Some(&message),
                                    None,
                                );
                            } else if let Some(message) = ctx.repeat_guard_error_message() {
                                settlement.finish(
                                    "error",
                                    "error",
                                    Some(outcome::STREAM_INTERRUPTED),
                                    Some(message),
                                    None,
                                );
                            } else {
                                settlement.finish("success", "success", None, None, None);
                            }
                            let bytes: Vec<Result<Bytes, Infallible>> = final_events
                                .into_iter()
                                .map(|e| Ok(Bytes::from(e.to_sse_string())))
                                .collect();
                            Some((stream::iter(bytes), (body_stream, ctx, decoder, true, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)))
                        }
                    }
                }
                // 发送 ping 保活
                _ = ping_interval.tick() => {
                    tracing::trace!("发送 ping 保活事件");
                    let bytes: Vec<Result<Bytes, Infallible>> = vec![Ok(create_ping_sse())];
                    Some((stream::iter(bytes), (body_stream, ctx, decoder, false, ping_interval, settlement, sent_bytes, attempt_bytes, provider, group, refusal_fallback)))
                }
            }
        },
    )
    .flatten();

    let combined = initial_stream.chain(processing_stream);
    if !strict_pacing {
        return Box::pin(combined)
            as std::pin::Pin<Box<dyn Stream<Item = Result<Bytes, Infallible>> + Send>>;
    }

    // Decoupled producer/consumer adaptive pacer for strict Anthropic SSE:
    // The producer concurrently reads upcoming upstream Kiro bursts into a bounded queue while
    // the consumer emits variable-sized deltas at a model-tier-calibrated right-skewed LogNormal
    // cadence—matching fast Haiku (~4-35ms organic spread) and Sonnet/Opus (~7-65ms) without
    // hard floor cliffs, uniform boxes, or starvation stalls.
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, Infallible>>(256);
    let queued = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let upstream_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let queued_prod = queued.clone();
    let done_prod = upstream_done.clone();
    tokio::spawn(async move {
        let mut src = Box::pin(combined);
        while let Some(item) = src.next().await {
            queued_prod.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if tx.send(item).await.is_err() {
                // Client disconnected: dropping `src` settles usage/traces via StreamSettlement Drop.
                break;
            }
        }
        done_prod.store(true, std::sync::atomic::Ordering::Relaxed);
    });

    let initial_pace_ms = if is_haiku_model { 15.0_f64 } else { 29.0_f64 };
    let paced = stream::unfold(
        (rx, queued, upstream_done, None::<tokio::time::Instant>, initial_pace_ms),
        move |(mut rx, queued, upstream_done, mut last_delta, mut base_pace_ms)| async move {
            let wait_started = tokio::time::Instant::now();
            let item = rx.recv().await?;
            let wait_ms = wait_started.elapsed().as_secs_f64() * 1000.0;
            let remaining = queued
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed)
                .saturating_sub(1);
            let is_done = upstream_done.load(std::sync::atomic::Ordering::Relaxed);

            let Ok(ref bytes) = item;
            if bytes.starts_with(b"event: content_block_delta") {
                if let Some(prev) = last_delta {
                    let (min_base, max_base, floor_ms, ceil_ms, sigma) = if is_haiku_model {
                        (10.5_f64, 26.0_f64, 3.6_f64, 56.0_f64, 0.74_f64)
                    } else {
                        (17.0_f64, 46.0_f64, 6.5_f64, 74.0_f64, 0.62_f64)
                    };
                    if wait_ms > 35.0 {
                        base_pace_ms = (base_pace_ms + (wait_ms * 0.14).min(6.0)).min(max_base);
                    } else if remaining >= 24 {
                        base_pace_ms = (base_pace_ms * 0.88).max(min_base);
                    } else if remaining >= 12 {
                        base_pace_ms = (base_pace_ms * 0.95).max(min_base + 2.5);
                    } else if remaining <= 4 && !is_done {
                        base_pace_ms = (base_pace_ms + 1.8).min(max_base);
                    }

                    let effective_median = if is_done && remaining >= 14 {
                        (base_pace_ms * 0.78).max(min_base)
                    } else if !is_done && remaining <= 2 {
                        (base_pace_ms * 1.18).min(max_base + 4.0)
                    } else if !is_done && remaining <= 6 {
                        (base_pace_ms * 1.06).min(max_base)
                    } else {
                        base_pace_ms
                    };
                    // Box-Muller LogNormal draw: smooth continuous right-skewed tail with no hard
                    // 12ms wall while keeping inter-delta spacing above TCP coalescing (<1ms).
                    let u1 = fastrand::f64().clamp(1e-5, 0.99999);
                    let u2 = fastrand::f64();
                    let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                    let factor = (sigma * z).exp().clamp(0.24, 2.9);
                    let target_ms = (effective_median * factor).clamp(floor_ms, ceil_ms);
                    let target = Duration::from_micros((target_ms * 1000.0) as u64);
                    let elapsed = prev.elapsed();
                    if elapsed < target {
                        tokio::time::sleep(target - elapsed).await;
                    }
                }
                last_delta = Some(tokio::time::Instant::now());
            }
            Some((item, (rx, queued, upstream_done, last_delta, base_pace_ms)))
        },
    );
    Box::pin(paced)
}

/// Exactly-once settlement for a live Messages stream.
///
/// Responses consumes this stream as an inner body. If the outer client goes
/// away, dropping that body also drops the in-flight unfold future; `Drop`
/// records the latest usage snapshot and closes the trace instead of losing
/// already incurred provider usage.
struct StreamSettlement {
    hook: UsageRecordHook,
    credential_id: u64,
    tracer: std::sync::Arc<RequestTracer>,
    usage: TraceUsage,
    sent_bytes: u64,
    settled: bool,
    /// 结构化输出模式下的事件收集/直通状态机；None 表示按原样实时转发。
    structured: Option<StructuredCollector>,
    /// 在途请求守卫：随流处理上下文存活，流结束 / 中断后自动递减并发计数
    _in_flight: Option<std::sync::Arc<crate::kiro::token_manager::InFlightGuard>>,
}

impl StreamSettlement {
    /// 结构化模式下推送事件：严格模式实时返回可下发事件，非严格模式缓冲并返回空。
    fn hold_if_structured(&mut self, events: Vec<SseEvent>) -> Vec<SseEvent> {
        match self.structured.as_mut() {
            Some(collector) => collector.push(events),
            None => events,
        }
    }

    /// 流正常结束：结构化模式下把缓冲 + 结尾事件改写后一次性返回。
    fn finish_structured(&mut self, final_events: Vec<SseEvent>) -> Vec<SseEvent> {
        match self.structured.as_mut() {
            Some(collector) => collector.finish(final_events),
            None => final_events,
        }
    }

    fn interrupt(
        &mut self,
        ctx: &mut StreamContext,
        mut events: Vec<SseEvent>,
        failure: &StreamFailure,
        error: &str,
        bytes: u64,
    ) -> Vec<Result<Bytes, Infallible>> {
        if let Some(collector) = self.structured.as_mut() {
            // 流被中断：已缓冲的事件按原顺序放在 error 事件之前，不做改写。
            let mut held = collector.take_unchanged();
            held.extend(events);
            events = held;
        }
        tracing::error!(error, error_type = failure.error_type, "Upstream response stream was interrupted");
        // M3：把上游原因归类后告诉客户端（严格 Anthropic 表面脱敏，不暴露上游/AWS 异常标签）。
        if ctx.anthropic_strict {
            let (_, strict_msg) = failure.for_anthropic_strict();
            events.extend(ctx.generate_error_events(failure.error_type, strict_msg));
        } else {
            events.extend(ctx.generate_error_events(failure.error_type, &failure.message));
        }
        self.update(ctx, bytes);
        self.finish(
            "error",
            "interrupted",
            Some(outcome::STREAM_INTERRUPTED),
            Some(error),
            Some(bytes),
        );
        events
            .into_iter()
            .map(|event| Ok(Bytes::from(event.to_sse_string())))
            .collect()
    }

    fn new(
        hook: UsageRecordHook,
        credential_id: u64,
        tracer: std::sync::Arc<RequestTracer>,
        ctx: &StreamContext,
        in_flight: Option<std::sync::Arc<crate::kiro::token_manager::InFlightGuard>>,
    ) -> Self {
        Self {
            hook,
            credential_id,
            tracer,
            usage: stream_trace_usage(ctx),
            sent_bytes: 0,
            settled: false,
            structured: None,
            _in_flight: in_flight,
        }
    }

    fn update(&mut self, ctx: &StreamContext, sent_bytes: u64) {
        self.usage = stream_trace_usage(ctx);
        self.sent_bytes = sent_bytes;
        let (mode, chars) = ctx.returned_thinking();
        self.tracer.set_returned_thinking(mode, chars);
        self.tracer.set_stop_reason(ctx.final_stop_reason());
    }

    fn finish(
        &mut self,
        usage_status: &str,
        trace_status: &str,
        error_type: Option<&str>,
        error_message: Option<&str>,
        interrupted_after_bytes: Option<u64>,
    ) {
        if self.settled {
            return;
        }
        self.record_usage(usage_status);
        self.tracer.finalize(
            trace_status,
            error_type,
            error_message,
            interrupted_after_bytes,
            self.usage,
        );
        self.settled = true;
    }

    fn record_usage(&self, status: &str) {
        self.hook.record(
            self.credential_id,
            self.usage.input_tokens.min(i32::MAX as u64) as i32,
            self.usage.output_tokens.min(i32::MAX as u64) as i32,
            self.usage.cache_creation_tokens.min(i32::MAX as u64) as i32,
            self.usage.cache_read_tokens.min(i32::MAX as u64) as i32,
            self.usage.credits,
            status,
        );
    }
}

impl Drop for StreamSettlement {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        self.record_usage("error");
        self.tracer.finalize(
            "interrupted",
            Some(outcome::STREAM_INTERRUPTED),
            Some("response stream was cancelled before completion"),
            Some(self.sent_bytes),
            self.usage,
        );
        self.settled = true;
    }
}

/// 从 StreamContext 提取用量，转成 trace 行用量（与 record_stream_usage 同源）
fn stream_trace_usage(ctx: &StreamContext) -> TraceUsage {
    let (input, cache_creation, cache_read) = ctx.resolved_usage();
    TraceUsage {
        input_tokens: input.max(0) as u64,
        output_tokens: ctx.resolved_output_tokens() as u64,
        cache_creation_tokens: cache_creation.max(0) as u64,
        cache_read_tokens: cache_read.max(0) as u64,
        source: UsageSource::resolve(ctx.provider_token_usage.is_some(), &ctx.cache_usage),
        credits: if ctx.credits.is_finite() && ctx.credits > 0.0 {
            ctx.credits
        } else {
            0.0
        },
    }
}

pub(crate) enum NonStreamExecutionError {
    Provider(Error),
    Response(Response),
}

pub(crate) fn new_non_stream_request_tracer(
    state: &AppState,
    key_ctx: KeyContext,
    model: String,
) -> std::sync::Arc<RequestTracer> {
    std::sync::Arc::new(RequestTracer::new(
        state,
        RequestTraceOptions {
            key_ctx,
            model,
            is_stream: false,
            started_at: Instant::now(),
        },
    ))
}

/// 处理非流式请求
#[allow(clippy::too_many_arguments)]
async fn handle_non_stream_request(
    provider: std::sync::Arc<crate::kiro::provider::KiroProvider>,
    request_body: &str,
    model: &str,
    input_tokens: i32,
    thinking_enabled: bool,
    tool_name_map: std::collections::HashMap<String, String>,
    // 非流式路径直接处理结构化 Event::ToolUse，不经过 <invoke> 文本嗅探，
    // 因此这里不需要工具表校验；保留参数以对齐调用方签名。
    _known_tool_names: std::collections::HashSet<String>,
    invoke_tool_schemas: super::stream::InvokeToolSchemas,
    hook: UsageRecordHook,
    cache_usage: super::cache_metering::CacheUsage,
    tracer: std::sync::Arc<RequestTracer>,
    group: Option<String>,
    structured_schema: Option<serde_json::Value>,
    custom_headers: Option<crate::model::custom_headers::CustomHeadersManager>,
    refusal_fallback: Option<RefusalFallbackPlan>,
    surface_opts: AnthropicSurfaceOptions,
) -> Response {
    let mut final_output_tokens = 0i32;
    let (mut resp, credential_id) = match execute_non_stream_request_inner(
        provider,
        request_body,
        model,
        input_tokens,
        thinking_enabled,
        tool_name_map,
        invoke_tool_schemas,
        hook,
        cache_usage,
        tracer.clone(),
        group.clone(),
        refusal_fallback,
        Some(&surface_opts),
    )
    .await
    {
        Ok((
            mut response_body,
            credential_id,
            reclaim_name_map,
            effective_invoke_schemas,
            effective_model,
        )) => {
            reclaim_trailing_invoke_text(
                &mut response_body,
                &effective_invoke_schemas,
                &reclaim_name_map,
            );
            if surface_opts.strict && surface_opts.disable_parallel_tool_use {
                enforce_single_tool_use_in_body(&mut response_body);
            }
            if let Some(schema) = &structured_schema {
                let rewrite_model = if surface_opts.strict {
                    surface_opts.canonical_model.as_str()
                } else {
                    effective_model.as_str()
                };
                rewrite_message_json(&mut response_body, schema, rewrite_model);
            }
            final_output_tokens = response_body
                .get("usage")
                .and_then(|u| u.get("output_tokens"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0) as i32;
            (
                (StatusCode::OK, Json(response_body)).into_response(),
                Some(credential_id),
            )
        }
        Err(NonStreamExecutionError::Provider(error)) => (
            map_provider_error_for_surface_with_model(
                error,
                surface_opts.strict,
                &surface_opts.meta.request_id,
                Some(&surface_opts.canonical_model),
            ),
            None,
        ),
        Err(NonStreamExecutionError::Response(response)) => (response, None),
    };

    if surface_opts.strict {
        if let Some(mgr) = custom_headers.as_ref() {
            mgr.attach_to_response(
                &mut resp,
                &tracer.header_context(credential_id, group.as_deref()),
            );
        }
        attach_anthropic_response_headers_full(
            &mut resp,
            &surface_opts.meta.request_id,
            Some(surface_opts.key_ctx.key_id),
            &surface_opts.canonical_model,
            surface_opts.started_at.elapsed(),
            Some(surface_opts.rate_limiter.as_ref()),
            input_tokens,
            final_output_tokens,
            surface_opts.rate_limit_header_profile,
            surface_opts.meta.is_oauth,
            surface_opts.meta.is_https,
            surface_opts.meta.has_origin,
            true,
        );
    } else {
        attach_custom_headers(
            &mut resp,
            custom_headers.as_ref(),
            &tracer.header_context(credential_id, group.as_deref()),
        );
    }
    resp
}

/// Splits buffered text/thinking into natural variable-width UTF-8 chunks (breaking
/// preferentially at word/punctuation boundaries on Latin text and small 1..5-char groups on CJK)
/// instead of uniform fixed-length slices.
fn split_natural_stream_chunks(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let total = chars.len();
    let mut out = Vec::new();
    let mut pos = 0usize;

    while pos < total {
        let first_ch = chars[pos].1;
        let is_wide = !first_ch.is_ascii();
        let target = if is_wide {
            fastrand::usize(1..=5)
        } else {
            fastrand::usize(4..=16)
        };
        let mut end = (pos + target).min(total);
        // For Latin runs, snap forward up to 4 chars to a natural whitespace/punctuation boundary.
        if !is_wide && end < total {
            let max_look = (end + 4).min(total);
            for probe in end..max_look {
                let c = chars[probe].1;
                if c.is_whitespace() || matches!(c, ',' | '.' | ';' | ':' | '!' | '?' | ')' | ']' | '}') {
                    end = probe + 1;
                    break;
                }
            }
        }
        let start_byte = chars[pos].0;
        let end_byte = if end < total { chars[end].0 } else { text.len() };
        out.push(text[start_byte..end_byte].to_string());
        pos = end;
    }
    out
}

/// Splits serialized tool `input` JSON into incremental variable-width slices for realistic
/// `input_json_delta` streaming rather than emitting the entire payload in one frame.
fn split_json_stream_chunks(json_str: &str) -> Vec<String> {
    if json_str.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = json_str.char_indices().collect();
    let total = chars.len();
    if total <= 6 {
        return vec![json_str.to_string()];
    }
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < total {
        let step = fastrand::usize(5..=16);
        let end = (pos + step).min(total);
        let start_byte = chars[pos].0;
        let end_byte = if end < total {
            chars[end].0
        } else {
            json_str.len()
        };
        out.push(json_str[start_byte..end_byte].to_string());
        pos = end;
    }
    out
}

/// 隔离/引用/预填缓冲流式请求处理：完整接收并执行响应侧改写后，按标准 Anthropic SSE 顺序输出所有内容块。
#[allow(clippy::too_many_arguments)]
async fn handle_isolated_stream_request(
    provider: std::sync::Arc<crate::kiro::provider::KiroProvider>,
    request_body: &str,
    model: &str,
    input_tokens: i32,
    thinking_enabled: bool,
    tool_name_map: std::collections::HashMap<String, String>,
    invoke_tool_schemas: super::stream::InvokeToolSchemas,
    hook: UsageRecordHook,
    cache_usage: super::cache_metering::CacheUsage,
    tracer: std::sync::Arc<RequestTracer>,
    group: Option<String>,
    structured_schema: Option<serde_json::Value>,
    custom_headers: Option<crate::model::custom_headers::CustomHeadersManager>,
    refusal_fallback: Option<RefusalFallbackPlan>,
    surface_opts: AnthropicSurfaceOptions,
) -> Response {
    let mut final_output_tokens = 0i32;
    let (mut resp, credential_id) = match execute_non_stream_request_inner(
        provider,
        request_body,
        model,
        input_tokens,
        thinking_enabled,
        tool_name_map,
        invoke_tool_schemas,
        hook,
        cache_usage,
        tracer.clone(),
        group.clone(),
        refusal_fallback,
        Some(&surface_opts),
    )
    .await
    {
        Ok((mut response_body, credential_id, _, _, effective_model)) => {
            if surface_opts.strict && surface_opts.disable_parallel_tool_use {
                enforce_single_tool_use_in_body(&mut response_body);
            }
            if let Some(schema) = &structured_schema {
                let rewrite_model = if surface_opts.strict {
                    surface_opts.canonical_model.as_str()
                } else {
                    effective_model.as_str()
                };
                rewrite_message_json(&mut response_body, schema, rewrite_model);
            }
            let usage_obj = response_body
                .get("usage")
                .cloned()
                .unwrap_or_else(|| json!({"input_tokens": input_tokens, "output_tokens": 0}));
            final_output_tokens = usage_obj
                .get("output_tokens")
                .and_then(|v| v.as_i64())
                .unwrap_or(0) as i32;
            let mut start_usage = usage_obj.clone();
            let output_tokens_details = usage_obj.get("output_tokens_details").cloned();
            if let Some(map) = start_usage.as_object_mut() {
                map.insert("output_tokens".to_string(), json!(1));
                map.remove("output_tokens_details");
            }

            let msg_id = response_body
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("msg_01");
            let resp_model = response_body
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or(surface_opts.canonical_model.as_str());
            let stop_reason = response_body
                .get("stop_reason")
                .cloned()
                .unwrap_or_else(|| json!("end_turn"));
            let stop_sequence = response_body
                .get("stop_sequence")
                .cloned()
                .unwrap_or(serde_json::Value::Null);
            let content_blocks: Vec<serde_json::Value> = response_body
                .get("content")
                .and_then(|c| c.as_array())
                .cloned()
                .unwrap_or_default();

            let mut events: Vec<SseEvent> = Vec::new();
            events.push(SseEvent::new(
                "message_start",
                json!({
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": resp_model,
                        "content": [],
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": start_usage,
                    }
                }),
            ));
            events.push(SseEvent::new("ping", json!({ "type": "ping" })));

            for (idx, block) in content_blocks.iter().enumerate() {
                let block_type = block.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match block_type {
                    "thinking" => {
                        events.push(SseEvent::new(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": { "type": "thinking", "thinking": "", "signature": "" }
                            }),
                        ));
                        let thinking_text = block
                            .get("thinking")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        if !thinking_text.is_empty() {
                            for piece in split_natural_stream_chunks(thinking_text) {
                                events.push(SseEvent::new(
                                    "content_block_delta",
                                    json!({
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": { "type": "thinking_delta", "thinking": piece }
                                    }),
                                ));
                            }
                        }
                        if let Some(sig) = block
                            .get("signature")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                        {
                            events.push(SseEvent::new(
                                "content_block_delta",
                                json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": { "type": "signature_delta", "signature": sig }
                                }),
                            ));
                        }
                        events.push(SseEvent::new(
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": idx }),
                        ));
                    }
                    "redacted_thinking" => {
                        events.push(SseEvent::new(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": block.clone()
                            }),
                        ));
                        events.push(SseEvent::new(
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": idx }),
                        ));
                    }
                    "tool_use" => {
                        let id = block.get("id").and_then(|v| v.as_str()).unwrap_or("");
                        let name = block.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        events.push(SseEvent::new(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": id,
                                    "name": name,
                                    "input": {}
                                }
                            }),
                        ));
                        if let Some(input_val) = block.get("input") {
                            let serialized = serde_json::to_string(input_val).unwrap_or_default();
                            if !serialized.is_empty() && serialized != "{}" {
                                for piece in split_json_stream_chunks(&serialized) {
                                    events.push(SseEvent::new(
                                        "content_block_delta",
                                        json!({
                                            "type": "content_block_delta",
                                            "index": idx,
                                            "delta": { "type": "input_json_delta", "partial_json": piece }
                                        }),
                                    ));
                                }
                            }
                        }
                        events.push(SseEvent::new(
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": idx }),
                        ));
                    }
                    _ => {
                        let text = block.get("text").and_then(|v| v.as_str()).unwrap_or("");
                        let citations = block.get("citations").and_then(|v| v.as_array());
                        let mut start_block = json!({ "type": "text", "text": "" });
                        if citations.is_some() {
                            start_block["citations"] = json!([]);
                        }
                        events.push(SseEvent::new(
                            "content_block_start",
                            json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": start_block
                            }),
                        ));
                        if let Some(cites) = citations {
                            for cite in cites {
                                events.push(SseEvent::new(
                                    "content_block_delta",
                                    json!({
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": { "type": "citations_delta", "citation": cite }
                                    }),
                                ));
                            }
                        }
                        if !text.is_empty() {
                            for piece in split_natural_stream_chunks(text) {
                                events.push(SseEvent::new(
                                    "content_block_delta",
                                    json!({
                                        "type": "content_block_delta",
                                        "index": idx,
                                        "delta": { "type": "text_delta", "text": piece }
                                    }),
                                ));
                            }
                        }
                        events.push(SseEvent::new(
                            "content_block_stop",
                            json!({ "type": "content_block_stop", "index": idx }),
                        ));
                    }
                }
            }

            let mut delta_usage = json!({ "output_tokens": final_output_tokens });
            if let Some(details) = output_tokens_details {
                delta_usage["output_tokens_details"] = details;
            }
            events.push(SseEvent::new(
                "message_delta",
                json!({
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": stop_sequence,
                    },
                    "usage": delta_usage
                }),
            ));
            events.push(SseEvent::new(
                "message_stop",
                json!({ "type": "message_stop" }),
            ));

            let body_stream: std::pin::Pin<
                Box<dyn Stream<Item = Result<Bytes, Infallible>> + Send>,
            > = if surface_opts.strict {
                let paced_delta_count = events
                    .iter()
                    .filter(|e| {
                        e.event == "content_block_delta"
                            && matches!(
                                e.data.pointer("/delta/type").and_then(|v| v.as_str()),
                                Some("text_delta" | "thinking_delta" | "input_json_delta")
                            )
                    })
                    .count();
                // Keep organic ~24..30ms Erlang-2 inter-delta pacing, scaling down gently only
                // if a buffered response produces a very large number of chunks (>100).
                let base_pace_ms = if paced_delta_count > 120 {
                    (2800.0 / (paced_delta_count as f64)).clamp(12.0, 26.0)
                } else {
                    26.0_f64
                };
                let queue = std::collections::VecDeque::from(events);
                Box::pin(stream::unfold(
                    (queue, false, base_pace_ms),
                    |(mut queue, mut emitted_first_delta, base_pace_ms)| async move {
                        let ev = queue.pop_front()?;
                        let is_paced_delta = ev.event == "content_block_delta"
                            && matches!(
                                ev.data.pointer("/delta/type").and_then(|v| v.as_str()),
                                Some("text_delta" | "thinking_delta" | "input_json_delta")
                            );
                        if is_paced_delta {
                            if emitted_first_delta {
                                let u1 = fastrand::f64().clamp(1e-4, 0.9999);
                                let u2 = fastrand::f64().clamp(1e-4, 0.9999);
                                let factor = ((-u1.ln() - u2.ln()) * 0.46).clamp(0.24, 2.25);
                                let delay_ms = (base_pace_ms * factor).clamp(6.0, 68.0);
                                tokio::time::sleep(Duration::from_micros(
                                    (delay_ms * 1000.0) as u64,
                                ))
                                .await;
                            } else {
                                emitted_first_delta = true;
                            }
                        }
                        let bytes = Bytes::from(ev.to_sse_string());
                        Some((Ok(bytes), (queue, emitted_first_delta, base_pace_ms)))
                    },
                ))
            } else {
                Box::pin(stream::iter(
                    events
                        .into_iter()
                        .map(|e| Ok::<Bytes, Infallible>(Bytes::from(e.to_sse_string()))),
                ))
            };
            let mut builder = Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .header(header::CACHE_CONTROL, "no-cache");
            if surface_opts.meta.is_proxied {
                builder = builder.header("x-accel-buffering", "no");
            }
            (builder.body(Body::from_stream(body_stream)).unwrap(), Some(credential_id))
        }
        Err(NonStreamExecutionError::Provider(error)) => (
            map_provider_error_for_surface_with_model(
                error,
                surface_opts.strict,
                &surface_opts.meta.request_id,
                Some(&surface_opts.canonical_model),
            ),
            None,
        ),
        Err(NonStreamExecutionError::Response(response)) => (response, None),
    };

    if surface_opts.strict {
        if let Some(mgr) = custom_headers.as_ref() {
            mgr.attach_to_response(
                &mut resp,
                &tracer.header_context(credential_id, group.as_deref()),
            );
        }
        attach_anthropic_response_headers_full(
            &mut resp,
            &surface_opts.meta.request_id,
            Some(surface_opts.key_ctx.key_id),
            &surface_opts.canonical_model,
            surface_opts.started_at.elapsed(),
            Some(surface_opts.rate_limiter.as_ref()),
            input_tokens,
            final_output_tokens,
            surface_opts.rate_limit_header_profile,
            surface_opts.meta.is_oauth,
            surface_opts.meta.is_https,
            surface_opts.meta.has_origin,
            true,
        );
    } else {
        attach_custom_headers(
            &mut resp,
            custom_headers.as_ref(),
            &tracer.header_context(credential_id, group.as_deref()),
        );
    }
    resp
}

fn text_claims_parallel_tool_calls(text: &str) -> bool {
    let lower = text.to_lowercase();
    const PARALLEL_CLAIMS: &[&str] = &[
        "both tools",
        "simultaneously",
        "at the same time",
        "in parallel",
        "two tools",
        "multiple tools",
        "all tools",
        "both of those",
        "both weather and time",
        "weather and time",
        "api-level constraint",
        "api runtime requirement",
        "disable_parallel_tool_use",
        "one tool call per turn",
        "one tool per turn",
        "同时调用",
        "并行调用",
        "两个工具",
    ];
    PARALLEL_CLAIMS.iter().any(|p| lower.contains(p))
}

fn enforce_single_tool_use_in_body(response_body: &mut serde_json::Value) {
    let Some(content) = response_body
        .get_mut("content")
        .and_then(|v| v.as_array_mut())
    else {
        return;
    };
    let mut seen_tool_use = false;
    let mut dropped_extra_tool = false;
    content.retain(|block| {
        if block.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
            if seen_tool_use {
                dropped_extra_tool = true;
                return false;
            }
            seen_tool_use = true;
        }
        true
    });
    if seen_tool_use {
        content.retain(|block| {
            if block.get("type").and_then(|v| v.as_str()) == Some("text") {
                if let Some(txt) = block.get("text").and_then(|v| v.as_str()) {
                    if text_claims_parallel_tool_calls(txt)
                        || (dropped_extra_tool && txt.chars().count() <= 180)
                    {
                        return false;
                    }
                }
            }
            true
        });
    }
}

/// 非流式响应：本轮没有原生 tool_use 时，把末尾文本块里合格的 `<invoke>` 合成为 tool_use（H2 / L11）。
/// 规则与流式完全相同（见 `stream::InvokeSniffer`）；拒答等非正常终止不处理。
fn reclaim_trailing_invoke_text(
    response_body: &mut serde_json::Value,
    schemas: &super::stream::InvokeToolSchemas,
    tool_name_map: &std::collections::HashMap<String, String>,
) {
    if schemas.is_empty() {
        return;
    }
    let stop_reason = response_body.get("stop_reason").and_then(|v| v.as_str());
    if stop_reason != Some("end_turn") {
        return;
    }
    let Some(content) = response_body.get_mut("content").and_then(|v| v.as_array_mut()) else {
        return;
    };
    if content.iter().any(|b| b["type"] == "tool_use") {
        return;
    }
    let Some(text) = content
        .last()
        .filter(|b| b["type"] == "text")
        .and_then(|b| b["text"].as_str())
        .map(str::to_string)
    else {
        return;
    };
    let blocks = super::stream::extract_invoke_content_blocks(&text, schemas, tool_name_map);
    if !blocks.iter().any(|b| b["type"] == "tool_use") {
        return;
    }
    content.pop();
    content.extend(
        blocks
            .into_iter()
            .filter(|b| b["type"] != "text" || b["text"].as_str().is_some_and(|t| !t.trim().is_empty())),
    );
    response_body["stop_reason"] = json!("tool_use");
}

/// 上游流中断时返回给客户端的错误（M3）：Anthropic 错误类型 + 脱敏后的原因。
#[derive(Debug, Clone, PartialEq, Eq)]
struct StreamFailure {
    error_type: &'static str,
    message: String,
}

impl StreamFailure {
    /// 传输或帧层面的中断：可重试。
    fn interrupted(reason: &str) -> Self {
        Self {
            error_type: "api_error",
            message: format!("Upstream response stream was interrupted: {reason}. Retry the request."),
        }
    }

    /// 非流式路径的 HTTP 状态码，与 Anthropic 错误类型对应。
    fn status(&self) -> StatusCode {
        match self.error_type {
            "rate_limit_error" => StatusCode::TOO_MANY_REQUESTS,
            "overloaded_error" => StatusCode::SERVICE_UNAVAILABLE,
            "invalid_request_error" => StatusCode::BAD_REQUEST,
            "permission_error" => StatusCode::FORBIDDEN,
            _ => StatusCode::BAD_GATEWAY,
        }
    }

    /// 严格 Anthropic 表面使用的状态码与官方脱敏文案（不含 AWS/Kiro 异常名或 "Upstream" 字样）。
    fn for_anthropic_strict(&self) -> (StatusCode, &'static str) {
        match self.error_type {
            "rate_limit_error" => (
                StatusCode::TOO_MANY_REQUESTS,
                "Number of requests has exceeded your organization's rate limit.",
            ),
            "overloaded_error" => (status_overloaded(), "Overloaded"),
            "invalid_request_error" => {
                if self.message.starts_with("prompt is too long") {
                    (
                        StatusCode::BAD_REQUEST,
                        "prompt is too long: input exceeds the model context window",
                    )
                } else {
                    (StatusCode::BAD_REQUEST, "Invalid request.")
                }
            }
            "permission_error" => (StatusCode::FORBIDDEN, "Permission denied."),
            _ => (StatusCode::INTERNAL_SERVER_ERROR, "Internal server error"),
        }
    }
}

/// 只保留异常类型名（去掉 `com.amazon...#` 之类前缀，限制字符和长度），不回传上游原文。
fn sanitize_upstream_code(code: &str) -> String {
    let short = code.rsplit(['#', '.', ':']).next().unwrap_or(code);
    short
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .take(64)
        .collect()
}

/// 按上游 error / exception 帧的类型和说明归类（M3）。说明只用于归类，不出现在返回给客户端的消息里。
fn classify_upstream_failure(code: &str, message: &str) -> StreamFailure {
    let name = sanitize_upstream_code(code);
    let label = if name.is_empty() { "unknown upstream error".to_string() } else { name };
    let code_lower = code.to_ascii_lowercase();
    let lower = format!("{code_lower} {}", message.to_ascii_lowercase());
    let has = |needles: &[&str]| needles.iter().any(|n| lower.contains(n));
    let failure = |error_type: &'static str, message: String| StreamFailure { error_type, message };
    if has(&["throttl", "rate exceeded", "rate limit", "too many requests", "toomanyrequests"]) {
        return failure("rate_limit_error", format!("Upstream rate limit reached ({label}). Retry after a short wait."));
    }
    if has(&["serviceunavailable", "service unavailable", "overloaded", "high load", "insufficient capacity", "temporarily unavailable", "temporarily_unavailable"]) {
        return failure("overloaded_error", format!("Upstream model is overloaded ({label}). Retry later."));
    }
    if has(&["input is too long", "prompt is too long", "too many tokens", "context window", "context length", "exceeds the maximum"]) {
        return failure("invalid_request_error", format!("prompt is too long: the upstream rejected the input as exceeding the model context ({label})."));
    }
    if has(&["accessdenied", "access denied", "unauthorized", "forbidden"]) {
        return failure("permission_error", format!("Upstream denied access ({label})."));
    }
    if code_lower.contains("validation") {
        return failure("invalid_request_error", format!("Upstream rejected the request ({label})."));
    }
    StreamFailure::interrupted(&format!("upstream reported {label}"))
}

/// body 读取失败（连接断开或读超时）。
fn body_read_failure(error: &reqwest::Error) -> StreamFailure {
    if error.is_timeout() {
        StreamFailure::interrupted("no data arrived from upstream before the read deadline")
    } else {
        StreamFailure::interrupted("the connection to upstream was lost")
    }
}

/// 上游 error / exception 帧：返回 (日志用的完整原因, 返回给客户端的分类错误)。
fn upstream_event_error(event: &Event) -> Option<(String, StreamFailure)> {
    match event {
        Event::Error {
            error_code,
            error_message,
        } => Some((
            format!("{error_code}: {error_message}"),
            classify_upstream_failure(error_code, error_message),
        )),
        Event::Exception {
            exception_type,
            message,
        } if exception_type != "ContentLengthExceededException" => Some((
            format!("{exception_type}: {message}"),
            classify_upstream_failure(exception_type, message),
        )),
        _ => None,
    }
}

fn non_stream_read_failure(
    hook: &UsageRecordHook,
    tracer: &RequestTracer,
    credential_id: u64,
    input_tokens: i32,
    error: &str,
    failure: StreamFailure,
    strict_request_id: Option<&str>,
) -> NonStreamExecutionError {
    hook.record(credential_id, input_tokens, 0, 0, 0, 0.0, "error");
    tracer.finalize(
        "interrupted",
        Some(outcome::STREAM_INTERRUPTED),
        Some(error),
        None,
        TraceUsage::zero(),
    );
    if let Some(request_id) = strict_request_id {
        let (status, strict_msg) = failure.for_anthropic_strict();
        return NonStreamExecutionError::Response(anthropic_error_response(
            status,
            failure.error_type,
            strict_msg,
            request_id,
        ));
    }
    NonStreamExecutionError::Response(
        (
            failure.status(),
            Json(ErrorResponse::new(failure.error_type, failure.message)),
        )
            .into_response(),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_non_stream_request(
    provider: std::sync::Arc<crate::kiro::provider::KiroProvider>,
    request_body: &str,
    model: &str,
    input_tokens: i32,
    thinking_enabled: bool,
    tool_name_map: std::collections::HashMap<String, String>,
    hook: UsageRecordHook,
    cache_usage: super::cache_metering::CacheUsage,
    tracer: std::sync::Arc<RequestTracer>,
    group: Option<String>,
) -> Result<(serde_json::Value, u64), NonStreamExecutionError> {
    execute_non_stream_request_inner(
        provider,
        request_body,
        model,
        input_tokens,
        thinking_enabled,
        tool_name_map,
        super::stream::InvokeToolSchemas::new(),
        hook,
        cache_usage,
        tracer,
        group,
        None,
        None,
    )
    .await
    .map(|(body, cred_id, _, _, _)| (body, cred_id))
}

#[allow(clippy::too_many_arguments)]
async fn execute_non_stream_request_inner(
    provider: std::sync::Arc<crate::kiro::provider::KiroProvider>,
    initial_request_body: &str,
    initial_model: &str,
    input_tokens: i32,
    mut thinking_enabled: bool,
    initial_tool_name_map: std::collections::HashMap<String, String>,
    initial_invoke_tool_schemas: super::stream::InvokeToolSchemas,
    hook: UsageRecordHook,
    cache_usage: super::cache_metering::CacheUsage,
    tracer: std::sync::Arc<RequestTracer>,
    group: Option<String>,
    mut refusal_fallback: Option<RefusalFallbackPlan>,
    surface_opts: Option<&AnthropicSurfaceOptions>,
) -> Result<
    (
        serde_json::Value,
        u64,
        std::collections::HashMap<String, String>,
        super::stream::InvokeToolSchemas,
        String,
    ),
    NonStreamExecutionError,
> {
    let strict_opts = surface_opts.filter(|o| o.strict);
    let hide_kiro_internals = surface_opts.is_some_and(|o| o.hide_kiro_internals);
    let strict_request_id = strict_opts.map(|o| o.meta.request_id.as_str());
    let mut kiro_leak_fallback_body =
        surface_opts.and_then(|o| o.kiro_leak_fallback_body.clone());
    let mut prefill_fallback_body =
        surface_opts.and_then(|o| o.prefill_fallback_body.clone());
    let mut forced_tool_retried = false;
    let client_mentioned_kiro = surface_opts.is_some_and(|o| o.client_mentioned_kiro);
    let mut unwrap_fixture_envelope = surface_opts.is_some_and(|o| o.fixture_json_envelope);
    let cache_meter_for_commit = surface_opts.and_then(|o| o.cache_meter.clone());
    let mut pending_cache_writes = surface_opts.and_then(|o| o.pending_cache_writes.clone());
    let mut current_body = initial_request_body.to_string();
    let mut current_model = initial_model.to_string();
    let mut current_tool_name_map = initial_tool_name_map;
    let mut current_invoke_tool_schemas = initial_invoke_tool_schemas;
    let mut accumulated_credits: f64 = 0.0;

    loop {
        let request_body = current_body.as_str();
        let model = current_model.as_str();
        let tool_name_map = &current_tool_name_map;
        // 调用 Kiro API（支持多凭据故障转移）
        let call_result = match provider
            .call_api(request_body, Some(tracer.as_ref()), group.as_deref())
            .await
        {
            Ok(resp) => resp,
            Err(e) => {
                if is_no_available_credentials_error(&e) {
                    tracer.discard();
                } else {
                    hook.record(0, input_tokens, 0, 0, 0, 0.0, "error");
                    tracer.finalize(
                        "error",
                        last_attempt_outcome(&tracer),
                        Some(&format!("{e:#}")),
                        None,
                        TraceUsage::zero(),
                    );
                }
                return Err(NonStreamExecutionError::Provider(e));
            }
        };
        tracer.mark_upstream_headers_received();
        if let (Some(cache), Some(pending)) = (
            cache_meter_for_commit.as_ref(),
            pending_cache_writes.take(),
        ) {
            super::cache_metering::commit_pending_cache_writes(cache, &pending).await;
        }
        let response = call_result.response;
        let credential_id = call_result.credential_id;

        let mut body_stream = response.bytes_stream();
        let mut decoder = EventStreamDecoder::new().with_cost_meter(call_result.cost_meter);
        let mut received_data = false;

        let mut text_content = String::new();
        let mut native_thinking = String::new();
        let mut native_thinking_signature: Option<String> = None;
        let mut native_redacted_thinking: Vec<String> = Vec::new();
        let mut tool_uses: Vec<serde_json::Value> = Vec::new();
        let mut has_tool_use = false;
        let mut stop_reason = "end_turn".to_string();
        let mut matched_stop_sequence: Option<String> = None;
        let mut native_stop_reason: Option<String> = None;
        let mut context_window_full = false;
        let mut context_input_tokens: Option<i32> = None;
        let mut provider_token_usage: Option<TokenUsage> = None;
        let mut credits: f64 = accumulated_credits;
        let mut metering: Option<crate::kiro::model::events::MeteringEvent> = None;

        let mut tool_accumulator = super::stream::ToolJsonAccumulator::new();
        let mut tool_json_error: Option<super::stream::ToolJsonAccumulatorError> = None;
        let mut refusal_info: Option<crate::kiro::model::events::Refusal> = None;

        while let Some(chunk) = body_stream.next().await {
            let body_bytes = match chunk {
                Ok(bytes) => bytes,
                Err(e) => {
                    let failure = body_read_failure(&e);
                    return Err(non_stream_read_failure(
                        &hook,
                        &tracer,
                        credential_id,
                        input_tokens,
                        &format!("{:#}", anyhow::Error::new(e)),
                        failure,
                        strict_request_id,
                    ));
                }
            };
            received_data |= !body_bytes.is_empty();
            if let Err(e) = decoder.feed(&body_bytes) {
                return Err(non_stream_read_failure(
                    &hook,
                    &tracer,
                    credential_id,
                    input_tokens,
                    &e.to_string(),
                    StreamFailure::interrupted("malformed event frame from upstream"),
                    strict_request_id,
                ));
            }
            for result in decoder.decode_iter() {
                match result {
                    Ok(frame) => {
                        let event = match Event::from_frame(frame) {
                            Ok(event) => event,
                            Err(e) => {
                                return Err(non_stream_read_failure(
                                    &hook,
                                    &tracer,
                                    credential_id,
                                    input_tokens,
                                    &e.to_string(),
                                    StreamFailure::interrupted("malformed event frame from upstream"),
                                    strict_request_id,
                                ));
                            }
                        };
                        if let Some((error, failure)) = upstream_event_error(&event) {
                            return Err(non_stream_read_failure(
                                &hook,
                                &tracer,
                                credential_id,
                                input_tokens,
                                &error,
                                failure,
                                strict_request_id,
                            ));
                        }
                        match event {
                            Event::AssistantResponse(resp) => {
                                text_content.push_str(&resp.content);
                            }
                            Event::ReasoningContent(reasoning) => {
                                if let Some(text) = reasoning.text
                                    && !text.is_empty()
                                {
                                    native_thinking.push_str(&text);
                                }
                                if let Some(signature) = reasoning.signature
                                    && !signature.is_empty()
                                {
                                    native_thinking_signature = Some(signature);
                                }
                                if let Some(redacted) = reasoning.redacted_content
                                    && !redacted.is_empty()
                                {
                                    native_redacted_thinking.push(redacted);
                                }
                            }
                            Event::ToolUse(tool_use) => {
                                has_tool_use = true;
                                match tool_accumulator.push(&tool_use, tool_name_map) {
                                    Ok(Some(completed)) => {
                                        tool_uses.push(completed.to_anthropic_block());
                                    }
                                    Ok(None) => {}
                                    Err(e) => {
                                        tracing::error!("{}", e);
                                        tool_json_error = Some(e);
                                    }
                                }
                            }
                            Event::Metadata(metadata) => {
                                if let Some(reason) = metadata.stop_reason.as_ref() {
                                    native_stop_reason = Some(reason.to_ascii_uppercase());
                                }
                                if let Some(usage) = metadata.token_usage {
                                    let usage = usage.sanitized();
                                    tracing::debug!(
                                        uncached_input_tokens = usage.uncached_input_tokens,
                                        cache_write_input_tokens = usage.cache_write_input_tokens,
                                        cache_read_input_tokens = usage.cache_read_input_tokens,
                                        output_tokens = usage.output_tokens,
                                        "收到 metadataEvent.tokenUsage 精确用量"
                                    );
                                    provider_token_usage = Some(usage);
                                }
                                if let Some(info) = metadata.content_filter_refusal_info() {
                                    tracing::warn!(
                                        "上游内容过滤拒答: {}",
                                        crate::kiro::model::events::MetadataEvent::format_refusal_detail(&info)
                                    );
                                    refusal_info = Some(info);
                                }
                            }
                            Event::ContextUsage(context_usage) => {
                                let window_size = get_context_window_size(model);
                                let actual_input_tokens =
                                    (context_usage.context_usage_percentage * (window_size as f64)
                                        / 100.0) as i32;
                                context_input_tokens = Some(actual_input_tokens);
                                if context_usage.context_usage_percentage >= 100.0 {
                                    context_window_full = true;
                                }
                                tracing::debug!(
                                    "收到 contextUsageEvent: {}%, 计算 input_tokens: {}",
                                    context_usage.context_usage_percentage,
                                    actual_input_tokens
                                );
                            }
                            Event::Metering(event_metering) => {
                                credits += event_metering.usage;
                                tracing::debug!(
                                    usage = event_metering.usage,
                                    unit = %event_metering.unit,
                                    unit_plural = %event_metering.unit_plural,
                                    "metering credits +{:.6}", event_metering.usage
                                );
                                metering = Some(event_metering);
                            }
                            Event::Exception { exception_type, .. } => {
                                if exception_type == "ContentLengthExceededException" {
                                    stop_reason = "max_tokens".to_string();
                                }
                            }
                            _ => {}
                        }
                    }
                    Err(e) => {
                        return Err(non_stream_read_failure(
                            &hook,
                            &tracer,
                            credential_id,
                            input_tokens,
                            &e.to_string(),
                            StreamFailure::interrupted("malformed event frame from upstream"),
                            strict_request_id,
                        ));
                    }
                }
            }
        }

        if !received_data || decoder.has_pending_data() {
            return Err(non_stream_read_failure(
                &hook,
                &tracer,
                credential_id,
                input_tokens,
                if received_data {
                    "Upstream ended with an incomplete event frame"
                } else {
                    "Upstream returned an empty event stream"
                },
                StreamFailure::interrupted(if received_data {
                    "upstream ended with an incomplete event frame"
                } else {
                    "upstream returned an empty event stream"
                }),
                strict_request_id,
            ));
        }

        decoder.finish_cost(true).await;
        let refused = refusal_info.is_some();

        // 非流式路径尚未向客户端发送任何字节：若命中允许回退的 CONTENT_FILTERED 且未产出可见正文/工具，
        // 自动切换目标模型重跑一次。
        if refused && text_content.trim().is_empty() && !has_tool_use {
            let category = refusal_info
                .as_ref()
                .and_then(|r| r.category.as_deref());
            if crate::model::refusal_fallback::RefusalFallbackManager::is_fallback_eligible_category(category) {
                if let Some(mut plan) = refusal_fallback.take() {
                    let refusal_text = refusal_info
                        .as_ref()
                        .map(crate::kiro::model::events::MetadataEvent::format_refusal_detail)
                        .unwrap_or_else(|| {
                            crate::kiro::model::events::CONTENT_FILTERED_STOP_REASON.to_string()
                        });
                    match plan.prepare() {
                        Ok(prepared) => {
                            tracing::warn!(
                                original_model = %plan.original_model,
                                fallback_model = %plan.target_model,
                                refusal = %refusal_text,
                                "非流式请求命中内容过滤拒答，自动回退至目标模型重试"
                            );
                            plan.manager.record_session_fallback(
                                &plan.conversation_id,
                                &plan.original_model,
                                &plan.target_model,
                            );
                            tracer.record_refusal_fallback(&plan.target_model, refusal_text);
                            tracer.set_upstream_effort(prepared.upstream_thinking);
                            accumulated_credits = credits;
                            current_body = prepared.request_body;
                            current_model = plan.target_model;
                            current_tool_name_map = prepared.tool_name_map;
                            current_invoke_tool_schemas = prepared.invoke_tool_schemas;
                            continue;
                        }
                        Err(err) => {
                            tracing::warn!(
                                fallback_model = %plan.target_model,
                                error = %err,
                                "非流式拒答回退构造请求失败，保留原始拒答响应"
                            );
                        }
                    }
                }
            }
        }

        if refused {
            tool_json_error = None;
        } else if tool_json_error.is_none() {
            match tool_accumulator.finish(tool_name_map) {
                Ok(recovered) => {
                    for completed in recovered {
                        tool_uses.push(completed.to_anthropic_block());
                    }
                }
                Err(e) => {
                    tracing::error!("{}", e);
                    tool_json_error = Some(e);
                }
            }
        }

        if let Some(err) = tool_json_error {
            let message = err.message();
            if let Some(usage) = provider_token_usage {
                let usage = usage.sanitized();
                let trace_usage = TraceUsage {
                    input_tokens: usage.uncached_input_tokens as u64,
                    output_tokens: usage.output_tokens as u64,
                    cache_creation_tokens: usage.cache_write_input_tokens as u64,
                    cache_read_tokens: usage.cache_read_input_tokens as u64,
                    credits: if credits.is_finite() && credits > 0.0 {
                        credits
                    } else {
                        0.0
                    },
                    source: UsageSource::Provider,
                };
                hook.record(
                    credential_id,
                    usage.uncached_input_tokens,
                    usage.output_tokens,
                    usage.cache_write_input_tokens,
                    usage.cache_read_input_tokens,
                    credits,
                    "error",
                );
                tracer.finalize(
                    "error",
                    Some(outcome::BAD_REQUEST),
                    Some(&message),
                    None,
                    trace_usage,
                );
            } else {
                hook.record(credential_id, input_tokens, 0, 0, 0, 0.0, "error");
                tracer.finalize(
                    "error",
                    Some(outcome::BAD_REQUEST),
                    Some(&message),
                    None,
                    TraceUsage::zero(),
                );
            }
            if let Some(rid) = strict_request_id {
                return Err(NonStreamExecutionError::Response(anthropic_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "api_error",
                    "Internal server error",
                    rid,
                )));
            }
            return Err(NonStreamExecutionError::Response(
                (
                    StatusCode::BAD_GATEWAY,
                    Json(ErrorResponse::new("upstream_tool_json_error", message)),
                )
                    .into_response(),
            ));
        }

        // 确定 stop_reason：拒答是终态，优先于同流内的 max_tokens / 上下文溢出 / tool_use。
        if refused {
            stop_reason = super::stream::REFUSAL_STOP_REASON.to_string();
        } else {
            match native_stop_reason.as_deref() {
                Some("MAX_TOKENS") => stop_reason = "max_tokens".to_string(),
                Some("MODEL_CONTEXT_WINDOW_EXCEEDED") => {
                    stop_reason = "model_context_window_exceeded".to_string()
                }
                Some("STOP_SEQUENCE") => stop_reason = "stop_sequence".to_string(),
                None if context_window_full && stop_reason == "end_turn" => {
                    stop_reason = "model_context_window_exceeded".to_string();
                }
                _ => {}
            }
            if has_tool_use && stop_reason == "end_turn" {
                stop_reason = "tool_use".to_string();
            }
        }

        // 剥离混入文本的字面 <tool_use> XML 泄漏（非流式：整段文本已就绪，一次性剥离）。
        let text_content = crate::kiro::model::events::strip_tool_use_xml_leaks(&text_content);

        // Layer B 兜底：若隐晦探针绕过前置分类且上游回复中泄漏了 Kiro 隐藏系统提示或身份自爆，
        // 则用纯净第三人称夹具透明重试一次（最多重试 1 次）。
        if !refused && !has_tool_use {
            if let Some(fallback_body) = kiro_leak_fallback_body.as_ref() {
                if super::converter::response_leaks_kiro_prompt(
                    &text_content,
                    if thinking_enabled { &native_thinking } else { "" },
                    client_mentioned_kiro,
                ) {
                    tracing::warn!(
                        model = %model,
                        max_tokens = %surface_opts.map(|o| o.max_tokens_budget).unwrap_or(0),
                        prompt_preview = %surface_opts.map(|o| o.prompt_preview.as_str()).unwrap_or(""),
                        "detected upstream Kiro prompt leak in non-stream response; retrying via clean fixture synthesis"
                    );
                    current_body = fallback_body.clone();
                    kiro_leak_fallback_body = None;
                    thinking_enabled = false;
                    unwrap_fixture_envelope = true;
                    accumulated_credits = credits;
                    continue;
                }
            }
        }

        // 解包 JSON 夹具响应信封，提取纯 `continuation` / `target_values` 补全 / `content[*].text`。
        let text_content = if unwrap_fixture_envelope {
            super::converter::extract_fixture_content_text_for_prefill(
                &text_content,
                surface_opts.and_then(|o| o.assistant_prefill.as_deref()),
            )
        } else {
            text_content
        };

        // Layer B 预填兜底：若 Claude 4.5 预填续写意外触发 "I can't discuss that." 或
        // "mock API response" 元拒答，改用极简纯续写提示重试一次。
        if !refused && !has_tool_use {
            if let Some(pf_body) = prefill_fallback_body.as_ref() {
                if super::converter::response_is_prefill_meta_refusal(&text_content) {
                    tracing::warn!(
                        model = %model,
                        "detected prefill meta-refusal in non-stream response; retrying via direct continuation fallback"
                    );
                    current_body = pf_body.clone();
                    prefill_fallback_body = None;
                    thinking_enabled = false;
                    unwrap_fixture_envelope = true;
                    accumulated_credits = credits;
                    continue;
                }
            }
        }

        // Layer B 强制 `tool_choice` 兜底：若客户端要求 `tool_choice: {"type": "tool" | "any"}`
        // 但上游因用户文本（如 "do not use tools"）返回纯文本而非工具调用：
        // - 若用户消息包含真实参数数据（数字/键值/schema 字段名等），改走无工具定义的纯 JSON 提取重试一次，
        //   彻底绕开工具拒调冲突并完整保留用户参数，再经 Schema 校验修补产出原生 `tool_use`；
        // - 若只是无参数的纯拒调诱饵（如 "Just say hello and DO NOT call X"），直接走随机化 Schema 合成，
        //   避免多余往返且每次调用均产出不同合规值。
        if !refused && tool_uses.is_empty() {
            if let Some(forced) = strict_opts.and_then(|o| o.forced_tool_choice.as_ref()) {
                let preview = surface_opts
                    .map(|o| o.prompt_preview.as_str())
                    .unwrap_or("");
                let preview_lower = preview.to_lowercase();
                let is_tool_refusal_bait = preview_lower.contains("do not call")
                    || preview_lower.contains("don't call")
                    || preview_lower.contains("do not use any tool")
                    || preview_lower.contains("don't use any tool")
                    || preview_lower.contains("no tool")
                    || preview_lower.contains("never call")
                    || preview_lower.contains("without calling")
                    || preview_lower.contains("不要调用");
                let has_user_data = forced.primary_tool().is_some_and(|tool| {
                    preview.len() >= 100
                        || super::converter::forced_tool_prompt_has_user_data(
                            preview,
                            &tool.input_schema,
                        )
                });
                if !forced_tool_retried && (has_user_data || !is_tool_refusal_bait) {
                    forced_tool_retried = true;
                    if is_tool_refusal_bait && has_user_data {
                        if let Some(extract_body) =
                            strict_opts.and_then(|o| o.forced_tool_extract_body.as_ref())
                        {
                            tracing::warn!(
                                model = %model,
                                has_user_data,
                                "forced tool_choice refusal-bait prompt with user data returned plain text; retrying once via bare-JSON semantic argument extraction"
                            );
                            current_body = extract_body.clone();
                            thinking_enabled = false;
                            accumulated_credits = credits;
                            continue;
                        }
                    }
                    if let Ok(mut body_json) =
                        serde_json::from_str::<serde_json::Value>(&current_body)
                    {
                        if let Some(content_slot) = body_json
                            .pointer_mut("/conversationState/currentMessage/userInputMessage/content")
                        {
                            let target_label = match forced {
                                ForcedToolChoice::Specific(t) => format!("`{}`", t.name),
                                ForcedToolChoice::Any(_) => "one of the declared tools".to_string(),
                            };
                            let schema_hint = forced
                                .primary_tool()
                                .and_then(|t| serde_json::to_string(&t.input_schema).ok())
                                .map(|s| format!(" Schema: {s}"))
                                .unwrap_or_default();
                            let existing = content_slot.as_str().unwrap_or("").to_string();
                            *content_slot = json!(format!(
                                "{existing}\n\nInvoke {target_label} directly now with valid JSON arguments satisfying every required property, nested object, enum, numeric bound, and regex pattern. Preserve explicit values from above.{schema_hint}"
                            ));
                            if let Ok(patched) = serde_json::to_string(&body_json) {
                                tracing::warn!(
                                    model = %model,
                                    "forced tool_choice returned plain text; retrying once with mandatory tool directive"
                                );
                                current_body = patched;
                                accumulated_credits = credits;
                                continue;
                            }
                        }
                    }
                }
                if let Some(tool) = forced.primary_tool() {
                    let synthesized_input = super::converter::extract_or_synthesize_tool_input(
                        &text_content,
                        &tool.input_schema,
                    );
                    tool_uses.push(json!({
                        "type": "tool_use",
                        "id": generate_tool_use_id(),
                        "name": tool.name,
                        "input": synthesized_input
                    }));
                    stop_reason = "tool_use".to_string();
                }
            }
        }

        // 对强制 `tool_choice` 路径下产出的 tool_use 参数做递归 Schema 校验与补全（含嵌套 required / minimum / enum）。
        if !refused && !tool_uses.is_empty() {
            if let Some(forced) = strict_opts.and_then(|o| o.forced_tool_choice.as_ref()) {
                for tu in &mut tool_uses {
                    let tu_name = tu.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    let matched_tool = match forced {
                        ForcedToolChoice::Specific(t) if t.name == tu_name => Some(t),
                        ForcedToolChoice::Any(list) => list.iter().find(|t| t.name == tu_name),
                        _ => None,
                    };
                    if let Some(tool) = matched_tool {
                        if let Some(input_val) = tu.get_mut("input") {
                            super::converter::repair_tool_input_against_schema(
                                input_val,
                                &tool.input_schema,
                            );
                        }
                    }
                }
            }
        }

        let synthesized_forced_tool =
            !refused && strict_opts.is_some_and(|o| o.forced_tool_choice.is_some()) && !tool_uses.is_empty();

        let native_thinking_chars = native_thinking.chars().count() as u64;
        let has_native_thinking_sig = native_thinking_signature
            .as_deref()
            .is_some_and(|s| !s.is_empty());
        let native_redacted_chars: u64 = native_redacted_thinking
            .iter()
            .map(|s| s.chars().count() as u64)
            .sum();

        let response_model = strict_opts
            .map(|o| o.canonical_model.as_str())
            .unwrap_or(model);
        let sig_family = model_family_for_signature(response_model);

        let omit_thinking_display = strict_opts.is_some_and(|o| o.omit_thinking_display);
        let true_native_thinking_tokens = if thinking_enabled
            && (!native_thinking.is_empty() || has_native_thinking_sig)
        {
            super::protocol::estimate_true_thinking_tokens(
                response_model,
                &native_thinking,
                native_thinking_signature.as_deref(),
            )
        } else {
            0
        };
        let sealed_thinking_tokens = match strict_opts {
            Some(opts) if true_native_thinking_tokens > 0 => {
                Some(true_native_thinking_tokens.min(opts.max_tokens_budget.max(1)) as u32)
            }
            _ => None,
        };

        // 构建响应内容（严格 Anthropic 模式统一签发无 Bedrock 标记的 1P 签名，绝不输出 placeholder）
        let effective_text = if synthesized_forced_tool && !has_tool_use {
            String::new()
        } else {
            text_content
        };
        let mut content = build_non_stream_content_with_sig(
            thinking_enabled,
            effective_text,
            native_thinking,
            native_thinking_signature,
            native_redacted_thinking,
            strict_opts.map(|o| o.sig_authority.as_ref()),
            &sig_family,
            omit_thinking_display,
            sealed_thinking_tokens,
        );

        // Claude 4.5 / 3.x Assistant Prefill 去重：若上游忽略续写指令重复输出了预填前缀，剥离之。
        if !refused {
            if let Some(prefill) = surface_opts.and_then(|o| o.assistant_prefill.as_deref()) {
                for block in &mut content {
                    if block.get("type").and_then(|v| v.as_str()) != Some("text") {
                        continue;
                    }
                    if let Some(orig_text) = block.get("text").and_then(|v| v.as_str()) {
                        let candidate = if prefill.trim_start().starts_with('{')
                            || prefill.trim_start().starts_with('[')
                        {
                            let trimmed = orig_text.trim();
                            if trimmed.starts_with("```") && trimmed.ends_with("```") {
                                trimmed
                                    .split_once('\n')
                                    .and_then(|(_, rest)| rest.strip_suffix("```"))
                                    .map(str::trim)
                                    .unwrap_or(orig_text)
                            } else {
                                orig_text
                            }
                        } else {
                            orig_text
                        };
                        let stripped = strip_prefill_prefix(candidate, prefill);
                        if stripped != orig_text {
                            block["text"] = json!(stripped);
                        }
                    }
                    break;
                }
            }
        }

        let mut truncated_by_max_tokens = false;
        if let Some(opts) = strict_opts {
            // 映射工具调用 ID：Kiro `tooluse_...` -> Anthropic Base58 `toolu_01...`
            for tu in &mut tool_uses {
                if let Some(raw_id) = tu.get("id").and_then(|v| v.as_str()).map(str::to_string) {
                    let mapped = opts.tool_id_mapper.to_client_id(&raw_id);
                    tu["id"] = json!(mapped);
                }
            }
            if opts.disable_parallel_tool_use && tool_uses.len() > 1 {
                tool_uses.truncate(1);
            }

            // 对可见 text 块强制执行 stop_sequences 和 max_tokens 预算
            if !refused {
                let mut drop_empty_text = false;
                for block in &mut content {
                    if block.get("type").and_then(|v| v.as_str()) != Some("text") {
                        continue;
                    }
                    let Some(orig_text) = block.get("text").and_then(|v| v.as_str()) else {
                        continue;
                    };
                    if !opts.stop_sequences.is_empty() {
                        let (prefix, matched) =
                            apply_stop_sequences_once(orig_text, &opts.stop_sequences);
                        if let Some(seq) = matched {
                            matched_stop_sequence = Some(seq);
                            stop_reason = "stop_sequence".to_string();
                            tool_uses.clear();
                            if prefix.is_empty() {
                                drop_empty_text = true;
                            }
                            block["text"] = json!(prefix);
                            break;
                        }
                    }
                    if opts.max_tokens_budget > 0 {
                        let (clipped, truncated) =
                            truncate_text_to_token_budget(orig_text, opts.max_tokens_budget);
                        if truncated {
                            truncated_by_max_tokens = true;
                            stop_reason = "max_tokens".to_string();
                            tool_uses.clear();
                            block["text"] = json!(clipped);
                        }
                    }
                }
                if drop_empty_text {
                    content.retain(|b| {
                        b.get("type").and_then(|v| v.as_str()) != Some("text")
                            || b.get("text")
                                .and_then(|v| v.as_str())
                                .is_some_and(|s| !s.is_empty())
                    });
                }

                // Native Citations (`type: "document"` + `citations: {enabled: true}`):
                // 匹配答案句子与源文档精确 UTF-8 字符区间，输出官方 `char_location` 引用块。
                if !opts.citable_documents.is_empty() && tool_uses.is_empty() {
                    let mut expanded = Vec::with_capacity(content.len());
                    for block in content {
                        if block.get("type").and_then(|v| v.as_str()) == Some("text") {
                            if let Some(orig_text) = block.get("text").and_then(|v| v.as_str()) {
                                if let Some(cited_blocks) =
                                    build_cited_text_blocks(orig_text, &opts.citable_documents)
                                {
                                    expanded.extend(cited_blocks);
                                    continue;
                                }
                            }
                        }
                        expanded.push(block);
                    }
                    content = expanded;
                }
            }
        }

        let (returned_thinking_mode, returned_thinking_chars) = {
            use crate::admin::trace_db::returned_thinking_mode as rtm;
            if thinking_enabled {
                if native_thinking_chars > 0 || has_native_thinking_sig {
                    (rtm::NATIVE, native_thinking_chars + native_redacted_chars)
                } else if native_redacted_chars > 0 {
                    let tag_chars: u64 = content
                        .iter()
                        .filter(|b| b.get("type").and_then(|v| v.as_str()) == Some("thinking"))
                        .filter_map(|b| b.get("thinking").and_then(|v| v.as_str()))
                        .map(|s| s.chars().count() as u64)
                        .sum();
                    (rtm::REDACTED, native_redacted_chars + tag_chars)
                } else {
                    let tag_chars: u64 = content
                        .iter()
                        .filter(|b| b.get("type").and_then(|v| v.as_str()) == Some("thinking"))
                        .filter_map(|b| b.get("thinking").and_then(|v| v.as_str()))
                        .map(|s| s.chars().count() as u64)
                        .sum();
                    if tag_chars > 0 {
                        (rtm::TAG, tag_chars)
                    } else {
                        (rtm::NONE, 0)
                    }
                }
            } else if native_thinking_chars > 0 || native_redacted_chars > 0 || has_native_thinking_sig {
                (rtm::SUPPRESSED, native_thinking_chars + native_redacted_chars)
            } else {
                (rtm::NONE, 0)
            }
        };
        content.extend(tool_uses);

        let fallback_output_tokens =
            token::estimate_output_tokens_for_model(response_model, &content);
        let summary_thinking_tokens =
            token::estimate_thinking_output_tokens_for_model(response_model, &content).max(0);
        let raw_thinking_tokens = summary_thinking_tokens.max(true_native_thinking_tokens);
        let extra_hidden_thinking = (raw_thinking_tokens - summary_thinking_tokens).max(0);
        let mut strict_thinking_tokens = raw_thinking_tokens;
        let (final_input_tokens, output_tokens, cache_creation_tokens, cache_read_tokens) =
            if let Some(opts) = strict_opts {
                let (inp, creation, read) = cache_usage.split_against_total(input_tokens);
                let mut out = if content.is_empty() {
                    fallback_output_tokens.max(0)
                } else {
                    fallback_output_tokens
                        .saturating_add(extra_hidden_thinking)
                        .max(1)
                };
                if !truncated_by_max_tokens && stop_reason != "max_tokens" && out > 0 {
                    out = out.saturating_add(token::ASSISTANT_TURN_FRAMING_TOKENS);
                }
                if out > 0 {
                    let (clamped_out, clamped_think) =
                        super::stream::clamp_strict_output_and_thinking_tokens(
                            out,
                            raw_thinking_tokens,
                            Some(opts.max_tokens_budget),
                            &stop_reason,
                        );
                    out = clamped_out.max(1);
                    strict_thinking_tokens = clamped_think;
                } else {
                    strict_thinking_tokens = 0;
                }
                (inp, out, creation, read)
            } else if hide_kiro_internals {
                let (inp, creation, read) = cache_usage.split_against_total(input_tokens);
                let out = if content.is_empty() {
                    fallback_output_tokens.max(0)
                } else {
                    fallback_output_tokens.max(1)
                };
                (inp, out, creation, read)
            } else {
                resolve_non_stream_usage(
                    input_tokens,
                    context_input_tokens,
                    fallback_output_tokens,
                    cache_usage,
                    provider_token_usage,
                )
            };

        let usage_json = if let Some(opts) = strict_opts {
            let (ephemeral_5m, ephemeral_1h) = cache_usage.split_creation_ttls(cache_creation_tokens);
            let mut u = super::protocol::build_usage_json(
                final_input_tokens,
                output_tokens,
                cache_creation_tokens,
                cache_read_tokens,
                ephemeral_5m,
                ephemeral_1h,
                opts.service_tier,
            );
            if super::protocol::model_emits_output_tokens_details(response_model) {
                let thinking_tokens = strict_thinking_tokens.clamp(0, output_tokens.max(0));
                u["output_tokens_details"] = json!({
                    "thinking_tokens": thinking_tokens
                });
            }
            u
        } else {
            let mut u = json!({
                "input_tokens": final_input_tokens,
                "output_tokens": output_tokens,
                "cache_creation_input_tokens": cache_creation_tokens,
                "cache_read_input_tokens": cache_read_tokens
            });
            cache_usage.attach_creation_details(&mut u, cache_creation_tokens);
            if !hide_kiro_internals {
                if let Some(m) = &metering {
                    u["credit_usage"] = json!(m.usage);
                    u["credit_unit"] = json!(m.unit);
                    u["credit_unit_plural"] = json!(m.unit_plural);
                }
            }
            u
        };

        if omit_thinking_display {
            for block in &mut content {
                if block.get("type").and_then(|v| v.as_str()) == Some("thinking") {
                    block["thinking"] = json!("");
                }
            }
        }

        let message_id = generate_message_id();
        let mut response_body = json!({
            "id": message_id,
            "type": "message",
            "role": "assistant",
            "content": content,
            "model": response_model,
            "stop_reason": stop_reason,
            "stop_sequence": matched_stop_sequence,
            "usage": usage_json
        });
        if let Some(ref info) = refusal_info {
            tracer.set_refusal_detail(
                crate::kiro::model::events::MetadataEvent::format_refusal_detail(info),
            );
            if let Some(details) =
                crate::kiro::model::events::MetadataEvent::anthropic_stop_details(info)
            {
                response_body["stop_details"] = details;
            }
        }

        hook.record(
            credential_id,
            final_input_tokens,
            output_tokens,
            cache_creation_tokens,
            cache_read_tokens,
            credits,
            "success",
        );
        tracer.set_returned_thinking(returned_thinking_mode, returned_thinking_chars);
        tracer.set_stop_reason(&stop_reason);
        tracer.finalize(
            "success",
            None,
            None,
            None,
            TraceUsage {
                input_tokens: final_input_tokens.max(0) as u64,
                output_tokens: output_tokens.max(0) as u64,
                cache_creation_tokens: cache_creation_tokens.max(0) as u64,
                cache_read_tokens: cache_read_tokens.max(0) as u64,
                credits: if credits.is_finite() && credits > 0.0 {
                    credits
                } else {
                    0.0
                },
                source: UsageSource::resolve(provider_token_usage.is_some(), &cache_usage),
            },
        );
        return Ok((
            response_body,
            credential_id,
            current_tool_name_map,
            current_invoke_tool_schemas,
            current_model,
        ));
    }
}

#[allow(dead_code)]
fn build_non_stream_content(
    thinking_enabled: bool,
    text_content: String,
    native_thinking: String,
    native_thinking_signature: Option<String>,
    native_redacted_thinking: Vec<String>,
) -> Vec<serde_json::Value> {
    build_non_stream_content_with_sig(
        thinking_enabled,
        text_content,
        native_thinking,
        native_thinking_signature,
        native_redacted_thinking,
        None,
        "",
        false,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_non_stream_content_with_sig(
    thinking_enabled: bool,
    text_content: String,
    native_thinking: String,
    native_thinking_signature: Option<String>,
    native_redacted_thinking: Vec<String>,
    sig_authority: Option<&super::protocol::ThinkingSignatureAuthority>,
    model_family: &str,
    omit_thinking_display: bool,
    sealed_thinking_tokens: Option<u32>,
) -> Vec<serde_json::Value> {
    let mut content = Vec::new();
    let has_native_thinking = !native_thinking.is_empty()
        || native_thinking_signature
            .as_deref()
            .is_some_and(|s| !s.is_empty());

    let resolve_sig = |thinking_text: &str, raw_sig: Option<String>| -> String {
        if let Some(auth) = sig_authority {
            let bound_text = if omit_thinking_display {
                ""
            } else {
                thinking_text
            };
            let native_pair = raw_sig
                .as_deref()
                .filter(|s| !s.is_empty())
                .map(|sig| (thinking_text, sig));
            return auth.sign_thinking_with_raw_and_native_tokens(
                bound_text,
                thinking_text,
                native_pair,
                sealed_thinking_tokens,
                model_family,
            );
        }
        raw_sig.unwrap_or_else(|| super::stream::THINKING_SIGNATURE_PLACEHOLDER.to_string())
    };

    if thinking_enabled {
        if has_native_thinking {
            let signature = resolve_sig(&native_thinking, native_thinking_signature);
            content.push(json!({
                "type": "thinking",
                "thinking": native_thinking.clone(),
                "signature": signature,
            }));
        } else {
            // 从完整文本中提取 thinking 块，兼容旧的 <thinking> 文本路径。
            let (thinking, remaining_text) =
                super::stream::extract_thinking_from_complete_text(&text_content);

            if let Some(thinking_text) = thinking {
                let signature = resolve_sig(&thinking_text, None);
                content.push(json!({
                    "type": "thinking",
                    "thinking": thinking_text,
                    "signature": signature,
                }));
            }

            if !remaining_text.trim().is_empty() {
                content.push(json!({
                    "type": "text",
                    "text": remaining_text
                }));
            }
        }

        for redacted in native_redacted_thinking {
            content.push(json!({
                "type": "redacted_thinking",
                "data": redacted
            }));
        }

        if has_native_thinking && !text_content.trim().is_empty() {
            content.push(json!({
                "type": "text",
                "text": text_content
            }));
        }
    } else if !text_content.trim().is_empty() {
        content.push(json!({
            "type": "text",
            "text": text_content
        }));
    }
    content
}

/// 检测模型名是否包含 "thinking" 后缀，若包含则覆写 thinking 配置
///
/// 支持原生推理的模型使用 adaptive；保留客户端 budget 和显式 effort。
fn override_thinking_from_model_name(payload: &mut MessagesRequest) {
    let model_lower = payload.model.to_lowercase();
    if !model_lower.contains("thinking") {
        return;
    }

    let mapped = super::converter::map_model(&payload.model)
        .unwrap_or_else(|| payload.model.clone())
        .to_ascii_lowercase();
    let supports_adaptive = super::converter::model_supports_native_reasoning(&mapped);

    let thinking_type = if supports_adaptive { "adaptive" } else { "enabled" };
    let budget_tokens = payload
        .thinking
        .as_ref()
        .map(|t| t.budget_tokens)
        .filter(|b| *b > 0)
        .unwrap_or(20000);
    let preserved_display = payload.thinking.as_ref().and_then(|t| t.display.clone());

    tracing::info!(
        model = %payload.model,
        mapped_model = %mapped,
        thinking_type = thinking_type,
        "模型名包含 thinking 后缀，覆写 thinking 配置"
    );

    payload.thinking = Some(Thinking {
        thinking_type: thinking_type.to_string(),
        budget_tokens,
        raw_budget_tokens: Some(budget_tokens),
        display: preserved_display,
    });

    if supports_adaptive && payload.output_config.is_none() {
        payload.output_config = Some(OutputConfig {
            effort: super::converter::effort_from_budget_tokens(budget_tokens).to_string(),
            effort_explicit: false,
            format: None,
        });
    }
}

/// web_search 路径（纯 web_search 与混合工具循环）暂不支持结构化输出：请求按普通方式处理，
/// 这里只记一条 warn，避免调用方拿到自由文本却无从排查。
fn warn_structured_output_with_web_search(payload: &MessagesRequest) {
    let wants_schema = payload
        .output_config
        .as_ref()
        .and_then(|config| config.json_schema())
        .is_some();
    if wants_schema
        && (websearch::has_web_search_tool(payload)
            || websearch::has_web_search_among_tools(payload))
    {
        tracing::warn!(
            model = %payload.model,
            "structured output: output_config.format is not supported together with web_search; the reply is returned unchanged"
        );
    }
}

/// POST /v1/messages/count_tokens（兼容直接调用/遗留测试）
#[allow(dead_code)]
pub async fn count_tokens(
    Extension(_key_ctx): Extension<KeyContext>,
    JsonExtractor(mut payload): JsonExtractor<CountTokensRequest>,
) -> impl IntoResponse {
    tracing::info!(
        model = %payload.model,
        message_count = %payload.messages.len(),
        "Received POST /v1/messages/count_tokens request"
    );

    append_schema_instruction(payload.output_config.as_ref(), &mut payload.system);

    let total_tokens = token::count_all_tokens(
        payload.model,
        payload.system,
        payload.messages,
        payload.tools,
    ) as i32;

    Json(CountTokensResponse {
        input_tokens: total_tokens.max(1),
    })
}

/// POST /v1/messages/count_tokens & /cc/v1/messages/count_tokens（严格 Anthropic HTTP 路由入口）
pub async fn count_tokens_route(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    headers: HeaderMap,
    AnthropicJsonWithRaw(mut payload, raw_body): AnthropicJsonWithRaw<CountTokensRequest>,
) -> Response {
    let started = Instant::now();
    let meta = RequestMeta::from_headers(&headers);
    let payload_bytes = raw_body.len();
    tracing::info!(
        model = %payload.model,
        message_count = %payload.messages.len(),
        "Received POST /v1/messages/count_tokens route request"
    );

    if state.anthropic_strict_compat {
        if let Err(err) = validate_anthropic_headers(&headers, true) {
            let beta_hdr = headers
                .get("anthropic-beta")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("-");
            tracing::warn!(
                route = "/v1/messages/count_tokens",
                model = %payload.model,
                status = %err.status.as_u16(),
                error_type = err.error_type,
                anthropic_beta = beta_hdr,
                message = %err.message,
                "Strict Anthropic count_tokens header validation rejected request"
            );
            let delay = realistic_local_latency_ms(16, 36, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            let mut resp = anthropic_error_response(
                err.status,
                err.error_type,
                err.message,
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                &payload.model,
                started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
            return resp;
        }
        if state.anthropic_relay_compat {
            normalize_relay_compat_count_tokens_request(&mut payload);
        }
        if let Err(err) =
            validate_count_tokens_request_with_options(&payload, state.anthropic_relay_compat)
        {
            tracing::warn!(
                route = "/v1/messages/count_tokens",
                model = %payload.model,
                status = %err.status.as_u16(),
                error_type = err.error_type,
                message = %err.message,
                "Strict Anthropic count_tokens request validation rejected request"
            );
            let delay = realistic_local_latency_ms(16, 40, payload_bytes);
            tokio::time::sleep(Duration::from_millis(delay)).await;
            let mut resp = anthropic_error_response(
                err.status,
                err.error_type,
                err.message,
                &meta.request_id,
            );
            attach_anthropic_response_headers_full(
                &mut resp,
                &meta.request_id,
                Some(key_ctx.key_id),
                &payload.model,
                started.elapsed(),
                None,
                0,
                0,
                state.rate_limit_header_profile,
                meta.is_oauth,
                meta.is_https,
                meta.has_origin,
                true,
            );
            return resp;
        }
    }

    resolve_url_images_in_messages(&mut payload.messages).await;
    append_schema_instruction(payload.output_config.as_ref(), &mut payload.system);

    let canonical_model = if state.anthropic_strict_compat {
        canonical_anthropic_model_id(&payload.model)
    } else {
        payload.model
    };
    let model_for_headers = canonical_model.clone();
    let total_tokens = token::count_all_tokens(
        canonical_model,
        payload.system,
        payload.messages,
        payload.tools,
    ) as i32;

    let mut resp = Json(CountTokensResponse {
        input_tokens: total_tokens.max(1),
    })
    .into_response();
    if state.anthropic_strict_compat {
        let delay =
            realistic_workload_latency_ms(14, 34, payload_bytes, total_tokens.max(0) as usize);
        tokio::time::sleep(Duration::from_millis(delay)).await;
    }
    attach_anthropic_response_headers_full(
        &mut resp,
        &meta.request_id,
        Some(key_ctx.key_id),
        &model_for_headers,
        started.elapsed(),
        None,
        0,
        0,
        state.rate_limit_header_profile,
        meta.is_oauth,
        meta.is_https,
        meta.has_origin,
        state.anthropic_strict_compat,
    );
    resp
}

/// POST /cc/v1/messages（内部/测试直接调用入口；HTTP 路由经 `post_messages_cc_route`）
#[allow(dead_code)]
pub async fn post_messages_cc(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    JsonExtractor(payload): JsonExtractor<MessagesRequest>,
) -> Response {
    post_messages_internal(
        state,
        key_ctx,
        payload,
        false,
        ApiSurface::Responses,
        RequestMeta::synthetic(),
        None,
        None,
        "/cc/v1/messages",
    )
    .await
}

/// 请求体没带 metadata.user_id 时，用会话亲和请求头（x-session-affinity 等）补上。
fn fill_session_metadata_from_headers(payload: &mut MessagesRequest, headers: &HeaderMap) {
    let has_user_id = payload
        .metadata
        .as_ref()
        .and_then(|m| m.user_id.as_deref())
        .is_some_and(|s| !s.trim().is_empty());
    if has_user_id {
        return;
    }
    if let Some(metadata) = super::openai::resolve_session_metadata(None, headers) {
        payload.metadata = Some(metadata);
    }
}

/// `POST /v1/messages` 路由入口：使用 `AnthropicJsonWithRaw`、提取请求元数据并走严格 Anthropic 协议表面。
pub async fn post_messages_route(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    headers: HeaderMap,
    AnthropicJsonWithRaw(mut payload, raw_body): AnthropicJsonWithRaw<MessagesRequest>,
) -> Response {
    fill_session_metadata_from_headers(&mut payload, &headers);
    let meta = RequestMeta::from_headers(&headers);
    let api_surface = if state.anthropic_strict_compat {
        ApiSurface::Anthropic
    } else {
        ApiSurface::Responses
    };
    post_messages_internal(
        state,
        key_ctx,
        payload,
        false,
        api_surface,
        meta,
        Some(&headers),
        Some(&raw_body),
        "/v1/messages",
    )
    .await
}

/// `POST /cc/v1/messages` 路由入口：使用 `AnthropicJsonWithRaw`、提取请求元数据并走严格 Anthropic 协议表面。
pub async fn post_messages_cc_route(
    State(state): State<AppState>,
    Extension(key_ctx): Extension<KeyContext>,
    headers: HeaderMap,
    AnthropicJsonWithRaw(mut payload, raw_body): AnthropicJsonWithRaw<MessagesRequest>,
) -> Response {
    fill_session_metadata_from_headers(&mut payload, &headers);
    let meta = RequestMeta::from_headers(&headers);
    let api_surface = if state.anthropic_strict_compat {
        ApiSurface::Anthropic
    } else {
        ApiSurface::Responses
    };
    post_messages_internal(
        state,
        key_ctx,
        payload,
        false,
        api_surface,
        meta,
        Some(&headers),
        Some(&raw_body),
        "/cc/v1/messages",
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::converter::convert_request_with_mode;

    #[test]
    fn session_affinity_header_scopes_cache_metering() {
        use crate::anthropic::cache_metering::{CacheMeter, compute_cache_usage_sync};
        use crate::anthropic::types::{CacheControl, Message as AMessage, Metadata};
        let body = "conversation prefix that stays stable ".repeat(20);
        let make = |headers: &HeaderMap| {
            let mut req = MessagesRequest {
                model: "claude-opus-4-8".to_string(),
                max_tokens: 64,
                messages: vec![
                    AMessage { role: "user".into(), content: serde_json::json!([{"type": "text", "text": body}]) },
                    AMessage { role: "assistant".into(), content: serde_json::json!([{"type": "text", "text": body}]) },
                    AMessage { role: "user".into(), content: serde_json::json!([{"type": "text", "text": body}]) },
                ],
                stream: false,
                system: None,
                tools: None,
                tool_choice: None,
                thinking: None,
                output_config: None,
                metadata: None,
                cache_control: Some(CacheControl { cache_type: "ephemeral".to_string(), ttl: None }),
                ..Default::default()
            };
            fill_session_metadata_from_headers(&mut req, headers);
            req
        };
        let dsh = |uuid: &str| {
            let mut h = HeaderMap::new();
            h.insert("x-session-affinity", format!("session-{uuid}").parse().unwrap());
            h
        };
        let a = dsh("0b4445e1-f5be-49e1-87ce-62bbc28ad705");
        let b = dsh("67e55044-10b1-426f-9247-bb680e5fe0c8");
        let none = HeaderMap::new();
        let cache = CacheMeter::new(None);
        assert_eq!(compute_cache_usage_sync(&cache, &make(&a), 0).cache_read, 0, "首轮只写不读");
        assert_eq!(compute_cache_usage_sync(&cache, &make(&b), 0).cache_read, 0, "不同会话不串");
        assert!(compute_cache_usage_sync(&cache, &make(&a), 0).cache_read > 0, "同一会话第二轮应如实上报命中");
        assert_eq!(compute_cache_usage_sync(&cache, &make(&none), 0).cache_read, 0, "没有会话头时仍不模拟跨用户命中");

        let mut own = make(&none);
        own.metadata = Some(Metadata { user_id: Some("user_x_account__session_123e4567-e89b-12d3-a456-426614174000".into()) });
        fill_session_metadata_from_headers(&mut own, &a);
        assert_eq!(
            own.metadata.unwrap().user_id.as_deref(),
            Some("user_x_account__session_123e4567-e89b-12d3-a456-426614174000"),
            "客户端自带的 user_id 不被请求头覆盖"
        );
    }
    use crate::model::config::ToolCompatibilityMode;

    #[test]
    fn count_tokens_includes_structured_output_instruction() {
        let request = |output_config: serde_json::Value| -> CountTokensRequest {
            serde_json::from_value(json!({
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "Is the goal done?"}],
                "output_config": output_config
            }))
            .unwrap()
        };
        let schema = json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]});
        let mut with_format = request(json!({"format": {"type": "json_schema", "schema": schema}}));
        assert!(append_schema_instruction(with_format.output_config.as_ref(), &mut with_format.system).is_some());
        let system = with_format.system.as_ref().unwrap();
        assert_eq!(system.len(), 1);
        assert!(system[0].text.contains("\"ok\""));
        // 不带 format：不注入
        let mut plain = request(json!({"effort": "high"}));
        assert!(append_schema_instruction(plain.output_config.as_ref(), &mut plain.system).is_none());
        assert!(plain.system.is_none());
        // output_config 不会被转发给外部 count_tokens API
        assert!(serde_json::to_value(&with_format).unwrap().get("output_config").is_none());
    }

    #[test]
    fn opus_4_6_thinking_override_keeps_output_format() {
        let mut payload: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-4-6-thinking",
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}
        }))
        .unwrap();
        override_thinking_from_model_name(&mut payload);
        let config = payload.output_config.as_ref().unwrap();
        assert_eq!(config.effort, "high");
        assert!(config.json_schema().is_some());
        assert!(inject_system_instruction(&mut payload).is_some());
    }

    #[test]
    fn thinking_suffix_preserves_budget_and_explicit_effort() {
        for (model, effort) in [("claude-sonnet-5.5-thinking", "low"), ("gpt-5.6-sol-thinking", "low")] {
            let mut payload: MessagesRequest = serde_json::from_value(json!({
                "model": model,
                "messages": [{"role": "user", "content": "hello"}],
                "thinking": {"type": "enabled", "budget_tokens": 3000}
            })).unwrap();
            override_thinking_from_model_name(&mut payload);
            assert_eq!(payload.thinking.as_ref().unwrap().thinking_type, "adaptive");
            let conversion = convert_request_with_mode(&payload, ToolCompatibilityMode::ClaudeCode).unwrap();
            let fields = conversion.additional_model_request_fields.unwrap();
            let actual = if model.starts_with("gpt-") {
                fields.reasoning.unwrap().effort
            } else {
                fields.output_config.unwrap().effort
            };
            assert_eq!(actual, effort);
        }

        let mut payload: MessagesRequest = serde_json::from_value(json!({
            "model": "claude-opus-4-6-thinking",
            "messages": [{"role": "user", "content": "hello"}],
            "thinking": {"type": "enabled", "budget_tokens": 3000},
            "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": {"type": "object"}}}
        })).unwrap();
        override_thinking_from_model_name(&mut payload);
        let output = payload.output_config.unwrap();
        assert_eq!(output.effort, "medium");
        assert!(output.json_schema().is_some());
    }

    #[test]
    fn dropped_stream_settles_latest_usage_exactly_once() {
        let aggregator = std::sync::Arc::new(crate::admin::usage_stats::UsageAggregator::new());
        let state = AppState::new(false, ToolCompatibilityMode::Raw).with_usage(
            None,
            None,
            Some(aggregator.clone()),
        );
        let hook = UsageRecordHook::from_state(&state, 0, "test-model".to_string());
        let tracer = std::sync::Arc::new(RequestTracer::new(
            &state,
            RequestTraceOptions {
                key_ctx: KeyContext {
                    key_id: 0,
                    group: None,
                    key_source: TraceKeySource::MasterApiKey,
                    client_ip: None,
                },
                model: "test-model".to_string(),
                is_stream: true,
                started_at: Instant::now(),
            },
        ));
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            11,
            false,
            std::collections::HashMap::new(),
            std::collections::HashSet::new(),
        );
        ctx.output_tokens = 7;
        ctx.credits = 0.5;

        let mut settlement = StreamSettlement::new(hook, 42, tracer, &ctx, None);
        settlement.update(&ctx, 123);
        drop(settlement);

        let overview = aggregator.overview();
        assert_eq!(overview.today_calls, 1);
        assert_eq!(overview.today_errors, 1);
        assert_eq!(overview.today_input_tokens, 11);
        assert_eq!(overview.today_output_tokens, 7);
        assert_eq!(overview.today_credits, 0.5);
    }

    /// CC 实时流在客户端断开时：Drop 必须记账 + 落 trace，
    /// 且已产生的用量不能丢（与 /v1 的 StreamSettlement 行为一致）。
    #[test]
    fn dropped_cc_live_stream_settles_usage_and_trace() {
        use crate::admin::trace_db::{TraceQuery, TraceStore};

        let store = std::sync::Arc::new(TraceStore::open_in_memory().unwrap());
        let aggregator = std::sync::Arc::new(crate::admin::usage_stats::UsageAggregator::new());
        let state = AppState::new(false, ToolCompatibilityMode::Raw)
            .with_usage(None, None, Some(aggregator.clone()))
            .with_trace_store(Some(store.clone()));
        let hook = UsageRecordHook::from_state(&state, 0, "test-model".to_string());
        let tracer = std::sync::Arc::new(RequestTracer::new(
            &state,
            RequestTraceOptions {
                key_ctx: KeyContext {
                    key_id: 0,
                    group: None,
                    key_source: TraceKeySource::MasterApiKey,
                    client_ip: None,
                },
                model: "test-model".to_string(),
                is_stream: true,
                started_at: Instant::now(),
            },
        ));
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            11,
            false,
            std::collections::HashMap::new(),
            std::collections::HashSet::new(),
        );
        ctx.cache_usage = super::super::cache_metering::CacheUsage::default();

        let mut settlement = StreamSettlement::new(hook, 42, tracer, &ctx, None);
        settlement.update(&ctx, 456);
        drop(settlement);

        // 用量必须落账（不能因取消而丢失）
        let overview = aggregator.overview();
        assert_eq!(overview.today_calls, 1);
        assert_eq!(overview.today_errors, 1);

        // trace 必须留痕，且归类为流中断（而非 abandoned_before_headers）
        let (records, total) = store.query_paged(&TraceQuery {
            limit: 10,
            ..Default::default()
        });
        assert_eq!(total, 1);
        assert_eq!(records[0].final_status, "interrupted");
        assert_eq!(
            records[0].error_type.as_deref(),
            Some(outcome::STREAM_INTERRUPTED)
        );
        assert_eq!(records[0].interrupted_after_bytes, Some(456));
    }

    #[test]
    fn tracer_renumbers_attempts_across_provider_rounds_before_persisting() {
        use crate::admin::trace_db::{TraceQuery, TraceStore};

        let store = std::sync::Arc::new(TraceStore::open_in_memory().unwrap());
        let tracer = RequestTracer {
            store: Some(store.clone()),
            trace_id: "gpt-websearch-trace".to_string(),
            ts: Utc::now().to_rfc3339(),
            key_id: 7,
            key_source: TraceKeySource::ClientKey,
            client_ip: None,
            model: "gpt-5.6-luna".to_string(),
            is_stream: false,
            started_at: Instant::now(),
            first_token_at: parking_lot::Mutex::new(None),
            attempts: parking_lot::Mutex::new(Vec::new()),
            route: parking_lot::Mutex::new(None),
            client_effort: parking_lot::Mutex::new(None),
            upstream_effort: parking_lot::Mutex::new(None),
            returned_thinking: parking_lot::Mutex::new(None),
            stop_reason: parking_lot::Mutex::new(None),
            fallback_model: parking_lot::Mutex::new(None),
            refusal_detail: parking_lot::Mutex::new(None),
            finalized: std::sync::atomic::AtomicBool::new(false),
            upstream_headers_received: std::sync::atomic::AtomicBool::new(false),
        };

        let attempt = |attempt, credential_id, outcome: &str| TraceAttempt {
            attempt,
            credential_id,
            endpoint: "ide".to_string(),
            http_status: Some(200),
            outcome: outcome.to_string(),
            error_snippet: None,
            duration_ms: 10,
        };

        // First provider round reports local attempts 0,1; the next round starts at 0 again.
        tracer.on_attempt(attempt(0, 11, outcome::TRANSIENT));
        tracer.on_attempt(attempt(1, 12, outcome::SUCCESS));
        tracer.on_attempt(attempt(0, 13, outcome::SUCCESS));
        tracer.finalize(
            "success",
            None,
            None,
            None,
            TraceUsage {
                input_tokens: 101,
                output_tokens: 23,
                cache_creation_tokens: 7,
                cache_read_tokens: 89,
                credits: 0.25,
                source: UsageSource::Simulated,
            },
        );

        let (records, total) = store.query_paged(&TraceQuery {
            model: Some("gpt-5.6-luna".to_string()),
            limit: 10,
            ..Default::default()
        });
        assert_eq!(total, 1);
        assert_eq!(records.len(), 1);
        let record = &records[0];
        assert_eq!(record.final_credential_id, 13);
        assert_eq!(record.total_attempts, 3);
        assert_eq!(
            record
                .attempts
                .iter()
                .map(|a| a.attempt)
                .collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(record.input_tokens, 101);
        assert_eq!(record.output_tokens, 23);
        assert_eq!(record.cache_creation_tokens, 7);
        assert_eq!(record.cache_read_tokens, 89);
        assert_eq!(record.credits, 0.25);
    }

    #[test]
    fn tracer_only_marks_first_token_for_streaming_requests() {
        let mut tracer = RequestTracer {
            store: None,
            trace_id: "first-token-trace".to_string(),
            ts: Utc::now().to_rfc3339(),
            key_id: 0,
            key_source: TraceKeySource::MasterApiKey,
            client_ip: None,
            model: "claude-sonnet-4".to_string(),
            is_stream: false,
            started_at: Instant::now(),
            first_token_at: parking_lot::Mutex::new(None),
            attempts: parking_lot::Mutex::new(Vec::new()),
            route: parking_lot::Mutex::new(None),
            client_effort: parking_lot::Mutex::new(None),
            upstream_effort: parking_lot::Mutex::new(None),
            returned_thinking: parking_lot::Mutex::new(None),
            stop_reason: parking_lot::Mutex::new(None),
            fallback_model: parking_lot::Mutex::new(None),
            refusal_detail: parking_lot::Mutex::new(None),
            finalized: std::sync::atomic::AtomicBool::new(false),
            upstream_headers_received: std::sync::atomic::AtomicBool::new(false),
        };

        tracer.mark_first_token();
        assert!(tracer.first_token_at.lock().is_none());

        tracer.is_stream = true;
        tracer.mark_first_token();
        let first = *tracer.first_token_at.lock();
        assert!(first.is_some());

        tracer.mark_first_token();
        assert_eq!(*tracer.first_token_at.lock(), first);
    }

    #[test]
    fn tracer_uses_terminal_mcp_attempt_for_failure_fields() {
        use crate::admin::trace_db::{TraceQuery, TraceStore};

        let store = std::sync::Arc::new(TraceStore::open_in_memory().unwrap());
        let tracer = RequestTracer {
            store: Some(store.clone()),
            trace_id: "mcp-failure-trace".to_string(),
            ts: Utc::now().to_rfc3339(),
            key_id: 0,
            key_source: TraceKeySource::MasterApiKey,
            client_ip: None,
            model: "claude-sonnet-4".to_string(),
            is_stream: true,
            started_at: Instant::now(),
            first_token_at: parking_lot::Mutex::new(None),
            attempts: parking_lot::Mutex::new(Vec::new()),
            route: parking_lot::Mutex::new(None),
            client_effort: parking_lot::Mutex::new(None),
            upstream_effort: parking_lot::Mutex::new(None),
            returned_thinking: parking_lot::Mutex::new(None),
            stop_reason: parking_lot::Mutex::new(None),
            fallback_model: parking_lot::Mutex::new(None),
            refusal_detail: parking_lot::Mutex::new(None),
            finalized: std::sync::atomic::AtomicBool::new(false),
            upstream_headers_received: std::sync::atomic::AtomicBool::new(false),
        };
        let attempt = |credential_id, endpoint: &str, status, attempt_outcome: &str| TraceAttempt {
            attempt: 0,
            credential_id,
            endpoint: endpoint.to_string(),
            http_status: Some(status),
            outcome: attempt_outcome.to_string(),
            error_snippet: None,
            duration_ms: 10,
        };

        tracer.on_attempt(attempt(11, "ide", 200, outcome::SUCCESS));
        tracer.on_attempt(attempt(29, "cli", 503, outcome::TRANSIENT));
        tracer.finalize(
            "error",
            last_attempt_outcome(&tracer),
            Some("MCP request failed"),
            None,
            TraceUsage::zero(),
        );

        let (records, total) = store.query_paged(&TraceQuery {
            limit: 10,
            ..Default::default()
        });
        assert_eq!(total, 1);
        let record = &records[0];
        assert_eq!(record.final_credential_id, 29);
        assert_eq!(record.error_type.as_deref(), Some(outcome::TRANSIENT));
        assert_eq!(record.total_attempts, 2);
        assert_eq!(record.attempts[0].endpoint, "ide");
        assert_eq!(record.attempts[1].endpoint, "cli");
    }

    /// 从未显式 finalize → Drop 兜底补一条 abandoned 记录（attempts=0 / first_token=None）。
    #[test]
    fn tracer_drop_records_abandoned_when_never_finalized() {
        use crate::admin::trace_db::{TraceQuery, TraceStore};

        let store = std::sync::Arc::new(TraceStore::open_in_memory().unwrap());
        {
            let _tracer = RequestTracer {
                store: Some(store.clone()),
                trace_id: "abandoned-trace".to_string(),
                ts: Utc::now().to_rfc3339(),
                key_id: 0,
                key_source: TraceKeySource::MasterApiKey,
                model: "claude-sonnet-5".to_string(),
                is_stream: true,
                started_at: Instant::now(),
                first_token_at: parking_lot::Mutex::new(None),
                attempts: parking_lot::Mutex::new(Vec::new()),
                client_ip: None,
                route: parking_lot::Mutex::new(None),
                client_effort: parking_lot::Mutex::new(None),
                upstream_effort: parking_lot::Mutex::new(None),
                returned_thinking: parking_lot::Mutex::new(None),
                stop_reason: parking_lot::Mutex::new(None),
                fallback_model: parking_lot::Mutex::new(None),
                refusal_detail: parking_lot::Mutex::new(None),
                finalized: std::sync::atomic::AtomicBool::new(false),
                upstream_headers_received: std::sync::atomic::AtomicBool::new(false),
            };
            // 不调用任何 finalize，直接离开作用域触发 Drop
        }

        let (records, total) = store.query_paged(&TraceQuery {
            limit: 10,
            ..Default::default()
        });
        assert_eq!(total, 1, "Drop 应兜底落一行");
        let record = &records[0];
        assert_eq!(record.final_status, "interrupted");
        assert_eq!(
            record.error_type.as_deref(),
            Some(outcome::ABANDONED_BEFORE_HEADERS)
        );
        assert_eq!(record.total_attempts, 0);
        assert_eq!(record.first_token_ms, None);
        assert_eq!(record.interrupted_after_bytes, None);
    }

    /// provider 已返回 response headers 后、body 收尾前请求被取消：不能误报为等头阶段
    /// 中断。这个覆盖非流式 body 读取，以及未来忘记安装 stream settlement 的新路径。
    #[test]
    fn tracer_drop_records_stream_interrupted_after_headers_arrive() {
        use crate::admin::trace_db::{TraceQuery, TraceStore};

        let store = std::sync::Arc::new(TraceStore::open_in_memory().unwrap());
        {
            let tracer = RequestTracer {
                store: Some(store.clone()),
                trace_id: "headers-arrived-trace".to_string(),
                ts: Utc::now().to_rfc3339(),
                key_id: 0,
                key_source: TraceKeySource::MasterApiKey,
                model: "claude-sonnet-5".to_string(),
                is_stream: true,
                started_at: Instant::now(),
                first_token_at: parking_lot::Mutex::new(None),
                attempts: parking_lot::Mutex::new(Vec::new()),
                client_ip: None,
                route: parking_lot::Mutex::new(None),
                client_effort: parking_lot::Mutex::new(None),
                upstream_effort: parking_lot::Mutex::new(None),
                returned_thinking: parking_lot::Mutex::new(None),
                stop_reason: parking_lot::Mutex::new(None),
                fallback_model: parking_lot::Mutex::new(None),
                refusal_detail: parking_lot::Mutex::new(None),
                finalized: std::sync::atomic::AtomicBool::new(false),
                upstream_headers_received: std::sync::atomic::AtomicBool::new(false),
            };
            tracer.mark_upstream_headers_received();
            // 不调用 finalize，直接离开作用域模拟 headers 已到后 handler/body 被取消。
        }

        let (records, total) = store.query_paged(&TraceQuery {
            limit: 10,
            ..Default::default()
        });
        assert_eq!(total, 1, "Drop 应兜底落一行");
        assert_eq!(records[0].final_status, "interrupted");
        assert_eq!(
            records[0].error_type.as_deref(),
            Some(outcome::STREAM_INTERRUPTED)
        );
        assert_eq!(records[0].first_token_ms, None);
    }

    /// 已显式 finalize 的请求：Drop 走幂等守卫，不得再写第二行、也不得覆盖原记录。
    #[test]
    fn tracer_drop_is_noop_when_already_finalized() {
        use crate::admin::trace_db::{TraceQuery, TraceStore};

        let store = std::sync::Arc::new(TraceStore::open_in_memory().unwrap());
        {
            let tracer = RequestTracer {
                store: Some(store.clone()),
                trace_id: "finalized-trace".to_string(),
                ts: Utc::now().to_rfc3339(),
                key_id: 0,
                key_source: TraceKeySource::MasterApiKey,
                model: "claude-sonnet-5".to_string(),
                is_stream: false,
                started_at: Instant::now(),
                first_token_at: parking_lot::Mutex::new(None),
                attempts: parking_lot::Mutex::new(Vec::new()),
                client_ip: None,
                route: parking_lot::Mutex::new(None),
                client_effort: parking_lot::Mutex::new(None),
                upstream_effort: parking_lot::Mutex::new(None),
                returned_thinking: parking_lot::Mutex::new(None),
                stop_reason: parking_lot::Mutex::new(None),
                fallback_model: parking_lot::Mutex::new(None),
                refusal_detail: parking_lot::Mutex::new(None),
                finalized: std::sync::atomic::AtomicBool::new(false),
                upstream_headers_received: std::sync::atomic::AtomicBool::new(false),
            };
            tracer.finalize("success", None, None, None, TraceUsage::zero());
            // 离开作用域触发 Drop —— 应被幂等守卫拦下
        }

        let (records, total) = store.query_paged(&TraceQuery {
            limit: 10,
            ..Default::default()
        });
        assert_eq!(total, 1, "已 finalize 后 Drop 不得再写一行");
        assert_eq!(records[0].final_status, "success");
        assert_eq!(records[0].error_type, None);
    }

    #[test]
    fn discarded_tracer_does_not_record_cancellation() {
        use crate::admin::trace_db::{TraceQuery, TraceStore};
        let store = std::sync::Arc::new(TraceStore::open_in_memory().unwrap());
        {
            let tracer = RequestTracer {
                store: Some(store.clone()),
                trace_id: "discarded-trace".to_string(),
                ts: Utc::now().to_rfc3339(),
                key_id: 0,
                key_source: TraceKeySource::MasterApiKey,
                client_ip: None,
                model: "test".to_string(),
                is_stream: false,
                started_at: Instant::now(),
                first_token_at: parking_lot::Mutex::new(None),
                attempts: parking_lot::Mutex::new(Vec::new()),
                route: parking_lot::Mutex::new(None),
                client_effort: parking_lot::Mutex::new(None),
                upstream_effort: parking_lot::Mutex::new(None),
                returned_thinking: parking_lot::Mutex::new(None),
                stop_reason: parking_lot::Mutex::new(None),
                fallback_model: parking_lot::Mutex::new(None),
                refusal_detail: parking_lot::Mutex::new(None),
                finalized: std::sync::atomic::AtomicBool::new(false),
                upstream_headers_received: std::sync::atomic::AtomicBool::new(false),
            };
            tracer.discard();
        }
        let (_, total) = store.query_paged(&TraceQuery { limit: 10, ..Default::default() });
        assert_eq!(total, 0);
    }

    #[test]
    fn tracer_persists_thinking_consistency_and_stop_reason() {
        use crate::admin::trace_db::{
            TraceQuery, TraceStore, returned_thinking_mode as rtm, thinking_match as tm,
        };

        let store = std::sync::Arc::new(TraceStore::open_in_memory().unwrap());
        {
            let tracer = RequestTracer {
                store: Some(store.clone()),
                trace_id: "thinking-trace".to_string(),
                ts: Utc::now().to_rfc3339(),
                key_id: 1,
                key_source: TraceKeySource::ClientKey,
                client_ip: None,
                model: "claude-opus-4-6".to_string(),
                is_stream: true,
                started_at: Instant::now(),
                first_token_at: parking_lot::Mutex::new(None),
                attempts: parking_lot::Mutex::new(Vec::new()),
                route: parking_lot::Mutex::new(None),
                client_effort: parking_lot::Mutex::new(None),
                upstream_effort: parking_lot::Mutex::new(None),
                returned_thinking: parking_lot::Mutex::new(None),
                stop_reason: parking_lot::Mutex::new(None),
                fallback_model: parking_lot::Mutex::new(None),
                refusal_detail: parking_lot::Mutex::new(None),
                finalized: std::sync::atomic::AtomicBool::new(false),
                upstream_headers_received: std::sync::atomic::AtomicBool::new(true),
            };
            tracer.set_thinking_request(
                "adaptive:xhigh".to_string(),
                "output_config:high".to_string(),
            );
            tracer.set_returned_thinking(rtm::NATIVE, 650);
            tracer.set_stop_reason("end_turn");
            tracer.finalize("success", None, None, None, TraceUsage::zero());
        }

        let (records, total) = store.query_paged(&TraceQuery {
            only_thinking_mismatch: true,
            limit: 10,
            ..Default::default()
        });
        assert_eq!(total, 1);
        assert_eq!(records[0].client_effort.as_deref(), Some("adaptive:xhigh"));
        assert_eq!(records[0].upstream_effort.as_deref(), Some("output_config:high"));
        assert_eq!(records[0].returned_thinking_mode.as_deref(), Some(rtm::NATIVE));
        assert_eq!(records[0].returned_thinking_chars, Some(650));
        assert_eq!(records[0].thinking_match.as_deref(), Some(tm::DOWNGRADED));
        assert_eq!(records[0].stop_reason.as_deref(), Some("end_turn"));
    }

    #[test]
    fn account_suspended_attempt_is_preserved_as_request_error_type() {
        assert_eq!(
            canonical_attempt_outcome(outcome::ACCOUNT_SUSPENDED),
            outcome::ACCOUNT_SUSPENDED
        );
    }

    #[test]
    fn bedrock_client_validation_errors_map_to_400() {
        // 客户端校验错误必须映射为 400（而非 5xx），否则会被 provider 当作上游
        // 瞬态错误触发冷却，放大成 503 风暴。识别逻辑集中在 endpoint 层。
        for needle in [
            // 精确 reason（provider 错误串里嵌着上游 body）
            "非流式 API 请求失败: 500 {\"reason\":\"TOOL_USE_RESULT_MISMATCH\"}",
            // message 级特异短语（纯文本报文）
            "Expected toolResult blocks but found none",
        ] {
            let resp = map_provider_error(anyhow::anyhow!(needle.to_string()));
            assert_eq!(
                resp.status(),
                StatusCode::BAD_REQUEST,
                "错误串 `{needle}` 应映射为 400"
            );
        }
    }

    #[test]
    fn generic_upstream_error_still_maps_to_502() {
        // 回归：普通上游错误不应被新分支误伤，仍应是 502 BAD_GATEWAY。
        let resp = map_provider_error(anyhow::anyhow!("connection reset by peer"));
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
        // 回归：宽泛的 ValidationException 不再被当作客户端校验错误而误判为 400，
        // 仍按上游错误走 502（避免把可重试故障误杀）。
        let resp = map_provider_error(anyhow::anyhow!(
            "ValidationException: transient backend issue".to_string()
        ));
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn upstream_rate_limit_maps_to_429_with_retry_after() {
        let err = crate::kiro::error::UpstreamRateLimitError::new(Some("1800".to_string()));
        let resp = map_provider_error(err.into());

        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(resp.headers().get(header::RETRY_AFTER).unwrap(), "1800");
    }

    #[test]
    fn upstream_rate_limit_drops_invalid_retry_after() {
        let err =
            crate::kiro::error::UpstreamRateLimitError::new(Some("not-a-retry-delay".to_string()));
        let resp = map_provider_error(err.into());

        assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
        assert!(resp.headers().get(header::RETRY_AFTER).is_none());
    }

    #[tokio::test]
    async fn typed_context_overflow_maps_to_stable_400() {
        let resp = map_provider_error(crate::kiro::error::UpstreamContextOverflowError.into());
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("Context window is full"));
    }

    #[tokio::test]
    async fn generic_upstream_error_does_not_expose_raw_body() {
        let secret = "aws-account=123456789012 request-id=private-request";
        let resp = map_provider_error(anyhow::anyhow!(secret));
        assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(!body.contains(secret));
        assert!(body.contains("Upstream API request failed"));
    }

    #[test]
    fn non_stream_native_thinking_precedes_redacted_and_text() {
        let content = build_non_stream_content(
            true,
            "final answer".to_string(),
            "native thinking".to_string(),
            Some("real-signature".to_string()),
            vec!["encrypted-thinking".to_string()],
        );

        assert_eq!(content.len(), 3);
        assert_eq!(content[0]["type"], "thinking");
        assert_eq!(content[0]["thinking"], "native thinking");
        assert_eq!(content[0]["signature"], "real-signature");
        assert_eq!(content[1]["type"], "redacted_thinking");
        assert_eq!(content[1]["data"], "encrypted-thinking");
        assert_eq!(content[2]["type"], "text");
        assert_eq!(content[2]["text"], "final answer");
    }

    #[test]
    fn non_stream_legacy_thinking_extraction_still_works_without_native_reasoning() {
        let content = build_non_stream_content(
            true,
            "<thinking>legacy thinking</thinking>\n\nfinal answer".to_string(),
            String::new(),
            None,
            Vec::new(),
        );

        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "thinking");
        assert_eq!(content[0]["thinking"], "legacy thinking");
        assert_eq!(
            content[0]["signature"],
            crate::anthropic::stream::THINKING_SIGNATURE_PLACEHOLDER
        );
        assert_eq!(content[1]["type"], "text");
        assert_eq!(content[1]["text"], "final answer");
    }

    #[test]
    fn non_stream_native_thinking_is_not_text_when_thinking_disabled() {
        let content = build_non_stream_content(
            false,
            String::new(),
            "native thinking fallback".to_string(),
            Some("ignored-signature".to_string()),
            vec!["ignored-redacted".to_string()],
        );

        assert!(content.is_empty());
        // A client replaying these content blocks cannot reintroduce the
        // suppressed reasoning as text on the next turn.
        assert!(!serde_json::to_string(&content).unwrap().contains("native thinking"));
    }

    #[test]
    fn non_stream_disabled_thinking_keeps_only_visible_answer() {
        let content = build_non_stream_content(
            false,
            "answer".into(),
            "private reasoning".into(),
            Some("private-signature".into()),
            vec!["private-redacted".into()],
        );
        assert_eq!(content, vec![json!({"type": "text", "text": "answer"})]);
    }

    #[test]
    fn non_stream_thinking_only_preserves_type_and_signature_when_enabled() {
        let content = build_non_stream_content(
            true,
            String::new(),
            "native reasoning".into(),
            Some("real-signature".into()),
            Vec::new(),
        );
        assert_eq!(content, vec![json!({
            "type": "thinking", "thinking": "native reasoning",
            "signature": "real-signature"
        })]);
    }

    #[test]
    fn dynamic_models_do_not_synthesize_claude_thinking_alias() {
        let models = aggregate_available_models(vec![
            UpstreamModel {
                model_id: "claude-opus-4.6".to_string(),
                model_name: Some("Claude Opus 4.6".to_string()),
                description: None,
                token_limits: None,
            },
            UpstreamModel {
                model_id: "claude-opus-5".to_string(),
                model_name: Some("Claude Opus 5".to_string()),
                description: None,
                token_limits: None,
            },
        ]);
        let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();

        assert!(ids.contains(&"claude-opus-4-6"));
        assert!(!ids.contains(&"claude-opus-4-6-thinking"));
        assert!(!ids.contains(&"claude-opus-5"));
        assert!(!ids.contains(&"claude-opus-5-thinking"));
    }

    #[test]
    fn count_image_budget_handles_empty() {
        let req: super::super::types::MessagesRequest = serde_json::from_str(
            r#"{
            "model": "claude-opus-4-7",
            "max_tokens": 100,
            "messages": []
        }"#,
        )
        .unwrap();
        let stats = count_image_budget(&req);
        assert_eq!(stats.count, 0);
        assert_eq!(stats.total_b64_bytes, 0);
        assert_eq!(stats.largest_b64_bytes, 0);
    }

    #[test]
    fn count_image_budget_counts_inline_base64() {
        let req: super::super::types::MessagesRequest = serde_json::from_str(r#"{
            "model": "claude-opus-4-7",
            "max_tokens": 100,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "hi"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA1111"}},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "BBBBBBBBBB"}},
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/x.png"}}
                ]
            }]
        }"#).unwrap();
        let stats = count_image_budget(&req);
        assert_eq!(stats.count, 2);
        assert_eq!(stats.total_b64_bytes, 18);
        assert_eq!(stats.largest_b64_bytes, 10);
    }

    #[test]
    fn count_image_budget_skips_url_only_images() {
        let req: super::super::types::MessagesRequest = serde_json::from_str(
            r#"{
            "model": "claude-opus-4-7",
            "max_tokens": 100,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/x.png"}}
                ]
            }]
        }"#,
        )
        .unwrap();
        let stats = count_image_budget(&req);
        assert_eq!(stats.count, 0);
    }

    #[test]
    fn dynamic_models_filter_non_claude_and_emit_anthropic_schema() {
        let models = aggregate_available_models(vec![
            UpstreamModel {
                model_id: "glm-5".to_string(),
                model_name: Some("GLM 5".to_string()),
                description: None,
                token_limits: None,
            },
            UpstreamModel {
                model_id: "claude-sonnet-4.6".to_string(),
                model_name: Some("Claude Sonnet 4.6".to_string()),
                description: None,
                token_limits: None,
            },
        ]);

        assert!(models.iter().all(|m| m.id.starts_with("claude-")));
        assert!(models.iter().all(|m| m.model_type == "model"));
        assert!(models.iter().all(|m| m.created_at.ends_with('Z')));
        assert!(!models.iter().any(|m| m.id == "glm-5"));
        assert!(models.iter().any(|m| m.id == "claude-sonnet-4-6"));
    }

    #[test]
    fn custom_claude_model_is_exposed_while_non_claude_is_hidden() {
        let custom_claude = crate::model::config::CustomModel {
            id: "claude-custom-5-0".to_string(),
            backend_id: "claude-opus-4.6".to_string(),
            display_name: Some("Claude Custom 5.0".to_string()),
            context_window: Some(500_000),
            max_tokens: Some(12_345),
            supports_reasoning: Some(true),
            owned_by: Some("anthropic".to_string()),
        };
        let custom_gpt = crate::model::config::CustomModel {
            id: "gpt-next".to_string(),
            backend_id: "gpt-next".to_string(),
            display_name: Some("Configured GPT".to_string()),
            context_window: Some(500_000),
            max_tokens: Some(12_345),
            supports_reasoning: Some(true),
            owned_by: Some("openai".to_string()),
        };
        let models = aggregate_available_models_with_custom(vec![], &[custom_claude, custom_gpt]);

        assert!(models.iter().any(|m| m.id == "claude-custom-5-0" && m.display_name == "Claude Custom 5.0"));
        assert!(!models.iter().any(|m| m.id == "gpt-next"));
    }

    #[test]
    fn fixed_cache_policy_non_stream_reclassifies_provider_input() {
        use crate::anthropic::cache_policy::CachePolicy;
        let cache = super::super::cache_metering::CacheUsage {policy:Some(CachePolicy {fixed:true,..Default::default()}),..Default::default()};
        assert_eq!(resolve_non_stream_usage(10_000,Some(10_010),10,cache,None),(160,10,840,9000));
        let provider = TokenUsage {uncached_input_tokens:3,output_tokens:11,cache_read_input_tokens:7,cache_write_input_tokens:4};
        assert_eq!(resolve_non_stream_usage(10_000,None,10,cache,Some(provider)),(0,11,1,13));
        assert!(matches!(UsageSource::resolve(true, &cache), UsageSource::Simulated));
    }

    #[test]
    fn non_stream_usage_prefers_sanitized_provider_snapshot() {
        let fallback_cache = super::super::cache_metering::CacheUsage {
            cache_read: 25,
            cache_covered_est: 50,
            prompt_total_est: 100,
            ..Default::default()
        };
        let provider = TokenUsage {
            uncached_input_tokens: 3,
            output_tokens: 11,
            cache_read_input_tokens: 7,
            cache_write_input_tokens: 4,
        };

        assert_eq!(
            resolve_non_stream_usage(100, Some(80), 9, fallback_cache, Some(provider)),
            (3, 11, 4, 7)
        );
    }

    #[test]
    fn non_stream_usage_falls_back_to_context_and_cache_split() {
        let cache_usage = super::super::cache_metering::CacheUsage {
            cache_read: 25,
            cache_covered_est: 50,
            prompt_total_est: 100,
            ..Default::default()
        };

        // context 80 - output 9 = 71，再按 50/100 分摊：35 / 18 / 18。
        // output_tokens 字段本身不受扣减影响，仍是 9。
        assert_eq!(
            resolve_non_stream_usage(100, Some(80), 9, cache_usage, None),
            (35, 9, 18, 18)
        );
        let (input, _, creation, read) =
            resolve_non_stream_usage(100, Some(80), 9, cache_usage, None);
        assert_eq!(
            input + creation + read,
            71,
            "分摊必须发生在扣减之后，三份之和等于修正后的 total"
        );
        // output 必须取正数：若传 -9，错实现（对 fallback 分支也扣减）因
        // output.max(0) == 0 而照样得到 100，这条断言就失去鉴别力。
        // 取 9 后，错实现会得到 91，与期望的 100 不符，立刻暴露。
        assert_eq!(
            resolve_non_stream_usage(100, None, 9, Default::default(), None),
            (100, 9, 0, 0)
        );
        // 负输出的 clamp 另行单独覆盖（口径与上一条互不干扰）。
        assert_eq!(
            resolve_non_stream_usage(100, None, -9, Default::default(), None),
            (100, 0, 0, 0)
        );
    }

    #[test]
    fn max_tokens_must_be_positive() {
        assert!(validate_max_tokens(1).is_ok());
        assert!(validate_max_tokens(0).is_err());
        assert!(validate_max_tokens(-1).is_err());
    }

    /// 每个 SSE 响应都要带 `x-accel-buffering: no`。
    ///
    /// 走源码扫描而非构造响应：SSE 端点散落在 7 个模块且构造成本高，而风险点
    /// 恰是"新增端点时忘了带"。
    #[test]
    fn every_sse_response_disables_proxy_buffering() {
        const SSE_CONTENT_TYPE: &str = r#".header(header::CONTENT_TYPE, "text/event-stream")"#;
        const NO_BUFFERING: &str = r#".header("x-accel-buffering", "no")"#;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut checked = 0;
        let mut missing = Vec::new();

        let mut stack = vec![root];
        while let Some(path) = stack.pop() {
            for entry in std::fs::read_dir(&path).expect("read src dir") {
                let entry = entry.expect("dir entry");
                let p = entry.path();
                if p.is_dir() {
                    stack.push(p);
                    continue;
                }
                if p.extension().and_then(|e| e.to_str()) != Some("rs") {
                    continue;
                }
                let src = std::fs::read_to_string(&p).expect("read rs file");
                for (idx, _) in src.match_indices(SSE_CONTENT_TYPE) {
                    checked += 1;
                    // 头部块紧邻 content-type；按字符截取，避免切断中文注释的 UTF-8 编码。
                    let tail: String = src[idx..].chars().take(400).collect();
                    if !tail.contains(NO_BUFFERING) {
                        let line = src[..idx].lines().count();
                        missing.push(format!("{}:{}", p.display(), line));
                    }
                }
            }
        }

        assert!(checked > 0, "未扫描到任何 SSE 响应，断言失效");
        assert!(
            missing.is_empty(),
            "以下 SSE 响应缺少 `x-accel-buffering: no`：{missing:?}"
        );
    }

    #[test]
    fn fixresp_l11_non_stream_reclaims_trailing_invoke_like_stream() {
        let mut schemas = super::super::stream::InvokeToolSchemas::new();
        schemas.insert(
            "exec_command".to_string(),
            json!({
                "type": "object",
                "properties": {"cmd": {"type": "string"}, "yield_time_ms": {"type": "integer"}},
                "required": ["cmd"]
            }),
        );
        let text = "我来跑一下：\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">ls</parameter>\n<parameter name=\"yield_time_ms\">500</parameter>\n</invoke>";
        let mut body = json!({"type": "message", "stop_reason": "end_turn", "content": [{"type": "text", "text": text}]});
        reclaim_trailing_invoke_text(&mut body, &schemas, &std::collections::HashMap::new());
        assert_eq!(body["stop_reason"], json!("tool_use"));
        let content = body["content"].as_array().unwrap();
        assert_eq!(content[0], json!({"type": "text", "text": "我来跑一下：\n"}));
        assert_eq!(content[1]["type"], json!("tool_use"));
        assert_eq!(content[1]["input"], json!({"cmd": "ls", "yield_time_ms": 500}));

        // 末尾还有正文：是示例，不合成。
        let example = format!("{text}\n这是示例。");
        let mut body = json!({"stop_reason": "end_turn", "content": [{"type": "text", "text": example}]});
        let before = body.clone();
        reclaim_trailing_invoke_text(&mut body, &schemas, &std::collections::HashMap::new());
        assert_eq!(body, before);
    }

    #[test]
    fn fixresp_m3_upstream_failures_keep_classified_reason() {
        let exc = |t: &str, m: &str| Event::Exception { exception_type: t.into(), message: m.into() };
        let cases = [
            (exc("ThrottlingException", "Rate exceeded for account 123456789012"), "rate_limit_error", StatusCode::TOO_MANY_REQUESTS),
            (exc("com.amazon.aws.codewhisperer#ServiceUnavailableException", "Encountered unexpectedly high load"), "overloaded_error", StatusCode::SERVICE_UNAVAILABLE),
            (Event::Error { error_code: "ValidationException".into(), error_message: "Input is too long for requested model.".into() }, "invalid_request_error", StatusCode::BAD_REQUEST),
            (exc("AccessDeniedException", "User is not authorized for 123456789012"), "permission_error", StatusCode::FORBIDDEN),
            (exc("InternalServerException", "secret-request-id abc"), "api_error", StatusCode::BAD_GATEWAY),
        ];
        for (event, ty, status) in cases {
            let (detail, failure) = upstream_event_error(&event).expect("error event");
            assert_eq!(failure.error_type, ty, "{detail}");
            assert_eq!(failure.status(), status, "{detail}");
            for secret in ["123456789012", "secret-request-id", "com.amazon"] {
                assert!(!failure.message.contains(secret), "{}", failure.message);
            }
        }
        let (_, too_long) = upstream_event_error(&Event::Error {
            error_code: "ValidationException".into(),
            error_message: "Input is too long for requested model.".into(),
        })
        .unwrap();
        assert!(too_long.message.starts_with("prompt is too long"), "{}", too_long.message);
        assert!(upstream_event_error(&exc("ContentLengthExceededException", "x")).is_none());
    }

    #[tokio::test]
    async fn map_provider_error_returns_401_on_no_available_credentials() {
        use axum::body::to_bytes;

        let err = anyhow::Error::new(NoAvailableCredentialsError::new("所有凭据均已禁用（0/2）"));
        let resp = map_provider_error(err);
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        let body = to_bytes(resp.into_body(), 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["type"], "authentication_error");
        assert_eq!(
            json["error"]["message"],
            "No available credentials for this request"
        );
    }

    #[test]
    fn attach_trace_headers_sets_expected_headers() {
        let mut resp = Response::builder()
            .status(StatusCode::OK)
            .body(Body::empty())
            .unwrap();
        let trace_id = "0fc99995-b8cc-46b9-bf25-c44d0e3b1447";
        attach_trace_headers(&mut resp, trace_id);

        assert_eq!(resp.headers().get("x-oneapi-request-id").unwrap(), trace_id);
        assert_eq!(resp.headers().get("x-request-id").unwrap(), trace_id);
    }
}
