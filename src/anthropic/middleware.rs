//! Anthropic API 中间件

use std::sync::Arc;

use axum::{
    body::Body,
    extract::State,
    http::{Request, StatusCode},
    middleware::Next,
    response::Response,
};

use crate::admin::client_keys::{KeyAuth, SharedClientKeyManager};
use crate::admin::trace_db::{SharedTraceStore, TraceKeySource};
use crate::admin::usage_stats::{SharedAggregator, SharedRecorder};
use crate::common::auth;
use crate::kiro::provider::KiroProvider;

use super::cache_metering::SharedCacheMeter;
use super::protocol::{
    AnthropicRateLimiter, MessageBatchStore, RateLimitHeaderProfile, SharedAnthropicRateLimiter,
    SharedMessageBatchStore, SharedThinkingSignatureAuthority, SharedToolIdMapper,
    ThinkingSignatureAuthority, ToolIdMapper, anthropic_error_response, generate_request_id,
};

/// 命中的鉴权上下文（注入到请求扩展，供 handler 记录用量）
#[derive(Clone, Debug)]
pub struct KeyContext {
    /// 命中的客户端 Key id
    pub key_id: u64,
    /// 该 Key 绑定的账号分组；None 表示未绑定，可使用全部账号
    pub group: Option<String>,
    /// 命中的入口 Key 类型。
    pub key_source: TraceKeySource,
    /// 客户端 IP（转发头优先，回落到 TCP 对端），仅用于请求日志
    pub client_ip: Option<String>,
}

/// 应用共享状态
/// 可选的外部 Anthropic 服务端工具透传配置（仅用于 `web_fetch*` 混合分流）
#[derive(Clone, Debug)]
pub struct WebFetchUpstreamConfig {
    pub base_url: String,
    pub api_key: String,
    pub proxy: Option<crate::http_client::ProxyConfig>,
    pub tls_backend: crate::model::config::TlsBackend,
}

#[derive(Clone)]
pub struct AppState {
    /// Kiro Provider（可选，用于实际 API 调用）
    /// 内部使用 MultiTokenManager，已支持线程安全的多凭据管理
    pub kiro_provider: Option<Arc<KiroProvider>>,
    /// 是否开启非流式响应的 thinking 块提取
    pub extract_thinking: bool,
    /// 工具兼容模式（ClaudeCode 内置工具名/入参双向适配 / Raw 透传）
    pub tool_compatibility_mode: crate::model::config::ToolCompatibilityMode,
    /// 客户端 Key 管理器（可选，未启用 Admin 时为 None）
    pub client_keys: Option<SharedClientKeyManager>,
    /// 用量日志记录器
    pub usage_recorder: Option<SharedRecorder>,
    /// 用量聚合器
    pub usage_aggregator: Option<SharedAggregator>,
    /// 中转层缓存计量（基于 cache_control 断点的内存缓存）
    pub cache_meter: Option<SharedCacheMeter>,
    /// 请求链路追踪存储（SQLite，可选）
    pub trace_store: Option<SharedTraceStore>,
    /// 自定义响应头管理器（热重载）
    pub custom_headers: Option<crate::model::custom_headers::CustomHeadersManager>,
    /// 上游内容过滤拒答自动回退管理器（热重载）
    pub refusal_fallback: Option<crate::model::refusal_fallback::RefusalFallbackManager>,
    /// 双向 Kiro <-> Anthropic `toolu_01...` ID 映射器
    pub tool_id_mapper: SharedToolIdMapper,
    /// thinking 签名签发与篡改验证权威
    pub thinking_sig_authority: SharedThinkingSignatureAuthority,
    /// Anthropic 响应限流头状态追踪器
    pub rate_limiter: SharedAnthropicRateLimiter,
    /// Message Batches 内存状态存储
    pub message_batches: SharedMessageBatchStore,
    /// 是否启用严格 Anthropic 协议兼容模式（默认 true）
    pub anthropic_strict_compat: bool,
    /// 是否启用下游中转与旧版客户端入参无损兼容模式（嵌入式/单测默认 false；主程序按配置默认 true）
    pub anthropic_relay_compat: bool,
    /// Anthropic 限流响应头风格（auto / standard / oauth）
    pub rate_limit_header_profile: RateLimitHeaderProfile,
    /// 可选 `web_fetch*` 服务端工具透传上游（默认 None）
    pub web_fetch_upstream: Option<Arc<WebFetchUpstreamConfig>>,
}

impl AppState {
    pub fn snapshot_tool_compatibility_mode(mut self) -> Self {
        if let Some(provider) = &self.kiro_provider {
            self.tool_compatibility_mode = provider.token_manager().tool_compatibility_mode();
        }
        self
    }

    /// 创建新的应用状态（不含 client_keys 的基础构造，供嵌入 / 测试使用）
    #[allow(dead_code)]
    pub fn new(
        extract_thinking: bool,
        tool_compatibility_mode: crate::model::config::ToolCompatibilityMode,
    ) -> Self {
        let thinking_sig_authority = Arc::new(ThinkingSignatureAuthority::new_ephemeral());
        super::protocol::register_global_thinking_sig_authority(&thinking_sig_authority);
        Self {
            kiro_provider: None,
            extract_thinking,
            tool_compatibility_mode,
            client_keys: None,
            usage_recorder: None,
            usage_aggregator: None,
            cache_meter: None,
            trace_store: None,
            custom_headers: None,
            refusal_fallback: None,
            tool_id_mapper: Arc::new(ToolIdMapper::new()),
            thinking_sig_authority,
            rate_limiter: Arc::new(AnthropicRateLimiter::new()),
            message_batches: Arc::new(MessageBatchStore::new()),
            anthropic_strict_compat: true,
            anthropic_relay_compat: false,
            rate_limit_header_profile: RateLimitHeaderProfile::Auto,
            web_fetch_upstream: None,
        }
    }

    /// 注入可与 Admin 控制面共享的 KiroProvider。
    pub fn with_shared_kiro_provider(mut self, provider: Arc<KiroProvider>) -> Self {
        self.kiro_provider = Some(provider);
        self
    }

    /// 注入用量记录组件
    pub fn with_usage(
        mut self,
        client_keys: Option<SharedClientKeyManager>,
        recorder: Option<SharedRecorder>,
        aggregator: Option<SharedAggregator>,
    ) -> Self {
        self.client_keys = client_keys;
        self.usage_recorder = recorder;
        self.usage_aggregator = aggregator;
        self
    }

    /// 注入缓存计量器
    pub fn with_cache_meter(mut self, cache: Option<SharedCacheMeter>) -> Self {
        self.cache_meter = cache;
        self
    }

    /// 注入链路追踪存储
    pub fn with_trace_store(mut self, store: Option<SharedTraceStore>) -> Self {
        self.trace_store = store;
        self
    }

    /// 注入自定义响应头管理器
    pub fn with_custom_headers(
        mut self,
        custom_headers: Option<crate::model::custom_headers::CustomHeadersManager>,
    ) -> Self {
        self.custom_headers = custom_headers;
        self
    }

    /// 注入上游内容过滤拒答自动回退管理器
    pub fn with_refusal_fallback(
        mut self,
        refusal_fallback: Option<crate::model::refusal_fallback::RefusalFallbackManager>,
    ) -> Self {
        self.refusal_fallback = refusal_fallback;
        self
    }

    /// 注入持久化 thinking 签名权威
    pub fn with_thinking_sig_authority(
        mut self,
        authority: SharedThinkingSignatureAuthority,
    ) -> Self {
        super::protocol::register_global_thinking_sig_authority(&authority);
        self.thinking_sig_authority = authority;
        self
    }

    /// 配置严格 Anthropic 协议兼容模式开关
    pub fn with_anthropic_strict_compat(mut self, enabled: bool) -> Self {
        self.anthropic_strict_compat = enabled;
        self
    }

    /// 配置下游中转与旧版客户端入参无损兼容模式开关
    pub fn with_anthropic_relay_compat(mut self, enabled: bool) -> Self {
        self.anthropic_relay_compat = enabled;
        self
    }

    /// 配置限流响应头风格
    pub fn with_rate_limit_header_profile(mut self, profile: RateLimitHeaderProfile) -> Self {
        self.rate_limit_header_profile = profile;
        self
    }

    /// 配置可选 `web_fetch*` 服务端工具混合分流上游
    pub fn with_web_fetch_upstream(
        mut self,
        upstream: Option<WebFetchUpstreamConfig>,
    ) -> Self {
        self.web_fetch_upstream = upstream.map(Arc::new);
        self
    }
}

/// API Key 认证中间件
///
/// 所有入口 Key 统一按已存储的完整值精确匹配，不限制前缀。命中后向请求扩展注入
/// [`KeyContext`]，供 handler 记录用量时使用。
pub async fn auth_middleware(
    State(state): State<AppState>,
    mut request: Request<Body>,
    next: Next,
) -> Response {
    let presented = match auth::extract_api_key(&request) {
        Some(k) => k,
        None => {
            let request_id = generate_request_id();
            return anthropic_error_response(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "x-api-key header is required",
                &request_id,
            );
        }
    };

    if let Some(mgr) = &state.client_keys {
        match mgr.verify_and_touch_ex(&presented) {
            KeyAuth::Ok(id) => {
                let group = mgr.group_of(id);
                let client_ip = auth::extract_client_ip(&request);
                request.extensions_mut().insert(KeyContext {
                    key_id: id,
                    group,
                    key_source: TraceKeySource::ClientKey,
                    client_ip,
                });
                return next.run(request).await;
            }
            KeyAuth::OverLimit { .. } | KeyAuth::CallsOverLimit { .. } => {
                let request_id = generate_request_id();
                let mut resp = anthropic_error_response(
                    StatusCode::TOO_MANY_REQUESTS,
                    "rate_limit_error",
                    "Number of requests or usage has exceeded your organization's rate limit. Please try again later.",
                    &request_id,
                );
                resp.headers_mut().insert(
                    axum::http::header::RETRY_AFTER,
                    axum::http::HeaderValue::from_static("60"),
                );
                return resp;
            }
            KeyAuth::NotFound => {}
        }
    }

    let request_id = generate_request_id();
    let has_x_api_key = request.headers().contains_key("x-api-key");
    let has_bearer = request
        .headers()
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|s| s.trim_start().len() >= 7 && s.trim_start()[..7].eq_ignore_ascii_case("bearer "));
    let message = if !has_x_api_key && has_bearer {
        "Invalid bearer token"
    } else {
        "invalid x-api-key"
    };
    anthropic_error_response(
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        message,
        &request_id,
    )
}

/// CORS 中间件层
///
/// 使用 `mirror_request()`：仅在浏览器显式携带 `Origin` 请求头时回显对应来源，
/// 对无 `Origin` 的服务端/SDK 请求不注入 `access-control-allow-origin: *` 或静态
/// `access-control-expose-headers` 代理指纹；实际暴露的响应头由 `protocol.rs` 按
/// 本次响应是否携带标准/OAuth 限流头在存在 `Origin` 时动态设置。
pub fn cors_layer() -> tower_http::cors::CorsLayer {
    use tower_http::cors::{AllowOrigin, Any, CorsLayer};

    CorsLayer::new()
        .allow_origin(AllowOrigin::mirror_request())
        .allow_methods(Any)
        .allow_headers(Any)
}
