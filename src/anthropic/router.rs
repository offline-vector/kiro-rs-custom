//! Anthropic API 路由配置

use std::sync::Arc;

use axum::{
    Router,
    extract::DefaultBodyLimit,
    middleware,
    routing::{get, post},
};

use crate::admin::client_keys::SharedClientKeyManager;
use crate::admin::trace_db::SharedTraceStore;
use crate::admin::usage_stats::{SharedAggregator, SharedRecorder};
use crate::kiro::provider::KiroProvider;
use crate::model::config::ToolCompatibilityMode;

use super::{
    cache_metering::SharedCacheMeter,
    handlers::{
        cancel_message_batch, count_tokens_route, delete_message_batch, get_message_batch_by_id,
        get_message_batch_results, get_message_batches, get_model_by_id, get_models,
        post_message_batches, post_messages_cc_route, post_messages_route,
    },
    middleware::{AppState, auth_middleware, cors_layer},
    openai::post_chat_completions,
    protocol::{anthropic_error_response, generate_request_id},
    responses::post_responses,
};

/// 请求体最大大小限制 (50MB)
const MAX_BODY_SIZE: usize = 50 * 1024 * 1024;

async fn anthropic_not_found_handler() -> axum::response::Response {
    let request_id = generate_request_id();
    anthropic_error_response(
        axum::http::StatusCode::NOT_FOUND,
        "not_found_error",
        "Not found",
        &request_id,
    )
}

async fn anthropic_method_not_allowed_handler() -> axum::response::Response {
    let request_id = generate_request_id();
    anthropic_error_response(
        axum::http::StatusCode::METHOD_NOT_ALLOWED,
        "invalid_request_error",
        "Method not allowed",
        &request_id,
    )
}

/// 创建带有 KiroProvider 的 Anthropic API 路由
///
/// 给嵌入到其他 Rust 项目的下游使用者预留的扩展点。
#[allow(dead_code)]
pub fn create_router_with_provider(
    kiro_provider: Option<KiroProvider>,
    extract_thinking: bool,
    tool_compatibility_mode: ToolCompatibilityMode,
) -> Router {
    create_router(
        kiro_provider,
        extract_thinking,
        tool_compatibility_mode,
        None,
        None,
        None,
        None,
        None,
        None,
    )
}

/// 创建 Anthropic API 路由（供 main.rs 使用）
#[allow(clippy::too_many_arguments)]
pub fn create_router(
    kiro_provider: Option<KiroProvider>,
    extract_thinking: bool,
    tool_compatibility_mode: ToolCompatibilityMode,
    client_keys: Option<SharedClientKeyManager>,
    usage_recorder: Option<SharedRecorder>,
    usage_aggregator: Option<SharedAggregator>,
    cache_meter: Option<SharedCacheMeter>,
    trace_store: Option<SharedTraceStore>,
    custom_headers: Option<crate::model::custom_headers::CustomHeadersManager>,
) -> Router {
    create_router_with_shared_provider(
        kiro_provider.map(Arc::new),
        extract_thinking,
        tool_compatibility_mode,
        client_keys,
        usage_recorder,
        usage_aggregator,
        cache_meter,
        trace_store,
        custom_headers,
    )
}

/// 创建共享 KiroProvider 的路由，供主程序同时挂载 API 与 Admin 控制面。
#[allow(clippy::too_many_arguments)]
pub fn create_router_with_shared_provider(
    kiro_provider: Option<Arc<KiroProvider>>,
    extract_thinking: bool,
    tool_compatibility_mode: ToolCompatibilityMode,
    client_keys: Option<SharedClientKeyManager>,
    usage_recorder: Option<SharedRecorder>,
    usage_aggregator: Option<SharedAggregator>,
    cache_meter: Option<SharedCacheMeter>,
    trace_store: Option<SharedTraceStore>,
    custom_headers: Option<crate::model::custom_headers::CustomHeadersManager>,
) -> Router {
    let mut state = AppState::new(extract_thinking, tool_compatibility_mode);
    if let Some(provider) = kiro_provider {
        state = state.with_shared_kiro_provider(provider);
    }
    state = state.with_usage(client_keys, usage_recorder, usage_aggregator);
    state = state.with_cache_meter(cache_meter);
    state = state.with_trace_store(trace_store);
    state = state.with_custom_headers(custom_headers);
    create_router_with_state(state)
}

/// 基于已构造好的 [`AppState`] 创建 Anthropic API 路由（供需要注入可选热重载管理器的场景使用）。
pub fn create_router_with_state(state: AppState) -> Router {
    let cc_state = state.clone().with_anthropic_relay_compat(true);

    // 需要认证的 /v1 路由（默认纯官方 1P 严格模式，供官方协议直出渠道使用）
    let v1_routes = Router::new()
        .route("/models", get(get_models))
        .route("/models/{model_id}", get(get_model_by_id))
        .route("/messages", post(post_messages_route))
        .route("/messages/count_tokens", post(count_tokens_route))
        .route(
            "/messages/batches",
            get(get_message_batches).post(post_message_batches),
        )
        .route(
            "/messages/batches/{batch_id}",
            get(get_message_batch_by_id).delete(delete_message_batch),
        )
        .route(
            "/messages/batches/{batch_id}/results",
            get(get_message_batch_results),
        )
        .route(
            "/messages/batches/{batch_id}/cancel",
            post(cancel_message_batch),
        )
        .route("/chat/completions", post(post_chat_completions))
        .route("/responses", post(post_responses))
        .method_not_allowed_fallback(anthropic_method_not_allowed_handler)
        .fallback(anthropic_not_found_handler)
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ))
        .with_state(state);

    // 需要认证的 /cc/v1 路由（Claude Code 与 NewAPI 多级中转无损兼容端点）：
    // 共享同一凭据池与 1P 输出伪装，但强制开启 anthropic_relay_compat 兼容旧版入参及跨渠道历史签名
    let cc_v1_routes = Router::new()
        .route("/models", get(get_models))
        .route("/models/{model_id}", get(get_model_by_id))
        .route("/messages", post(post_messages_cc_route))
        .route("/messages/count_tokens", post(count_tokens_route))
        .route(
            "/messages/batches",
            get(get_message_batches).post(post_message_batches),
        )
        .route(
            "/messages/batches/{batch_id}",
            get(get_message_batch_by_id).delete(delete_message_batch),
        )
        .route(
            "/messages/batches/{batch_id}/results",
            get(get_message_batch_results),
        )
        .route(
            "/messages/batches/{batch_id}/cancel",
            post(cancel_message_batch),
        )
        .route("/chat/completions", post(post_chat_completions))
        .route("/responses", post(post_responses))
        .method_not_allowed_fallback(anthropic_method_not_allowed_handler)
        .fallback(anthropic_not_found_handler)
        .layer(middleware::from_fn_with_state(
            cc_state.clone(),
            auth_middleware,
        ))
        .with_state(cc_state);

    Router::new()
        .nest("/v1", v1_routes)
        .nest("/cc/v1", cc_v1_routes)
        .fallback(anthropic_not_found_handler)
        .method_not_allowed_fallback(anthropic_method_not_allowed_handler)
        .layer(cors_layer())
        .layer(DefaultBodyLimit::max(MAX_BODY_SIZE))
}
