//! OpenAI → Anthropic 单向转换测试

use aidapter::openai::types as o;
use aidapter::anthropic::types as a;

// =============================================================================
// 基础消息转换
// =============================================================================

#[test]
fn test_openai_to_anthropic_text_messages() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(),
        messages: vec![
            o::Message::System { content: o::MessageContent::String("You are helpful.".into()), name: None },
            o::Message::User { content: o::MessageContent::String("Hello!".into()), name: None },
            o::Message::Assistant { content: Some(o::MessageContent::String("Hi!".into())), tool_calls: None, audio: None, function_call: None, name: None, refusal: None },
        ],
        tools: None, tool_choice: None, parallel_tool_calls: None,
        temperature: Some(0.7), top_p: None, max_completion_tokens: Some(200), max_tokens: None,
        n: None, modalities: None, audio: None, response_format: None, prediction: None, verbosity: None,
        stop: None, logprobs: None, top_logprobs: None, logit_bias: None,
        frequency_penalty: None, presence_penalty: None, reasoning_effort: None,
        stream: None, stream_options: None, service_tier: None,
        store: None, prompt_cache_key: None, prompt_cache_retention: None,
        metadata: None, safety_identifier: None, user: None, seed: None,
        function_call: None, functions: None, web_search_options: None,
    };
    let anthropic_req = a::ChatRequest::from(&openai_req);
    assert_eq!(anthropic_req.system.as_deref(), Some("You are helpful."));
    assert_eq!(anthropic_req.messages.len(), 2);
    assert_eq!(anthropic_req.max_tokens, 200);
}

#[test]
fn test_openai_to_anthropic_tools() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(),
        messages: vec![o::Message::User { content: o::MessageContent::String("Hi".into()), name: None }],
        tools: Some(vec![o::Tool {
            r#type: "function".into(),
            function: o::Function { name: "get_weather".into(), description: Some("Get weather".into()), parameters: serde_json::json!({"type":"object"}) },
        }]),
        tool_choice: Some(o::ToolChoice::Object { r#type: "function".into(), function: o::FunctionName::Named { name: "get_weather".into() } }),
        parallel_tool_calls: None, temperature: None, top_p: None, max_completion_tokens: None,
        max_tokens: None, n: None, modalities: None, audio: None, response_format: None,
        prediction: None, verbosity: None, stop: None, logprobs: None, top_logprobs: None,
        logit_bias: None, frequency_penalty: None, presence_penalty: None, reasoning_effort: None,
        stream: None, stream_options: None, service_tier: None, store: None,
        prompt_cache_key: None, prompt_cache_retention: None, metadata: None,
        safety_identifier: None, user: None, seed: None, function_call: None, functions: None, web_search_options: None,
    };
    let anthropic_req = a::ChatRequest::from(&openai_req);
    assert_eq!(anthropic_req.tools.as_ref().unwrap()[0].name, "get_weather");
    assert!(matches!(anthropic_req.tool_choice, Some(a::ToolChoice::Tool { .. })));
}

#[test]
fn test_openai_to_anthropic_tool_choice() {
    use aidapter::anthropic::prefix::AnthropicToolChoice;
    for (oc, expected) in vec![
        (o::ToolChoice::String("auto".into()), "Auto"),
        (o::ToolChoice::String("none".into()), "None"),
        (o::ToolChoice::String("required".into()), "Any"),
    ] {
        let ac: AnthropicToolChoice = AnthropicToolChoice::from(&oc);
        assert_eq!(format!("{:?}", ac), expected);
    }
}

#[test]
fn test_openai_to_anthropic_tool_call() {
    let msg = o::Message::Assistant {
        content: Some(o::MessageContent::String("Checking.".into())),
        tool_calls: Some(vec![o::ToolCall::Function {
            id: "call_123".into(), function: o::FunctionCall { name: "get_weather".into(), arguments: r#"{"location":"Beijing"}"#.into() },
        }]),
        audio: None, function_call: None, name: None, refusal: None,
    };
    let a_msg = a::Message::from(&msg);
    assert_eq!(a_msg.role, a::Role::Assistant);
    match &a_msg.content {
        a::Content::Parts(parts) => assert!(matches!(&parts[1], a::ContentPart::ToolUse { name, .. } if name == "get_weather")),
        _ => panic!("Expected Parts"),
    }
}

#[test]
fn test_openai_to_anthropic_tool_response() {
    let msg = o::Message::Tool { content: o::MessageContent::String("25°C".into()), tool_call_id: "call_123".into() };
    let a_msg = a::Message::from(&msg);
    assert_eq!(a_msg.role, a::Role::Tool);
    match &a_msg.content {
        a::Content::Parts(parts) => assert!(parts.iter().any(|p| matches!(p, a::ContentPart::ToolResult { tool_use_id, content, .. } if tool_use_id == "call_123" && content == "25°C"))),
        _ => panic!("Expected Parts"),
    }
}

#[test]
fn test_openai_to_anthropic_image() {
    let msg = o::Message::User {
        content: o::MessageContent::Array(vec![
            o::ContentPart::Text { text: "What's this?".into() },
            o::ContentPart::ImageUrl { image_url: o::PartImageUrl { url: "https://example.com/photo.jpg".into(), detail: Some(o::PartImageDetail::High) } },
        ]),
        name: None,
    };
    let a_msg = a::Message::from(&msg);
    match &a_msg.content { a::Content::Parts(parts) => assert!(matches!(&parts[1], a::ContentPart::Image { .. })), _ => panic!("Expected Parts") }
}

#[test]
fn test_openai_to_anthropic_response() {
    let resp = o::ChatResponse {
        id: "chatcmpl-456".into(), model: "gpt-4o".into(),
        choices: vec![o::Choice {
            index: 0,
            message: o::Message::Assistant { content: Some(o::MessageContent::String("Nice.".into())), tool_calls: None, audio: None, function_call: None, name: None, refusal: None },
            finish_reason: Some("stop".into()),
        }],
        usage: o::Usage { prompt_tokens: 10, completion_tokens: 15, total_tokens: 25 },
        created: 1700000000, system_fingerprint: None,
    };
    let a_resp = a::ChatResponse::from(&resp);
    assert_eq!(a_resp.role, a::Role::Assistant);
    assert_eq!(a_resp.usage.input_tokens, 10);
    assert_eq!(a_resp.usage.output_tokens, 15);
}

// =============================================================================
// 流式转换
// =============================================================================

#[test]
fn test_openai_to_anthropic_stream_text_delta() {
    let chunk = o::StreamChunk {
        id: "chatcmpl-123".into(), object: "chat.completion.chunk".into(), created: 1700000000, model: "gpt-4o".into(),
        choices: vec![o::StreamChoice {
            index: 0, delta: o::StreamDelta { role: Some(o::Role::Assistant), content: Some("Hello".into()), tool_calls: None }, finish_reason: None,
        }],
    };
    let a_chunks: Vec<a::StreamChunk> = Vec::from(&chunk);
    assert!(a_chunks.iter().any(|c| matches!(&c.event, a::StreamEvent::MessageStart { .. })), "Role delta should produce MessageStart");
}

// =============================================================================
// Developer 消息与废弃字段
// =============================================================================

#[test]
fn test_openai_to_anthropic_developer() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(),
        messages: vec![
            o::Message::Developer { content: o::MessageContent::String("You are an expert.".into()), name: None },
            o::Message::User { content: o::MessageContent::String("Hi".into()), name: None },
        ],
        tools: None, tool_choice: None, parallel_tool_calls: None, temperature: None, top_p: None,
        max_completion_tokens: None, max_tokens: None, n: None, modalities: None, audio: None,
        response_format: None, prediction: None, verbosity: None, stop: None, logprobs: None,
        top_logprobs: None, logit_bias: None, frequency_penalty: None, presence_penalty: None,
        reasoning_effort: None, stream: None, stream_options: None, service_tier: None, store: None,
        prompt_cache_key: None, prompt_cache_retention: None, metadata: None, safety_identifier: None,
        user: None, seed: None, function_call: None, functions: None, web_search_options: None,
    };
    assert_eq!(a::ChatRequest::from(&openai_req).system.as_deref(), Some("You are an expert."));
}

#[test]
fn test_openai_to_anthropic_max_tokens_fallback() {
    // deprecated
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(),
        messages: vec![o::Message::User { content: o::MessageContent::String("Hi".into()), name: None }],
        max_tokens: Some(512), max_completion_tokens: None,
        tools: None, tool_choice: None, parallel_tool_calls: None, temperature: None, top_p: None,
        n: None, modalities: None, audio: None, response_format: None, prediction: None, verbosity: None,
        stop: None, logprobs: None, top_logprobs: None, logit_bias: None, frequency_penalty: None,
        presence_penalty: None, reasoning_effort: None, stream: None, stream_options: None,
        service_tier: None, store: None, prompt_cache_key: None, prompt_cache_retention: None,
        metadata: None, safety_identifier: None, user: None, seed: None, function_call: None,
        functions: None, web_search_options: None,
    };
    assert_eq!(a::ChatRequest::from(&openai_req).max_tokens, 512);
}

#[test]
fn test_openai_to_anthropic_function() {
    // deprecated
    let msg = o::Message::Function { content: Some("result".into()), name: "my_func".into() };
    assert_eq!(a::Message::from(&msg).role, a::Role::Assistant);
}

// =============================================================================
// 特殊字段
// =============================================================================

#[test]
fn test_openai_to_anthropic_assistant_refusal() {
    let msg = o::Message::Assistant {
        content: None, tool_calls: None, audio: None, function_call: None, name: None,
        refusal: Some("I cannot answer that.".into()),
    };
    assert_eq!(a::Message::from(&msg).role, a::Role::Assistant);
}

#[test]
fn test_openai_to_anthropic_response_format() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(),
        messages: vec![o::Message::User { content: o::MessageContent::String("Hi".into()), name: None }],
        response_format: Some(o::ResponseFormat::JsonObject),
        tools: None, tool_choice: None, parallel_tool_calls: None, temperature: None, top_p: None,
        max_completion_tokens: None, max_tokens: None, n: None, modalities: None, audio: None,
        prediction: None, verbosity: None, stop: None, logprobs: None, top_logprobs: None,
        logit_bias: None, frequency_penalty: None, presence_penalty: None, reasoning_effort: None,
        stream: None, stream_options: None, service_tier: None, store: None,
        prompt_cache_key: None, prompt_cache_retention: None, metadata: None, safety_identifier: None,
        user: None, seed: None, function_call: None, functions: None, web_search_options: None,
    };
    let _ = a::ChatRequest::from(&openai_req); // 不应 panic
}

#[test]
fn test_openai_to_anthropic_stream_with_tool_calls() {
    let chunk = o::StreamChunk {
        id: "chatcmpl-123".into(), object: "chat.completion.chunk".into(), created: 1700000000, model: "gpt-4o".into(),
        choices: vec![o::StreamChoice {
            index: 0,
            delta: o::StreamDelta {
                role: Some(o::Role::Assistant), content: None,
                tool_calls: Some(vec![o::ToolCall::Function {
                    id: "call_123".into(), function: o::FunctionCall { name: "get_weather".into(), arguments: r#"{"location":"Beijing"}"#.into() },
                }]),
            },
            finish_reason: None,
        }],
    };
    let a_chunks: Vec<a::StreamChunk> = Vec::from(&chunk);
    assert!(a_chunks.iter().any(|c| matches!(&c.event, a::StreamEvent::ContentBlockStart { content_block, .. }
        if matches!(content_block, a::ContentPart::ToolUse { name, .. } if name == "get_weather"))), "Should produce ContentBlockStart for tool");
}

#[test]
fn test_openai_to_anthropic_response_with_tool_calls() {
    let resp = o::ChatResponse {
        id: "chatcmpl-789".into(), model: "gpt-4o".into(),
        choices: vec![o::Choice {
            index: 0,
            message: o::Message::Assistant {
                content: Some(o::MessageContent::String("Result:".into())),
                tool_calls: Some(vec![o::ToolCall::Function {
                    id: "call_1".into(), function: o::FunctionCall { name: "get_weather".into(), arguments: r#"{"done":true}"#.into() },
                }]),
                audio: None, function_call: None, name: None, refusal: None,
            },
            finish_reason: Some("tool_calls".into()),
        }],
        usage: o::Usage { prompt_tokens: 10, completion_tokens: 20, total_tokens: 30 },
        created: 1700000000, system_fingerprint: None,
    };
    let a_resp = a::ChatResponse::from(&resp);
    assert!(a_resp.content.iter().any(|p| matches!(p, a::ContentPart::ToolUse { .. })));
    assert!(a_resp.stop_reason.is_some());
}

// =============================================================================
// 参数空值传播
// =============================================================================

#[test]
fn test_openai_to_anthropic_parameter_null_propagation() {
    let o_req = o::ChatRequest {
        model: "gpt-4o".into(),
        messages: vec![o::Message::User { content: o::MessageContent::String("Hi".into()), name: None }],
        tools: None, tool_choice: None, parallel_tool_calls: None, temperature: None, top_p: None,
        max_completion_tokens: None, max_tokens: None, n: None, modalities: None, audio: None,
        response_format: None, prediction: None, verbosity: None, stop: None, logprobs: None,
        top_logprobs: None, logit_bias: None, frequency_penalty: None, presence_penalty: None,
        reasoning_effort: None, stream: None, stream_options: None, service_tier: None, store: None,
        prompt_cache_key: None, prompt_cache_retention: None, metadata: None, safety_identifier: None,
        user: None, seed: None, function_call: None, functions: None, web_search_options: None,
    };
    let a_req = a::ChatRequest::from(&o_req);
    assert_eq!(a_req.temperature, None);
    assert_eq!(a_req.top_p, None);
}

// =============================================================================
// 角色映射
// =============================================================================

#[test]
fn test_openai_to_anthropic_role_conversion() {
    use aidapter::anthropic::prefix::AnthropicRole;
    assert_eq!(serde_json::to_string(&AnthropicRole::from(o::Role::System)).unwrap(), "\"system\"");
    assert_eq!(serde_json::to_string(&AnthropicRole::from(o::Role::User)).unwrap(), "\"user\"");
    assert_eq!(serde_json::to_string(&AnthropicRole::from(o::Role::Assistant)).unwrap(), "\"assistant\"");
    assert_eq!(serde_json::to_string(&AnthropicRole::from(o::Role::Tool)).unwrap(), "\"user\"");
    assert_eq!(serde_json::to_string(&AnthropicRole::from(o::Role::Function)).unwrap(), "\"user\"");
}

#[test]
fn test_openai_to_anthropic_model_info() {
    let o_m = o::ModelInfo { id: "gpt-4o".into(), created: 1700000000, object: "model".into(), owned_by: "openai".into() };
    let a_m = a::ModelInfo::from(&o_m);
    assert_eq!(a_m.id, "gpt-4o");
    assert_eq!(a_m.model_type, "model");
    assert!(!a_m.created_at.is_empty());
}

#[test]
fn test_openai_to_anthropic_model_list() {
    let o_resp = o::ModelList { object: "list".into(), data: vec![o::ModelInfo { id: "g1".into(), created: 1, object: "model".into(), owned_by: "o".into() }]};
    let a_resp = a::ModelList::from(&o_resp);
    assert_eq!(a_resp.data.len(), 1);
    assert!(!a_resp.has_more);
}
