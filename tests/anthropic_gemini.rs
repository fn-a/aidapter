//! Anthropic → Gemini 单向转换测试

use aidapter::anthropic::types as a;
use aidapter::gemini::types as g;

// =============================================================================
// 基础消息转换
// =============================================================================

#[test]
fn test_anthropic_to_gemini_text_messages() {
    let anthropic_req = a::ChatRequest {
        model: "claude-sonnet-4".into(),
        messages: vec![
            a::Message { role: a::Role::User, content: a::Content::Text("Hello!".into()) },
            a::Message { role: a::Role::Assistant, content: a::Content::Text("Hi!".into()) },
        ],
        max_tokens: 4096, system: Some("Be helpful.".into()),
        temperature: Some(0.7), top_p: None, top_k: Some(10),
        stop_sequences: None, stream: None, tools: None, tool_choice: None,
    };
    let gemini_req = g::ChatRequest::from(&anthropic_req);
    assert!(gemini_req.system_instruction.is_some());
    assert_eq!(gemini_req.contents.len(), 2);
    let config = gemini_req.generation_config.unwrap();
    assert_eq!(config.temperature, Some(0.7));
    assert_eq!(config.max_output_tokens, Some(4096));
    assert_eq!(config.top_k, Some(10));
}

#[test]
fn test_anthropic_to_gemini_tools() {
    let anthropic_req = a::ChatRequest {
        model: "claude-sonnet-4".into(),
        messages: vec![a::Message { role: a::Role::User, content: a::Content::Text("Hi".into()) }],
        max_tokens: 1024, system: None, temperature: None, top_p: None, top_k: None,
        stop_sequences: None, stream: None,
        tools: Some(vec![a::Tool {
            name: "get_weather".into(), description: Some("Get weather".into()),
            input_schema: serde_json::json!({"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}),
        }]),
        tool_choice: Some(a::ToolChoice::Auto),
    };
    let gemini_req = g::ChatRequest::from(&anthropic_req);
    assert_eq!(gemini_req.tools.as_ref().unwrap()[0].function_declarations.as_ref().unwrap()[0].name, "get_weather");
}

#[test]
fn test_anthropic_tool_use_to_gemini() {
    let msg = a::Message {
        role: a::Role::Assistant,
        content: a::Content::Parts(vec![
            a::ContentPart::Text { text: "Checking.".into() },
            a::ContentPart::ToolUse { id: "toolu_abc".into(), name: "get_weather".into(), input: serde_json::json!({"location": "Beijing"}) },
        ]),
    };
    let content = g::Content::from(&msg);
    assert!(content.parts.iter().any(|p| matches!(p, g::Part::FunctionCall(c) if c.name == "get_weather")));
}

#[test]
fn test_anthropic_tool_result_to_gemini() {
    let msg = a::Message {
        role: a::Role::User,
        content: a::Content::Parts(vec![a::ContentPart::ToolResult { tool_use_id: "toolu_abc".into(), content: "25°C".into(), is_error: Some(false) }]),
    };
    let content = g::Content::from(&msg);
    assert!(content.parts.iter().any(|p| matches!(p, g::Part::FunctionResponse(r) if r.name == "toolu_abc")));
}

#[test]
fn test_anthropic_image_to_gemini() {
    let msg = a::Message {
        role: a::Role::User,
        content: a::Content::Parts(vec![
            a::ContentPart::Text { text: "See this?".into() },
            a::ContentPart::Image { source: a::Source { data: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==".into(), media_type: a::MediaType::PNG, r#type: a::SourceType::BASE64 } },
        ]),
    };
    let content = g::Content::from(&msg);
    assert!(content.parts.iter().any(|p| matches!(p, g::Part::InlineData(d) if d.mime_type == "image/png")));
}

#[test]
fn test_anthropic_to_gemini_response() {
    let resp = a::ChatResponse {
        id: "msg_123".into(), r#type: "message".into(), role: a::Role::Assistant,
        content: vec![a::ContentPart::Text { text: "Nice.".into() }],
        model: "claude-sonnet-4".into(),
        stop_reason: Some("end_turn".into()), stop_sequence: None,
        usage: a::Usage { input_tokens: 10, output_tokens: 15, cache_read_input_tokens: None, cache_creation_input_tokens: None },
    };
    let gemini_resp = g::ChatResponse::from(&resp);
    assert_eq!(gemini_resp.candidates.len(), 1);
    assert_eq!(gemini_resp.usage_metadata.as_ref().unwrap().prompt_token_count, 10);
}

// =============================================================================
// 流式转换
// =============================================================================

#[test]
fn test_anthropic_to_gemini_stream_content_delta() {
    let chunk = a::StreamChunk {
        id: "msg_123".into(), model: "claude-sonnet-4".into(),
        event: a::StreamEvent::ContentBlockDelta { index: 0, delta: a::ContentDelta::TextDelta { text: "Hello".into() } },
    };
    let gemini_chunks: Vec<g::StreamChunk> = Vec::from(&chunk);
    assert!(gemini_chunks.iter().any(|c| c.candidates.iter().any(|can| can.content.parts.iter().any(|p| matches!(p, g::Part::Text(t) if t == "Hello")))));
}

#[test]
fn test_anthropic_to_gemini_stream_message_stop() {
    let chunk = a::StreamChunk {
        id: "msg_123".into(), model: "claude-sonnet-4".into(),
        event: a::StreamEvent::MessageStop { stop_reason: Some("end_turn".into()) },
    };
    let gemini_chunks: Vec<g::StreamChunk> = Vec::from(&chunk);
    assert!(gemini_chunks.iter().any(|c| c.candidates.iter().any(|can| can.finish_reason.is_some())));
}

#[test]
fn test_anthropic_stream_content_block_start_to_gemini() {
    let chunk = a::StreamChunk {
        id: "msg_123".into(), model: "claude-sonnet-4".into(),
        event: a::StreamEvent::ContentBlockStart { index: 0, content_block: a::ContentPart::Text { text: "Hello".into() } },
    };
    let gemini_chunks: Vec<g::StreamChunk> = Vec::from(&chunk);
    assert!(gemini_chunks.iter().any(|c| c.candidates.iter().any(|can| can.content.parts.iter().any(|p| matches!(p, g::Part::Text(t) if t == "Hello")))));
}

#[test]
fn test_anthropic_stream_partial_json_to_gemini() {
    let chunk = a::StreamChunk {
        id: "msg_123".into(), model: "claude-sonnet-4".into(),
        event: a::StreamEvent::ContentBlockDelta { index: 0, delta: a::ContentDelta::PartialJson { partial_json: r#"{"location":"Beijing"}"#.into() } },
    };
    let _ = Vec::<g::StreamChunk>::from(&chunk); // 不应 panic
}

#[test]
fn test_anthropic_stream_error_to_gemini() {
    let chunk = a::StreamChunk {
        id: "msg_123".into(), model: "claude-sonnet-4".into(),
        event: a::StreamEvent::Error { error_type: "overloaded_error".into(), error: a::StreamError { message: Some("Overloaded".into()), code: Some("overloaded".into()) } },
    };
    let _ = Vec::<g::StreamChunk>::from(&chunk); // 不应 panic
}

// =============================================================================
// 特殊内容
// =============================================================================

#[test]
fn test_anthropic_thinking_to_gemini() {
    let msg = a::Message {
        role: a::Role::Assistant,
        content: a::Content::Parts(vec![
            a::ContentPart::Thinking { thinking: "Reasoning step by step...".into(), signature: Some("sig_xyz".into()) },
            a::ContentPart::Text { text: "Final answer: 42".into() },
        ]),
    };
    let content = g::Content::from(&msg);
    assert!(content.parts.iter().any(|p| matches!(p, g::Part::Text(t) if t.contains("Final answer"))));
}

#[test]
fn test_anthropic_document_to_gemini() {
    let msg = a::Message {
        role: a::Role::User,
        content: a::Content::Parts(vec![
            a::ContentPart::Text { text: "Read this".into() },
            a::ContentPart::Document { source: a::Source { data: "JVBERi0xLjcKC".into(), media_type: a::MediaType::PDF, r#type: a::SourceType::BASE64 } },
        ]),
    };
    let content = g::Content::from(&msg);
    assert!(content.parts.iter().any(|p| matches!(p, g::Part::InlineData(d) if d.mime_type == "application/pdf")));
}

#[test]
fn test_multiple_tool_results_anthropic_to_gemini() {
    let msg = a::Message {
        role: a::Role::User,
        content: a::Content::Parts(vec![
            a::ContentPart::ToolResult { tool_use_id: "toolu_1".into(), content: "25°C".into(), is_error: Some(false) },
            a::ContentPart::ToolResult { tool_use_id: "toolu_2".into(), content: "UTC+8".into(), is_error: None },
        ]),
    };
    let content = g::Content::from(&msg);
    let results: Vec<_> = content.parts.iter().filter_map(|p| if let g::Part::FunctionResponse(r) = p { Some(r.name.as_str()) } else { None }).collect();
    assert_eq!(results.len(), 2);
}

#[test]
fn test_empty_messages_to_gemini() {
    let anthropic_req = a::ChatRequest {
        model: "claude-sonnet-4".into(), messages: vec![],
        max_tokens: 1024, system: None, temperature: None, top_p: None, top_k: None,
        stop_sequences: None, stream: None, tools: None, tool_choice: None,
    };
    assert!(g::ChatRequest::from(&anthropic_req).contents.is_empty());
}

// =============================================================================
// 参数映射
// =============================================================================

#[test]
fn test_request_params_consistency() {
    let anthropic_req = a::ChatRequest {
        model: "claude-sonnet-4".into(),
        messages: vec![
            a::Message { role: a::Role::User, content: a::Content::Text("Hello".into()) },
            a::Message { role: a::Role::Assistant, content: a::Content::Text("Hi".into()) },
        ],
        max_tokens: 2048, system: Some("You are helpful.".into()),
        temperature: Some(0.8), top_p: Some(0.9), top_k: Some(20),
        stop_sequences: Some(vec!["STOP".into()]), stream: None, tools: None, tool_choice: None,
    };
    let gemini_req = g::ChatRequest::from(&anthropic_req);
    assert!(gemini_req.system_instruction.is_some());
    assert_eq!(gemini_req.contents[0].role, Some(g::Role::User));
    assert_eq!(gemini_req.contents[1].role, Some(g::Role::Model));
    let config = gemini_req.generation_config.as_ref().unwrap();
    assert_eq!(config.temperature, Some(0.8));
    assert_eq!(config.top_p, Some(0.9));
    assert_eq!(config.top_k, Some(20));
    assert_eq!(config.max_output_tokens, Some(2048));
}

#[test]
fn test_anthropic_stop_sequences_to_gemini() {
    let anthropic_req = a::ChatRequest {
        model: "claude-sonnet-4".into(),
        messages: vec![a::Message { role: a::Role::User, content: a::Content::Text("Hi".into()) }],
        max_tokens: 1024, system: None, temperature: None, top_p: None, top_k: None,
        stop_sequences: Some(vec!["STOP".into(), "END".into()]),
        stream: None, tools: None, tool_choice: None,
    };
    let config = g::ChatRequest::from(&anthropic_req).generation_config.unwrap();
    assert_eq!(config.stop_sequences.as_ref().unwrap().len(), 2);
}

#[test]
fn test_parameter_null_propagation_anthropic_to_gemini() {
    let anthropic_req = a::ChatRequest {
        model: "claude-sonnet-4".into(),
        messages: vec![a::Message { role: a::Role::User, content: a::Content::Text("Hi".into()) }],
        max_tokens: 1024, system: None, temperature: None, top_p: None, top_k: None,
        stop_sequences: None, stream: None, tools: None, tool_choice: None,
    };
    let config = g::ChatRequest::from(&anthropic_req).generation_config.unwrap();
    assert_eq!(config.temperature, None);
    assert_eq!(config.top_p, None);
}

// =============================================================================
// 角色映射
// =============================================================================

#[test]
fn test_role_conversion_anthropic_to_gemini() {
    use aidapter::anthropic::types::Role as ARole;

    let content_system = g::Content::from(&a::Message { role: ARole::System, content: a::Content::Text("s".into()) });
    assert_eq!(content_system.role, Some(g::Role::User));

    let content_user = g::Content::from(&a::Message { role: ARole::User, content: a::Content::Text("u".into()) });
    assert_eq!(content_user.role, Some(g::Role::User));

    let content_asst = g::Content::from(&a::Message { role: ARole::Assistant, content: a::Content::Text("a".into()) });
    assert_eq!(content_asst.role, Some(g::Role::Model));

    let content_tool = g::Content::from(&a::Message { role: ARole::Tool, content: a::Content::Text("t".into()) });
    assert_eq!(content_tool.role, Some(g::Role::User));
}
