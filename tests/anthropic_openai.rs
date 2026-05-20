//! Anthropic → OpenAI 单向转换测试

use aidapter::openai::types as o;
use aidapter::anthropic::types as a;

// =============================================================================
// 基础消息转换
// =============================================================================

#[test]
fn test_anthropic_to_openai_text_messages() {
    let anthropic_req = a::ChatRequest {
        model: "claude-sonnet-4-20250514".into(),
        messages: vec![
            a::Message { role: a::Role::User, content: a::Content::Text("Hello!".into()) },
            a::Message { role: a::Role::Assistant, content: a::Content::Text("Hi there!".into()) },
        ],
        max_tokens: 1024,
        system: Some("You are a helpful assistant.".into()),
        temperature: Some(0.5),
        top_p: None, top_k: None, stop_sequences: None, stream: None, tools: None, tool_choice: None,
    };
    let openai_req = o::ChatRequest::from(&anthropic_req);
    assert_eq!(openai_req.model, "claude-sonnet-4-20250514");
    assert_eq!(openai_req.messages.len(), 3);
    assert!(matches!(&openai_req.messages[0], o::Message::System { .. }));
    assert!(matches!(&openai_req.messages[1], o::Message::User { .. }));
    assert!(matches!(&openai_req.messages[2], o::Message::Assistant { .. }));
    assert_eq!(openai_req.temperature, Some(0.5));
    assert_eq!(openai_req.max_tokens, Some(1024));
}

#[test]
fn test_anthropic_to_openai_tools() {
    let anthropic_req = a::ChatRequest {
        model: "claude-sonnet-4".into(),
        messages: vec![a::Message { role: a::Role::User, content: a::Content::Text("Hi".into()) }],
        max_tokens: 1024, system: None,
        temperature: None, top_p: None, top_k: None, stop_sequences: None, stream: None,
        tools: Some(vec![a::Tool {
            name: "get_weather".into(), description: Some("Get weather".into()),
            input_schema: serde_json::json!({"type":"object"}),
        }]),
        tool_choice: Some(a::ToolChoice::Auto),
    };
    let openai_req = o::ChatRequest::from(&anthropic_req);
    assert!(openai_req.tools.is_some());
    assert_eq!(openai_req.tools.as_ref().unwrap()[0].function.name, "get_weather");
    assert!(matches!(openai_req.tool_choice, Some(o::ToolChoice::String(ref s)) if s == "auto"));
}

#[test]
fn test_anthropic_to_openai_tool_choice() {
    use aidapter::openai::prefix::OpenAIToolChoice;
    use aidapter::anthropic::prefix::AnthropicToolChoice;
    for (ac, expected) in vec![
        (AnthropicToolChoice::Auto, "auto"),
        (AnthropicToolChoice::Any, "required"),
        (AnthropicToolChoice::None, "none"),
    ] {
        let oc: OpenAIToolChoice = OpenAIToolChoice::from(&ac);
        match oc { o::ToolChoice::String(s) => assert_eq!(s, expected), _ => panic!("Expected String") }
    }
}

#[test]
fn test_anthropic_to_openai_tool_use() {
    let msg = a::Message {
        role: a::Role::Assistant,
        content: a::Content::Parts(vec![
            a::ContentPart::Text { text: "Checking weather.".into() },
            a::ContentPart::ToolUse {
                id: "toolu_abc".into(), name: "get_weather".into(),
                input: serde_json::json!({"location": "Beijing"}),
            },
        ]),
    };
    let openai_msg = o::Message::from(&msg);
    match openai_msg {
        o::Message::Assistant { content, tool_calls, .. } => {
            assert!(content.is_some());
            let calls = tool_calls.unwrap();
            match &calls[0] {
                o::ToolCall::Function { id, function } => {
                    assert_eq!(id, "toolu_abc");
                    assert_eq!(function.name, "get_weather");
                }
                _ => panic!("Expected Function"),
            }
        }
        _ => panic!("Expected Assistant"),
    }
}

#[test]
fn test_anthropic_to_openai_image() {
    let msg = a::Message {
        role: a::Role::User,
        content: a::Content::Parts(vec![
            a::ContentPart::Text { text: "What's this?".into() },
            a::ContentPart::Image {
                source: a::Source {
                    data: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==".into(),
                    media_type: a::MediaType::PNG,
                    r#type: a::SourceType::BASE64,
                },
            },
        ]),
    };
    let openai_msg = o::Message::from(&msg);
    match openai_msg {
        o::Message::User { content, .. } => match content {
            o::MessageContent::Array(parts) => {
                match &parts[1] {
                    o::ContentPart::ImageUrl { image_url } => {
                        // BASE64 源的 URL 应包含 data:image/png;base64, 前缀
                        assert!(image_url.url.starts_with("data:image/png;base64,"),
                            "BASE64 image should have data URI prefix, got: {}", image_url.url);
                    }
                    _ => panic!("Expected ImageUrl"),
                }
            }
            _ => panic!("Expected Array"),
        },
        _ => panic!("Expected User"),
    }
}

#[test]
fn test_anthropic_to_openai_response() {
    let resp = a::ChatResponse {
        id: "msg_123".into(), r#type: "message".into(), role: a::Role::Assistant,
        content: vec![a::ContentPart::Text { text: "Sunny.".into() }],
        model: "claude-sonnet-4".into(),
        stop_reason: Some("end_turn".into()), stop_sequence: None,
        usage: a::Usage { input_tokens: 10, output_tokens: 20, cache_read_input_tokens: None, cache_creation_input_tokens: None },
    };
    let openai_resp = o::ChatResponse::from(&resp);
    assert_eq!(openai_resp.choices.len(), 1);
    assert_eq!(openai_resp.usage.prompt_tokens, 10);
    assert_eq!(openai_resp.usage.completion_tokens, 20);
}

// =============================================================================
// 流式转换
// =============================================================================

#[test]
fn test_anthropic_to_openai_stream_text_delta() {
    let chunk = a::StreamChunk {
        id: "msg_123".into(), model: "claude-sonnet-4".into(),
        event: a::StreamEvent::ContentBlockDelta {
            index: 0, delta: a::ContentDelta::TextDelta { text: "Hello".into() },
        },
    };
    let openai_chunks: Vec<o::StreamChunk> = Vec::from(&chunk);
    assert!(openai_chunks.iter().any(|c| {
        c.choices.iter().any(|ch| ch.delta.content.as_deref() == Some("Hello"))
    }), "Text delta should produce a chunk with 'Hello'");
}

#[test]
fn test_anthropic_to_openai_stream_message_stop() {
    let chunk = a::StreamChunk {
        id: "msg_123".into(), model: "claude-sonnet-4".into(),
        event: a::StreamEvent::MessageStop { stop_reason: Some("end_turn".into()) },
    };
    let openai_chunks: Vec<o::StreamChunk> = Vec::from(&chunk);
    assert!(openai_chunks.iter().any(|c| {
        c.choices.iter().any(|ch| ch.finish_reason.as_deref() == Some("end_turn"))
    }), "MessageStop should produce finish_reason");
}

#[test]
fn test_anthropic_to_openai_stream_with_partial_json() {
    let chunk = a::StreamChunk {
        id: "msg_123".into(), model: "claude-sonnet-4".into(),
        event: a::StreamEvent::ContentBlockDelta {
            index: 0, delta: a::ContentDelta::PartialJson { partial_json: r#"{"location":"Beijing"}"#.into() },
        },
    };
    let o_chunks: Vec<o::StreamChunk> = Vec::from(&chunk);
    assert!(o_chunks.iter().any(|c| {
        c.choices.iter().any(|ch| {
            ch.delta.tool_calls.as_ref().is_some_and(|calls| {
                calls.iter().any(|call| matches!(call, o::ToolCall::Function { function, .. } if function.arguments.contains("Beijing")))
            })
        })
    }), "PartialJson should produce OpenAI tool_calls delta with arguments");
}

// =============================================================================
// 特殊内容降级
// =============================================================================

#[test]
fn test_anthropic_to_openai_thinking() {
    let msg = a::Message {
        role: a::Role::Assistant,
        content: a::Content::Parts(vec![
            a::ContentPart::Thinking { thinking: "Let me work through this step by step...".into(), signature: Some("sig_abc".into()) },
            a::ContentPart::Text { text: "The answer is 42.".into() },
        ]),
    };
    let o_msg = o::Message::from(&msg);
    match o_msg {
        o::Message::Assistant { content, .. } => {
            let text = match content.as_ref().unwrap() {
                o::MessageContent::String(s) => s.as_str(),
                _ => "",
            };
            assert!(text.contains("The answer is 42."), "Main content should be preserved");
        }
        _ => panic!("Expected Assistant"),
    }
}

#[test]
fn test_anthropic_to_openai_document() {
    let msg = a::Message {
        role: a::Role::User,
        content: a::Content::Parts(vec![
            a::ContentPart::Text { text: "Read this PDF".into() },
            a::ContentPart::Document {
                source: a::Source { data: "JVBERi0xLjcKC".into(), media_type: a::MediaType::PDF, r#type: a::SourceType::BASE64 },
            },
        ]),
    };
    let o_msg = o::Message::from(&msg);
    match o_msg {
        o::Message::User { content, .. } => match content {
            o::MessageContent::Array(parts) => {
                assert!(parts.iter().any(|p| matches!(p, o::ContentPart::Text { text } if text.contains("[Document:"))), "Document downgraded to text placeholder");
            }
            _ => {}
        },
        _ => panic!("Expected User"),
    }
}

// =============================================================================
// 角色映射
// =============================================================================

#[test]
fn test_anthropic_to_openai_role_conversion() {
    use aidapter::openai::prefix::OpenAIRole;
    assert_eq!(serde_json::to_string(&OpenAIRole::from(a::Role::System)).unwrap(), "\"system\"");
    assert_eq!(serde_json::to_string(&OpenAIRole::from(a::Role::User)).unwrap(), "\"user\"");
    assert_eq!(serde_json::to_string(&OpenAIRole::from(a::Role::Assistant)).unwrap(), "\"assistant\"");
    assert_eq!(serde_json::to_string(&OpenAIRole::from(a::Role::Tool)).unwrap(), "\"tool\"");
}

#[test]
fn test_anthropic_to_openai_model_info() {
    let a_m = a::ModelInfo { id: "c1".into(), model_type: "model".into(), display_name: "C1".into(), created_at: "2025-01-01T00:00:00Z".into(), capabilities: None };
    let o_m = o::ModelInfo::from(&a_m);
    assert_eq!(o_m.id, "c1");
    assert_eq!(o_m.object, "model");
    assert_eq!(o_m.owned_by, "anthropic");
}

#[test]
fn test_anthropic_to_openai_model_list() {
    let a_resp = a::ModelList { data: vec![a::ModelInfo { id: "c1".into(), model_type: "model".into(), display_name: "C1".into(), created_at: "2025".into(), capabilities: None }], has_more: true, first_id: None, last_id: None };
    let o_resp = o::ModelList::from(&a_resp);
    assert_eq!(o_resp.data.len(), 1);
}