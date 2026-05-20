use aidapter::anthropic::types::*;
use aidapter::anthropic::prefix::*;

// =============================================================================
// Anthropic ChatRequest 序列化
// =============================================================================

#[test]
fn test_chat_request_text_only() {
    let req = AnthropicChatRequest {
        model: "claude-sonnet-4-20250514".into(),
        messages: vec![
            Message {
                role: Role::User,
                content: Content::Text("Hello, Claude!".into()),
            },
        ],
        max_tokens: 1024,
        system: Some("You are helpful.".into()),
        temperature: Some(0.7),
        top_p: None,
        top_k: None,
        stop_sequences: None,
        stream: None,
        tools: None,
        tool_choice: None,
    };

    let json = serde_json::to_string_pretty(&req).expect("serialize ChatRequest");
    assert!(json.contains("claude-sonnet-4-20250514"));
    assert!(json.contains("Hello, Claude!"));
    assert!(json.contains("You are helpful."));
    assert!(json.contains("max_tokens"));
    assert!(json.contains("1024"));

    // 反序列化回来验证
    let _deser: AnthropicChatRequest = serde_json::from_str(&json).expect("deserialize ChatRequest");
}

#[test]
fn test_chat_request_with_tools() {
    let req = AnthropicChatRequest {
        model: "claude-sonnet-4-20250514".into(),
        messages: vec![
            Message {
                role: Role::User,
                content: Content::Text("What's the weather?".into()),
            },
        ],
        max_tokens: 1024,
        system: None,
        temperature: None,
        top_p: None,
        top_k: None,
        stop_sequences: None,
        stream: None,
        tools: Some(vec![
            Tool {
                name: "get_weather".into(),
                description: Some("Get current weather for a location".into()),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City name"
                        }
                    },
                    "required": ["location"]
                }),
            },
        ]),
        tool_choice: Some(ToolChoice::Tool { name: "get_weather".into() }),
    };

    let json = serde_json::to_string(&req).expect("serialize tool request");
    assert!(json.contains("get_weather"));
    assert!(json.contains("input_schema"));
    assert!(json.contains("tool_choice"));
    assert!(json.contains("\"type\":\"tool\""));

    let _deser: AnthropicChatRequest = serde_json::from_str(&json).expect("deserialize tool request");
}

#[test]
fn test_tool_choice_serialization() {
    let choices = vec![
        (ToolChoice::Auto, r#"{"type":"auto"}"#),
        (ToolChoice::Any, r#"{"type":"any"}"#),
        (ToolChoice::None, r#"{"type":"none"}"#),
        (ToolChoice::Tool { name: "get_weather".into() }, r#"{"type":"tool","name":"get_weather"}"#),
    ];

    for (choice, expected) in choices {
        let json = serde_json::to_string(&choice).expect("serialize ToolChoice");
        assert_eq!(json, expected, "ToolChoice serialization mismatch");
        let _back: ToolChoice = serde_json::from_str(&json).expect("deserialize ToolChoice");
    }
}

// =============================================================================
// Message 与 Content 序列化
// =============================================================================

#[test]
fn test_message_variants() {
    // 纯文本消息
    let msg = Message {
        role: Role::User,
        content: Content::Text("Hi".into()),
    };
    let json = serde_json::to_string(&msg).expect("serialize user text");
    assert!(json.contains("\"role\":\"user\""));
    let _back: Message = serde_json::from_str(&json).expect("deserialize user text");

    // 多部分消息（文本 + 图片）
    let msg = Message {
        role: Role::User,
        content: Content::Parts(vec![
            ContentPart::Text { text: "What's in this image?".into() },
            ContentPart::Image {
                source: Source {
                    data: "iVBORw0KGgo...".into(),
                    media_type: MediaType::PNG,
                    r#type: SourceType::BASE64,
                },
            },
        ]),
    };
    let json = serde_json::to_string(&msg).expect("serialize user with image");
    assert!(json.contains("image/png"));
    assert!(json.contains("base64"));
    let _back: Message = serde_json::from_str(&json).expect("deserialize user with image");
}

#[test]
fn test_content_part_variants() {
    let parts = vec![
        ContentPart::Text { text: "Hello".into() },
        ContentPart::Image {
            source: Source {
                data: "imgdata".into(),
                media_type: MediaType::JPEG,
                r#type: SourceType::BASE64,
            },
        },
        ContentPart::ToolUse {
            id: "toolu_123".into(),
            name: "get_weather".into(),
            input: serde_json::json!({"location": "Beijing"}),
        },
        ContentPart::ToolResult {
            tool_use_id: "toolu_123".into(),
            content: "25°C".into(),
            is_error: Some(false),
        },
    ];

    for part in &parts {
        let json = serde_json::to_string(part).expect("serialize ContentPart");
        let _back: ContentPart = serde_json::from_str(&json).expect("deserialize ContentPart");
    }
}

#[test]
fn test_content_part_thinking() {
    let part = ContentPart::Thinking {
        thinking: "Let me reason about this...".into(),
        signature: Some("sig_abc123".into()),
    };
    let json = serde_json::to_string(&part).expect("serialize Thinking");
    assert!(json.contains("thinking"));
    assert!(json.contains("Let me reason"));
    assert!(json.contains("signature"));
    let _back: ContentPart = serde_json::from_str(&json).expect("deserialize Thinking");

    // 验证序列化格式为 snake_case（Thinking 变体标签应为 "thinking"）
    assert!(json.contains("\"type\":\"thinking\""), "should use snake_case 'thinking' for Thinking variant");
}

// =============================================================================
// ChatResponse 序列化
// =============================================================================

#[test]
fn test_chat_response() {
    let resp = AnthropicChatResponse {
        id: "msg_123".into(),
        r#type: "message".into(),
        role: Role::Assistant,
        content: vec![
            ContentPart::Text { text: "The weather is nice.".into() },
        ],
        model: "claude-sonnet-4-20250514".into(),
        stop_reason: Some("end_turn".into()),
        stop_sequence: None,
        usage: Usage {
            input_tokens: 15,
            cache_read_input_tokens: Some(50),
            cache_creation_input_tokens: None,
            output_tokens: 25,
        },
    };

    let json = serde_json::to_string_pretty(&resp).expect("serialize ChatResponse");
    assert!(json.contains("msg_123"));
    assert!(json.contains("claude-sonnet-4-20250514"));
    assert!(json.contains("end_turn"));
    assert!(json.contains("cache_read_input_tokens"));

    let _deser: AnthropicChatResponse = serde_json::from_str(&json).expect("deserialize ChatResponse");
}

#[test]
fn test_usage_serialization() {
    let usage = Usage {
        input_tokens: 10,
        cache_read_input_tokens: None,
        cache_creation_input_tokens: None,
        output_tokens: 20,
    };
    let json = serde_json::to_string(&usage).expect("serialize Usage");
    // cache_read 和 cache_creation 为 None 时不应出现在 JSON 中
    assert!(!json.contains("cache_read"), "None fields should be skipped");
    assert!(json.contains("input_tokens"));
    assert!(json.contains("output_tokens"));
}

// =============================================================================
// Stream 类型序列化
// =============================================================================

#[test]
fn test_stream_event_serialization() {
    // MessageStart
    let event = StreamEvent::MessageStart {
        message: MessageStart {
            id: "msg_123".into(),
            role: Role::Assistant,
            content: None,
            model: "claude-sonnet-4-20250514".into(),
            stop_sequence: None,
            stop_reason: None,
            usage: None,
        },
    };
    let json = serde_json::to_string(&event).expect("serialize MessageStart");
    assert!(json.contains("message_start"));
    let _back: StreamEvent = serde_json::from_str(&json).expect("deserialize MessageStart");

    // ContentBlockDelta - TextDelta
    let event = StreamEvent::ContentBlockDelta {
        index: 0,
        delta: ContentDelta::TextDelta { text: "Hello".into() },
    };
    let json = serde_json::to_string(&event).expect("serialize TextDelta");
    assert!(json.contains("content_block_delta"));
    assert!(json.contains("text_delta"));
    assert!(json.contains("Hello"));
    let _back: StreamEvent = serde_json::from_str(&json).expect("deserialize TextDelta");

    // ContentBlockDelta - PartialJson
    let event = StreamEvent::ContentBlockDelta {
        index: 0,
        delta: ContentDelta::PartialJson { partial_json: r#"{"loc":"beijing"}"#.into() },
    };
    let json = serde_json::to_string(&event).expect("serialize PartialJson");
    assert!(json.contains("partial_json"));

    // Error
    let event = StreamEvent::Error {
        error_type: "overloaded_error".into(),
        error: StreamError {
            message: Some("Server overloaded".into()),
            code: Some("overloaded".into()),
        },
    };
    let json = serde_json::to_string(&event).expect("serialize Error");
    assert!(json.contains("overloaded_error"));
    assert!(json.contains("Server overloaded"));
}

#[test]
fn test_stream_chunk_binary_conversion() {
    let chunk = StreamChunk {
        id: "msg_123".into(),
        model: "claude-sonnet-4-20250514".into(),
        event: StreamEvent::ContentBlockDelta {
            index: 0,
            delta: ContentDelta::TextDelta { text: "Hello".into() },
        },
    };

    let bytes: Vec<u8> = Vec::from(&chunk);
    let text = String::from_utf8(bytes).expect("valid utf8");
    assert!(text.contains("event: content_block_delta"));
    assert!(text.starts_with("event:"));
    assert!(text.ends_with("\n\n"));
}

// =============================================================================
// MediaType Display
// =============================================================================

#[test]
fn test_media_type_display() {
    assert_eq!(MediaType::JPEG.to_string(), "image/jpeg");
    assert_eq!(MediaType::PNG.to_string(), "image/png");
    assert_eq!(MediaType::GIF.to_string(), "image/gif");
    assert_eq!(MediaType::WEBP.to_string(), "image/webp");
    assert_eq!(MediaType::PDF.to_string(), "application/pdf");
}

// =============================================================================
// ModelInfo/ModelList 类型序列化
// =============================================================================

#[test]
fn test_model_info_serialization() {
    let m = ModelInfo { id: "c1".into(), model_type: "model".into(), display_name: "C1".into(), created_at: "2025-01-01T00:00:00Z".into(), capabilities: None };
    let json = serde_json::to_string(&m).expect("serialize");
    assert!(json.contains("c1"));
    assert!(json.contains("\"type\":\"model\""));
    let _back: ModelInfo = serde_json::from_str(&json).expect("deserialize");
}

#[test]
fn test_model_list_serialization() {
    let resp = ModelList { data: vec![ModelInfo { id: "c1".into(), model_type: "model".into(), display_name: "C1".into(), created_at: "2025-01-01T00:00:00Z".into(), capabilities: None }], has_more: false, first_id: None, last_id: None };
    let json = serde_json::to_string(&resp).expect("serialize");
    assert!(json.contains("has_more"));
    let _back: ModelList = serde_json::from_str(&json).expect("deserialize");
}