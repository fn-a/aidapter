use aidapter::openai::types::*;
use aidapter::openai::prefix::*;

// =============================================================================
// OpenAI ChatRequest 序列化
// =============================================================================

#[test]
fn test_chat_request_text_only() {
    let req = OpenAIChatRequest {
        model: "gpt-4o".into(),
        messages: vec![
            Message::System {
                content: MessageContent::String("You are helpful.".into()),
                name: None,
            },
            Message::User {
                content: MessageContent::String("Hello!".into()),
                name: None,
            },
        ],
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        temperature: Some(0.7),
        top_p: None,
        max_completion_tokens: Some(100),
        max_tokens: None,
        n: None,
        modalities: None,
        audio: None,
        response_format: None,
        prediction: None,
        verbosity: None,
        stop: None,
        logprobs: None,
        top_logprobs: None,
        logit_bias: None,
        frequency_penalty: None,
        presence_penalty: None,
        reasoning_effort: None,
        stream: None,
        stream_options: None,
        service_tier: None,
        store: None,
        prompt_cache_key: None,
        prompt_cache_retention: None,
        metadata: None,
        safety_identifier: None,
        user: None,
        seed: None,
        function_call: None,
        functions: None,
        web_search_options: None,
    };

    let json = serde_json::to_string_pretty(&req).expect("serialize ChatRequest");
    assert!(json.contains("gpt-4o"));
    assert!(json.contains("You are helpful."));
    assert!(json.contains("Hello!"));
    assert!(json.contains("temperature"));

    // 反序列化回来验证
    let _deser: OpenAIChatRequest = serde_json::from_str(&json).expect("deserialize ChatRequest");
}

#[test]
fn test_chat_request_with_tools() {
    let req = OpenAIChatRequest {
        model: "gpt-4o".into(),
        messages: vec![
            Message::User {
                content: MessageContent::String("What's the weather?".into()),
                name: None,
            },
        ],
        tools: Some(vec![
            Tool {
                r#type: "function".into(),
                function: Function {
                    name: "get_weather".into(),
                    description: Some("Get current weather".into()),
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "location": { "type": "string" }
                        },
                        "required": ["location"]
                    }),
                },
            },
        ]),
        tool_choice: Some(ToolChoice::String("auto".into())),
        parallel_tool_calls: Some(true),
        temperature: Some(0.7),
        top_p: None,
        max_completion_tokens: Some(200),
        max_tokens: None,
        n: None,
        modalities: None,
        audio: None,
        response_format: None,
        prediction: None,
        verbosity: None,
        stop: None,
        logprobs: None,
        top_logprobs: None,
        logit_bias: None,
        frequency_penalty: None,
        presence_penalty: None,
        reasoning_effort: None,
        stream: None,
        stream_options: None,
        service_tier: None,
        store: None,
        prompt_cache_key: None,
        prompt_cache_retention: None,
        metadata: None,
        safety_identifier: None,
        user: None,
        seed: None,
        function_call: None,
        functions: None,
        web_search_options: None,
    };

    let json = serde_json::to_string_pretty(&req).expect("serialize tool request");
    assert!(json.contains("get_weather"));
    assert!(json.contains("\"auto\""));
    assert!(json.contains("parallel_tool_calls"));

    let _deser: OpenAIChatRequest = serde_json::from_str(&json).expect("deserialize tool request");
}

#[test]
fn test_chat_request_with_tool_choice_object() {
    // 测试命名工具选择
    let tool_choice = ToolChoice::Object {
        r#type: "function".into(),
        function: FunctionName::Named { name: "get_weather".into() },
    };
    let json = serde_json::to_string(&tool_choice).expect("serialize tool_choice");
    assert!(json.contains("get_weather"));
    assert!(json.contains("function"));

    let _deser: ToolChoice = serde_json::from_str(&json).expect("deserialize tool_choice");
}

// =============================================================================
// Message 序列化
// =============================================================================

#[test]
fn test_message_variants() {
    // System
    let msg = Message::System {
        content: MessageContent::String("system prompt".into()),
        name: None,
    };
    let json = serde_json::to_string(&msg).expect("serialize system");
    assert!(json.contains("\"role\":\"system\""));
    let _back: Message = serde_json::from_str(&json).expect("deserialize system");

    // User with content array
    let msg = Message::User {
        content: MessageContent::Array(vec![
            ContentPart::Text { text: "look at this".into() },
            ContentPart::ImageUrl {
                image_url: PartImageUrl {
                    url: "data:image/png;base64,iVBOR".into(),
                    detail: Some(PartImageDetail::High),
                },
            },
        ]),
        name: None,
    };
    let json = serde_json::to_string(&msg).expect("serialize user with image");
    assert!(json.contains("\"role\":\"user\""));
    assert!(json.contains("image_url"));
    let _back: Message = serde_json::from_str(&json).expect("deserialize user with image");

    // Assistant with tool_calls
    let msg = Message::Assistant {
        content: Some(MessageContent::String("Let me check".into())),
        tool_calls: Some(vec![
            ToolCall::Function {
                id: "call_123".into(),
                function: FunctionCall {
                    name: "get_weather".into(),
                    arguments: r#"{"location":"Beijing"}"#.into(),
                },
            },
        ]),
        audio: None,
        function_call: None,
        name: None,
        refusal: None,
    };
    let json = serde_json::to_string(&msg).expect("serialize assistant");
    assert!(json.contains("\"role\":\"assistant\""));
    assert!(json.contains("tool_calls"));
    assert!(json.contains("call_123"));
    let _back: Message = serde_json::from_str(&json).expect("deserialize assistant");

    // Tool
    let msg = Message::Tool {
        content: MessageContent::String("25°C".into()),
        tool_call_id: "call_123".into(),
    };
    let json = serde_json::to_string(&msg).expect("serialize tool");
    assert!(json.contains("\"role\":\"tool\""));
    let _back: Message = serde_json::from_str(&json).expect("deserialize tool");

    // Developer
    let msg = Message::Developer {
        content: MessageContent::String("dev instructions".into()),
        name: None,
    };
    let json = serde_json::to_string(&msg).expect("serialize developer");
    assert!(json.contains("\"role\":\"developer\""));
}

// =============================================================================
// ChatResponse 序列化
// =============================================================================

#[test]
fn test_chat_response() {
    let resp = ChatResponse {
        id: "chatcmpl-123".into(),
        model: "gpt-4o".into(),
        choices: vec![Choice {
            index: 0,
            message: Message::Assistant {
                content: Some(MessageContent::String("Hello!".into())),
                tool_calls: None,
                audio: None,
                function_call: None,
                name: None,
                refusal: None,
            },
            finish_reason: Some("stop".into()),
        }],
        usage: Usage {
            prompt_tokens: 10,
            completion_tokens: 20,
            total_tokens: 30,
        },
        created: 1700000000,
        system_fingerprint: Some("fp_abc".into()),
    };

    let json = serde_json::to_string_pretty(&resp).expect("serialize ChatResponse");
    assert!(json.contains("chatcmpl-123"));
    assert!(json.contains("Hello!"));
    assert!(json.contains("system_fingerprint"));
    assert!(json.contains("fp_abc"));

    let _deser: ChatResponse = serde_json::from_str(&json).expect("deserialize ChatResponse");
}

// =============================================================================
// 流式响应序列化
// =============================================================================

#[test]
fn test_stream_chunk() {
    let chunk = StreamChunk {
        id: "chatcmpl-123".into(),
        object: "chat.completion.chunk".into(),
        created: 1700000000,
        model: "gpt-4o".into(),
        choices: vec![StreamChoice {
            index: 0,
            delta: StreamDelta {
                role: Some(Role::Assistant),
                content: Some("Hello".into()),
                tool_calls: None,
            },
            finish_reason: None,
        }],
    };

    let json = serde_json::to_string(&chunk).expect("serialize StreamChunk");
    assert!(json.contains("chat.completion.chunk"));
    assert!(json.contains("Hello"));

    let _deser: StreamChunk = serde_json::from_str(&json).expect("deserialize StreamChunk");
}

#[test]
fn test_stream_chunk_binary_conversion() {
    let chunk = StreamChunk {
        id: "chatcmpl-123".into(),
        object: "chat.completion.chunk".into(),
        created: 1700000000,
        model: "gpt-4o".into(),
        choices: vec![StreamChoice {
            index: 0,
            delta: StreamDelta {
                role: None,
                content: Some("world".into()),
                tool_calls: None,
            },
            finish_reason: None,
        }],
    };

    let bytes: Vec<u8> = Vec::from(&chunk);
    let text = String::from_utf8(bytes).expect("valid utf8");
    assert!(text.starts_with("data: "));
    assert!(text.ends_with("\n\n"));
}

// =============================================================================
// 嵌入向量类型序列化
// =============================================================================

#[test]
fn test_embed_types() {
    let req = EmbedRequest {
        input: EmbedInput::Text("Hello world".into()),
        model: "text-embedding-3-small".into(),
        encoding_format: Some("float".into()),
        dimensions: Some(256),
        user: None,
    };

    let json = serde_json::to_string(&req).expect("serialize EmbedRequest");
    assert!(json.contains("text-embedding-3-small"));
    let _back: EmbedRequest = serde_json::from_str(&json).expect("deserialize EmbedRequest");

    let resp = EmbedResponse {
        object: "list".into(),
        data: vec![EmbedData {
            object: "embedding".into(),
            embedding: vec![0.1, 0.2, 0.3],
            index: 0,
        }],
        model: "text-embedding-3-small".into(),
        usage: EmbedUsage {
            prompt_tokens: 3,
            total_tokens: 3,
        },
    };

    let json = serde_json::to_string(&resp).expect("serialize EmbedResponse");
    assert!(json.contains("0.1"));
    assert!(json.contains("0.2"));
    let _back: EmbedResponse = serde_json::from_str(&json).expect("deserialize EmbedResponse");
}

// =============================================================================
// 枚举类型序列化
// =============================================================================

#[test]
fn test_enums_serialization() {
    // Stop
    let stop = Stop::String("STOP".into());
    let json = serde_json::to_string(&stop).expect("serialize stop string");
    assert_eq!(json, "\"STOP\"");
    let _back: Stop = serde_json::from_str(&json).expect("deserialize stop string");

    let stop = Stop::Array(vec!["STOP".into(), "END".into()]);
    let json = serde_json::to_string(&stop).expect("serialize stop array");
    assert!(json.contains("STOP"));
    assert!(json.contains("END"));

    // ResponseFormat
    let fmt = ResponseFormat::JsonObject;
    let json = serde_json::to_string(&fmt).expect("serialize json_object");
    assert_eq!(json, r#"{"type":"json_object"}"#);

    // ReasoningEffort
    let effort = ReasoningEffort::Medium;
    let json = serde_json::to_string(&effort).expect("serialize reasoning_effort");
    assert_eq!(json, "\"medium\"");
}

// =============================================================================
// ModelInfo/ModelList 类型序列化
// =============================================================================

#[test]
fn test_model_info_serialization() {
    let m = ModelInfo { id: "gpt-4o".into(), created: 1700000000, object: "model".into(), owned_by: "openai".into() };
    let json = serde_json::to_string(&m).expect("serialize");
    assert!(json.contains("gpt-4o"));
    let _back: ModelInfo = serde_json::from_str(&json).expect("deserialize");
}

#[test]
fn test_model_list_serialization() {
    let resp = ModelList { object: "list".into(), data: vec![
        ModelInfo { id: "g1".into(), created: 1, object: "model".into(), owned_by: "o".into() },
    ]};
    let json = serde_json::to_string(&resp).expect("serialize");
    assert!(json.contains("\"list\""));
    let _back: ModelList = serde_json::from_str(&json).expect("deserialize");
}
