use aidapter::gemini::types::*;
use aidapter::gemini::prefix::*;

// =============================================================================
// Gemini ChatRequest 序列化
// =============================================================================

#[test]
fn test_chat_request_text_only() {
    let req = GeminiChatRequest {
        contents: vec![
            Content {
                role: Some(Role::User),
                parts: vec![Part::Text("Hello, Gemini!".into())],
            },
        ],
        system_instruction: Some(Content {
            role: None,
            parts: vec![Part::Text("You are helpful.".into())],
        }),
        tools: None,
        tool_config: None,
        generation_config: Some(GenerationConfig {
            stop_sequences: None,
            response_mime_type: None,
            response_schema: None,
            candidate_count: None,
            max_output_tokens: Some(1024),
            temperature: Some(0.7),
            top_p: None,
            top_k: None,
            presence_penalty: None,
            frequency_penalty: None,
            response_logprobs: None,
            logprobs: None,
        }),
        safety_settings: None,
        cached_content: None,
    };

    let json = serde_json::to_string_pretty(&req).expect("serialize ChatRequest");
    assert!(json.contains("Hello, Gemini!"));
    assert!(json.contains("You are helpful."));
    assert!(json.contains("systemInstruction"), "Gemini types should use camelCase field names");
    assert!(json.contains("generationConfig"), "should contain generationConfig");

    let _deser: GeminiChatRequest = serde_json::from_str(&json).expect("deserialize ChatRequest");
}

#[test]
fn test_chat_request_with_tools() {
    let req = GeminiChatRequest {
        contents: vec![Content {
            role: Some(Role::User),
            parts: vec![Part::Text("What's the weather?".into())],
        }],
        system_instruction: None,
        tools: Some(vec![Tool {
            function_declarations: Some(vec![
                FunctionDeclaration {
                    name: "get_weather".into(),
                    description: Some("Get weather for a location".into()),
                    parameters: Some(Schema {
                        r#type: SchemaType::Object,
                        description: None,
                        format: None,
                        nullable: None,
                        r#enum: None,
                        items: None,
                        properties: Some(std::collections::HashMap::from([
                            ("location".into(), Schema {
                                r#type: SchemaType::String,
                                description: Some("City name".into()),
                                format: None,
                                nullable: None,
                                r#enum: None,
                                items: None,
                                properties: None,
                                required: None,
                            }),
                        ])),
                        required: Some(vec!["location".into()]),
                    }),
                },
            ]),
            code_execution: None,
        }]),
        tool_config: Some(ToolConfig {
            function_calling_config: Some(FunctionCallingConfig {
                mode: Some(FunctionCallingMode::Auto),
                allowed_function_names: None,
            }),
        }),
        generation_config: None,
        safety_settings: None,
        cached_content: None,
    };

    let json = serde_json::to_string_pretty(&req).expect("serialize tool request");
    assert!(json.contains("functionDeclarations"));
    assert!(json.contains("get_weather"));
    assert!(json.contains("toolConfig"));
    assert!(json.contains("functionCallingConfig"));

    let _deser: GeminiChatRequest = serde_json::from_str(&json).expect("deserialize tool request");
}

// =============================================================================
// ChatResponse 序列化
// =============================================================================

#[test]
fn test_chat_response() {
    let resp = GeminiChatResponse {
        candidates: vec![Candidate {
            content: Content {
                role: Some(Role::Model),
                parts: vec![Part::Text("The weather is sunny.".into())],
            },
            finish_reason: Some(FinishReason::Stop),
            safety_ratings: Some(vec![SafetyRating {
                category: HarmCategory::HarmCategoryHarassment,
                probability: HarmProbability::Negligible,
                blocked: Some(false),
            }]),
            citation_metadata: None,
            token_count: Some(10),
            grounding_attributions: None,
            index: Some(0),
        }],
        prompt_feedback: None,
        usage_metadata: Some(UsageMetadata {
            prompt_token_count: 15,
            candidates_token_count: Some(10),
            total_token_count: 25,
            cached_content_token_count: Some(5),
        }),
        model_version: Some("gemini-2.0-flash".into()),
    };

    let json = serde_json::to_string_pretty(&resp).expect("serialize ChatResponse");
    assert!(json.contains("The weather is sunny"));
    assert!(json.contains("promptTokenCount"));
    assert!(json.contains("STOP"));
    assert!(json.contains("modelVersion"));

    let _deser: GeminiChatResponse = serde_json::from_str(&json).expect("deserialize ChatResponse");
}

// =============================================================================
// Part 类型序列化
// =============================================================================

#[test]
fn test_part_variants() {
    let parts = vec![
        Part::Text("Hello".into()),
        Part::InlineData(Blob {
            mime_type: "image/png".into(),
            data: "iVBOR".into(),
        }),
        Part::FileData(FileData {
            mime_type: Some("application/pdf".into()),
            file_uri: "gs://bucket/doc.pdf".into(),
        }),
        Part::FunctionCall(FunctionCall {
            name: "get_weather".into(),
            args: Some(serde_json::json!({"location": "Beijing"})),
        }),
        Part::FunctionResponse(FunctionResponse {
            name: "get_weather".into(),
            response: serde_json::json!({"temperature": 25}),
        }),
    ];

    for part in &parts {
        let json = serde_json::to_string(part).expect("serialize Part");
        let _back: Part = serde_json::from_str(&json).expect("deserialize Part");
    }
}

#[test]
fn test_part_inline_data_camelcase() {
    let part = Part::InlineData(Blob {
        mime_type: "image/jpeg".into(),
        data: "/9j/4AAQ".into(),
    });
    let json = serde_json::to_string(&part).expect("serialize InlineData");
    // Gemini API 使用 camelCase
    assert!(json.contains("inlineData"));
    assert!(json.contains("mimeType"));
    let _back: Part = serde_json::from_str(&json).expect("deserialize InlineData");
}

// =============================================================================
// Schema 与类型转换
// =============================================================================

#[test]
fn test_schema_from_json_value() {
    let json_value = serde_json::json!({
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "City name"
            }
        },
        "required": ["location"]
    });

    let schema = Schema::from(&json_value);
    assert_eq!(schema.r#type, SchemaType::Object);
    assert!(schema.properties.is_some());
    assert!(schema.required.is_some());
    assert_eq!(schema.required.as_ref().unwrap().len(), 1);
    assert_eq!(schema.required.as_ref().unwrap()[0], "location");
}

#[test]
fn test_schema_to_json_value() {
    let schema = Schema {
        r#type: SchemaType::Object,
        description: Some("A weather query".into()),
        format: None,
        nullable: None,
        r#enum: None,
        items: None,
        properties: Some(std::collections::HashMap::from([
            ("location".into(), Schema {
                r#type: SchemaType::String,
                description: Some("City name".into()),
                format: None,
                nullable: None,
                r#enum: None,
                items: None,
                properties: None,
                required: None,
            }),
        ])),
        required: Some(vec!["location".into()]),
    };

    let json_value: serde_json::Value = serde_json::Value::from(&schema);
    assert_eq!(json_value["type"], "object");
    assert_eq!(json_value["properties"]["location"]["type"], "string");
    assert_eq!(json_value["required"][0], "location");
}

// =============================================================================
// 枚举类型序列化（SCREAMING_SNAKE_CASE）
// =============================================================================

#[test]
fn test_enums_screaming_snake_case() {
    // FinishReason
    assert_eq!(
        serde_json::to_string(&FinishReason::Stop).expect("serialize FinishReason"),
        "\"STOP\""
    );
    assert_eq!(
        serde_json::to_string(&FinishReason::MaxTokens).expect("serialize FinishReason"),
        "\"MAX_TOKENS\""
    );

    // HarmCategory
    assert_eq!(
        serde_json::to_string(&HarmCategory::HarmCategoryToxicity).expect("serialize HarmCategory"),
        "\"HARM_CATEGORY_TOXICITY\""
    );

    // FunctionCallingMode
    assert_eq!(
        serde_json::to_string(&FunctionCallingMode::Auto).expect("serialize FunctionCallingMode"),
        "\"AUTO\""
    );

    // SchemaType
    assert_eq!(
        serde_json::to_string(&SchemaType::String).expect("serialize SchemaType"),
        "\"STRING\""
    );
    assert_eq!(
        serde_json::to_string(&SchemaType::Object).expect("serialize SchemaType"),
        "\"OBJECT\""
    );
}

// =============================================================================
// 嵌入向量类型
// =============================================================================

#[test]
fn test_embed_types() {
    let req = EmbedRequest {
        model: "models/text-embedding-004".into(),
        content: Content {
            role: None,
            parts: vec![Part::Text("Hello world".into())],
        },
        task_type: Some(TaskType::RetrievalQuery),
        title: None,
        output_dimensionality: Some(256),
    };

    let json = serde_json::to_string(&req).expect("serialize EmbedRequest");
    assert!(json.contains("text-embedding-004"));
    assert!(json.contains("taskType"));
    assert!(json.contains("RETRIEVAL_QUERY"));
    assert!(json.contains("outputDimensionality"));
    let _back: EmbedRequest = serde_json::from_str(&json).expect("deserialize EmbedRequest");

    let resp = EmbedResponse {
        embedding: ContentEmbedding {
            values: vec![0.1, 0.2, 0.3],
        },
    };
    let json = serde_json::to_string(&resp).expect("serialize EmbedResponse");
    assert!(json.contains("0.1"));
    let _back: EmbedResponse = serde_json::from_str(&json).expect("deserialize EmbedResponse");
}

// =============================================================================
// ErrorResponse
// =============================================================================

#[test]
fn test_error_response() {
    let err = ErrorResponse {
        error: ErrorDetail {
            code: 429,
            message: "Resource has been exhausted".into(),
            status: Some("RESOURCE_EXHAUSTED".into()),
        },
    };

    let json = serde_json::to_string(&err).expect("serialize ErrorResponse");
    assert!(json.contains("429"));
    assert!(json.contains("Resource has been exhausted"));
    let _back: ErrorResponse = serde_json::from_str(&json).expect("deserialize ErrorResponse");
}

// =============================================================================
// FinishReason Display
// =============================================================================

#[test]
fn test_finish_reason_display() {
    assert_eq!(FinishReason::Stop.to_string(), "stop");
    assert_eq!(FinishReason::MaxTokens.to_string(), "length");
    assert_eq!(FinishReason::Safety.to_string(), "content_filter");
    assert_eq!(FinishReason::MalformedFunctionCall.to_string(), "tool_calls");
}

// =============================================================================
// Role Display
// =============================================================================

#[test]
fn test_role_display() {
    assert_eq!(Role::User.to_string(), "user");
    assert_eq!(Role::Model.to_string(), "model");
}

// =============================================================================
// ModelInfo/ModelList 类型序列化
// =============================================================================

#[test]
fn test_model_info_serialization() {
    let m = ModelInfo { name: "models/g1".into(), version: "1".into(), display_name: "G1".into(), description: "d".into(), input_token_limit: 100, output_token_limit: 50, supported_generation_methods: vec!["generateContent".into()], base_model_id: None, temperature: None, top_p: None, top_k: None };
    let json = serde_json::to_string(&m).expect("serialize");
    assert!(json.contains("displayName"));
    assert!(json.contains("inputTokenLimit"));
    let _back: ModelInfo = serde_json::from_str(&json).expect("deserialize");
}

#[test]
fn test_model_list_serialization() {
    let resp = ModelList { models: vec![ModelInfo { name: "models/g1".into(), version: "1".into(), display_name: "G1".into(), description: "d".into(), input_token_limit: 1, output_token_limit: 1, supported_generation_methods: vec![], base_model_id: None, temperature: None, top_p: None, top_k: None }], next_page_token: None };
    let json = serde_json::to_string(&resp).expect("serialize");
    assert!(json.contains("models/g1"));
    let _back: ModelList = serde_json::from_str(&json).expect("deserialize");
}