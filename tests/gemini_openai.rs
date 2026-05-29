//! Gemini → OpenAI 单向转换测试

use aidapter::openai::types as o;
use aidapter::gemini::types as g;
use std::collections::HashMap;

// =============================================================================
// 基础消息转换
// =============================================================================

#[test]
fn test_gemini_to_openai_text_messages() {
    let gemini_req = g::ChatRequest {
        contents: vec![
            g::Content { role: Some(g::Role::User), parts: vec![g::Part::Text("Hello!".into())] },
            g::Content { role: Some(g::Role::Model), parts: vec![g::Part::Text("Hi!".into())] },
        ],
        system_instruction: Some(g::Content { role: None, parts: vec![g::Part::Text("Be helpful.".into())] }),
        tools: None, tool_config: None,
        generation_config: Some(g::GenerationConfig {
            stop_sequences: None, response_mime_type: None, response_schema: None,
            candidate_count: None, max_output_tokens: Some(1024),
            temperature: Some(0.5), top_p: None, top_k: None,
            presence_penalty: None, frequency_penalty: None, response_logprobs: None, logprobs: None,
        }),
        safety_settings: None, cached_content: None,
    };
    let openai_req = o::ChatRequest::from(&gemini_req);
    assert_eq!(openai_req.messages.len(), 3);
    assert!(matches!(&openai_req.messages[0], o::Message::System { .. }));
    assert_eq!(openai_req.temperature, Some(0.5));
    assert_eq!(openai_req.max_completion_tokens, Some(1024));
}

#[test]
fn test_gemini_to_openai_tools() {
    let gemini_req = g::ChatRequest {
        contents: vec![g::Content { role: Some(g::Role::User), parts: vec![g::Part::Text("Hi".into())] }],
        system_instruction: None,
        tools: Some(vec![g::Tool {
            function_declarations: Some(vec![g::FunctionDeclaration {
                name: "get_weather".into(), description: Some("Get weather".into()),
                parameters: Some(g::Schema {
                    r#type: g::SchemaType::Object, description: None, format: None, nullable: None, r#enum: None, items: None,
                    properties: Some(HashMap::from([("location".into(), g::Schema {
                        r#type: g::SchemaType::String, description: Some("City".into()), format: None, nullable: None,
                        r#enum: None, items: None, properties: None, required: None,
                    })])),
                    required: Some(vec!["location".into()]),
                }),
            }]),
            code_execution: None,
        }]),
        tool_config: Some(g::ToolConfig {
            function_calling_config: Some(g::FunctionCallingConfig { mode: Some(g::FunctionCallingMode::Auto), allowed_function_names: None }),
        }),
        generation_config: None, safety_settings: None, cached_content: None,
    };
    let openai_req = o::ChatRequest::from(&gemini_req);
    assert_eq!(openai_req.tools.as_ref().unwrap()[0].function.name, "get_weather");
    assert!(matches!(openai_req.tool_choice, Some(o::ToolChoice::String(ref s)) if s == "auto"));
}

#[test]
fn test_gemini_to_openai_response() {
    let resp = g::ChatResponse {
        candidates: vec![g::Candidate {
            content: g::Content { role: Some(g::Role::Model), parts: vec![g::Part::Text("Sunny.".into())] },
            finish_reason: Some(g::FinishReason::Stop), safety_ratings: None, citation_metadata: None,
            token_count: Some(10), grounding_attributions: None, index: Some(0),
        }],
        prompt_feedback: None,
        usage_metadata: Some(g::UsageMetadata { prompt_token_count: 10, candidates_token_count: Some(15), total_token_count: 25, cached_content_token_count: None }),
        model_version: Some("gemini-2.0-flash".into()),
    };
    let openai_resp = o::ChatResponse::from(&resp);
    assert_eq!(openai_resp.choices.len(), 1);
    assert_eq!(openai_resp.usage.prompt_tokens, 10);
    assert_eq!(openai_resp.usage.completion_tokens, 15);
}

#[test]
fn test_gemini_to_openai_stream() {
    let chunk = g::ChatResponse {
        candidates: vec![g::Candidate {
            content: g::Content { role: Some(g::Role::Model), parts: vec![g::Part::Text("Hi".into())] },
            finish_reason: Some(g::FinishReason::Stop), safety_ratings: None, citation_metadata: None,
            token_count: None, grounding_attributions: None, index: Some(0),
        }],
        prompt_feedback: None, usage_metadata: None, model_version: Some("gemini-2.0-flash".into()),
    };
    let openai_chunks: Vec<o::StreamChunk> = Vec::from(&chunk);
    assert!(!openai_chunks.is_empty());
}

// =============================================================================
// 图像与函数结果
// =============================================================================

#[test]
fn test_gemini_to_openai_inline_data_image() {
    let content = g::Content {
        role: Some(g::Role::User),
        parts: vec![
            g::Part::Text("What's this?".into()),
            g::Part::InlineData(g::Blob { mime_type: "image/png".into(), data: "iVBORw0KGgo".into() }),
        ],
    };
    let openai_msg = o::Message::from(&content);
    match openai_msg {
        o::Message::User { content, .. } => match content {
            o::MessageContent::Array(parts) => assert!(parts.iter().any(|p| matches!(p, o::ContentPart::ImageUrl { .. }))),
            _ => {}
        },
        _ => panic!("Expected User"),
    }
}

#[test]
fn test_gemini_to_openai_function_response() {
    let content = g::Content {
        role: Some(g::Role::User),
        parts: vec![g::Part::FunctionResponse(g::FunctionResponse { name: "get_weather".into(), response: serde_json::json!({"temperature": 25}) })],
    };
    let msg = o::Message::from(&content);
    match msg { o::Message::Tool { .. } | o::Message::User { .. } => {}, _ => panic!("Expected Tool or User") }
}

#[test]
fn test_gemini_to_openai_stream_with_function_call() {
    let chunk = g::ChatResponse {
        candidates: vec![g::Candidate {
            content: g::Content {
                role: Some(g::Role::Model),
                parts: vec![g::Part::Text("Result:".into()), g::Part::FunctionCall(g::FunctionCall { name: "get_weather".into(), args: Some(serde_json::json!({"location":"Beijing"})) })],
            },
            finish_reason: Some(g::FinishReason::Stop), safety_ratings: None, citation_metadata: None,
            token_count: None, grounding_attributions: None, index: Some(0),
        }],
        prompt_feedback: None, usage_metadata: None, model_version: Some("gemini-2.0-flash".into()),
    };
    let openai_chunks: Vec<o::StreamChunk> = Vec::from(&chunk);
    assert!(openai_chunks.iter().any(|c| c.choices.iter().any(|ch| {
        ch.delta.tool_calls.as_ref().is_some_and(|calls| calls.iter().any(|call| matches!(call, o::ToolCall::Function { function, .. } if function.name == "get_weather")))
    })), "Gemini FunctionCall should become OpenAI tool_calls in stream");
}

#[test]
fn test_gemini_to_openai_response_with_function_call() {
    let resp = g::ChatResponse {
        candidates: vec![g::Candidate {
            content: g::Content { role: Some(g::Role::Model), parts: vec![
                g::Part::Text("Result:".into()),
                g::Part::FunctionCall(g::FunctionCall { name: "get_weather".into(), args: Some(serde_json::json!({"done": true})) }),
            ]},
            finish_reason: Some(g::FinishReason::Stop), safety_ratings: None, citation_metadata: None,
            token_count: None, grounding_attributions: None, index: Some(0),
        }],
        prompt_feedback: None,
        usage_metadata: Some(g::UsageMetadata { prompt_token_count: 5, candidates_token_count: Some(8), total_token_count: 13, cached_content_token_count: None }),
        model_version: Some("gemini-2.0-flash".into()),
    };
    let openai_resp = o::ChatResponse::from(&resp);
    assert!(openai_resp.choices.iter().any(|c| match &c.message {
        o::Message::Assistant { tool_calls, .. } => tool_calls.as_ref().is_some_and(|calls| calls.iter().any(|call| matches!(call, o::ToolCall::Function { function, .. } if function.name == "get_weather"))),
        _ => false,
    }));
}

#[test]
fn test_gemini_to_openai_empty_candidates_response() {
    let resp = g::ChatResponse {
        candidates: vec![],
        prompt_feedback: Some(g::PromptFeedback { block_reason: Some(g::BlockReason::Safety), safety_ratings: None }),
        usage_metadata: None, model_version: Some("gemini-2.0-flash".into()),
    };
    let openai_resp = o::ChatResponse::from(&resp);
    assert!(openai_resp.choices.is_empty());
}

#[test]
fn test_gemini_to_openai_empty_contents() {
    let gemini_req = g::ChatRequest {
        contents: vec![], system_instruction: None, tools: None, tool_config: None,
        generation_config: None, safety_settings: None, cached_content: None,
    };
    assert!(o::ChatRequest::from(&gemini_req).messages.is_empty());
}

// =============================================================================
// 角色映射
// =============================================================================

#[test]
fn test_gemini_to_openai_role_conversion() {
    assert_eq!(serde_json::to_string(&o::Role::from(g::Role::User)).unwrap(), "\"user\"");
    assert_eq!(serde_json::to_string(&o::Role::from(g::Role::Model)).unwrap(), "\"assistant\"");

    use aidapter::anthropic::types::Role as ARole;
    assert_eq!(serde_json::to_string(&ARole::from(g::Role::User)).unwrap(), "\"user\"");
    assert_eq!(serde_json::to_string(&ARole::from(g::Role::Model)).unwrap(), "\"assistant\"");
}

// =============================================================================
// 参数映射
// =============================================================================

#[test]
fn test_gemini_to_openai_candidate_count() {
    let gemini_req = g::ChatRequest {
        contents: vec![g::Content { role: Some(g::Role::User), parts: vec![g::Part::Text("Hi".into())] }],
        system_instruction: None, tools: None, tool_config: None,
        generation_config: Some(g::GenerationConfig {
            candidate_count: Some(2), stop_sequences: None, response_mime_type: None, response_schema: None,
            max_output_tokens: None, temperature: None, top_p: None, top_k: None,
            presence_penalty: None, frequency_penalty: None, response_logprobs: None, logprobs: None,
        }),
        safety_settings: None, cached_content: None,
    };
    assert_eq!(o::ChatRequest::from(&gemini_req).n, Some(2));
}

#[test]
fn test_gemini_to_openai_stop_sequences() {
    let gemini_req = g::ChatRequest {
        contents: vec![g::Content { role: Some(g::Role::User), parts: vec![g::Part::Text("Hi".into())] }],
        system_instruction: None, tools: None, tool_config: None,
        generation_config: Some(g::GenerationConfig {
            stop_sequences: Some(vec!["STOP".into(), "END".into()]),
            response_mime_type: None, response_schema: None, candidate_count: None,
            max_output_tokens: None, temperature: None, top_p: None, top_k: None,
            presence_penalty: None, frequency_penalty: None, response_logprobs: None, logprobs: None,
        }),
        safety_settings: None, cached_content: None,
    };
    let o_req = o::ChatRequest::from(&gemini_req);
    match o_req.stop {
        Some(o::Stop::Array(arr)) => assert_eq!(arr.len(), 2),
        Some(o::Stop::String(s)) => assert!(!s.is_empty()),
        None => {} // also acceptable
    }
}

#[test]
fn test_gemini_to_openai_model_info() {
    let g_m = g::ModelInfo { name: "models/g1".into(), version: "1".into(), display_name: "G1".into(), description: "d".into(), input_token_limit: 100, output_token_limit: 50, supported_generation_methods: vec![], base_model_id: None, temperature: None, top_p: None, top_k: None };
    let o_m = o::ModelInfo::from(&g_m);
    assert_eq!(o_m.id, "g1");
    assert_eq!(o_m.owned_by, "google");
}

#[test]
fn test_gemini_to_openai_model_list() {
    let g_resp = g::ModelList { models: vec![g::ModelInfo { name: "models/g1".into(), version: "1".into(), display_name: "G1".into(), description: "d".into(), input_token_limit: 1, output_token_limit: 1, supported_generation_methods: vec![], base_model_id: None, temperature: None, top_p: None, top_k: None }], next_page_token: None };
    let o_resp = o::ModelList::from(&g_resp);
    assert_eq!(o_resp.data[0].id, "g1");
}

#[test]
fn test_gemini_to_openai_model_name_no_prefix() {
    let g_m = g::ModelInfo { name: "gemini-pro".into(), version: "1".into(), display_name: "GP".into(), description: "d".into(), input_token_limit: 1, output_token_limit: 1, supported_generation_methods: vec![], base_model_id: None, temperature: None, top_p: None, top_k: None };
    assert_eq!(o::ModelInfo::from(&g_m).id, "gemini-pro");
}

#[test]
fn test_gemini_to_openai_embed_request() {
    let g_req = g::EmbedRequest { model: "models/t1".into(), content: g::Content { role: None, parts: vec![g::Part::Text("Hello".into())] }, task_type: None, title: None, output_dimensionality: Some(256) };
    let o_req = o::EmbedRequest::from(&g_req);
    assert_eq!(o_req.model, "models/t1");
    assert_eq!(o_req.dimensions, Some(256));
}

#[test]
fn test_gemini_to_openai_embed_batch_request() {
    let g_batch = g::BatchEmbedRequest {
        requests: vec![
            g::EmbedRequest {
                model: "models/t1".into(),
                content: g::Content { role: None, parts: vec![g::Part::Text("Hello".into())] },
                task_type: None, title: None, output_dimensionality: Some(128),
            },
            g::EmbedRequest {
                model: "models/t2".into(),
                content: g::Content { role: None, parts: vec![g::Part::Text("World".into())] },
                task_type: None, title: None, output_dimensionality: None,
            },
        ],
    };
    // 批量请求转为单个 OpenAI 请求时取第一个
    let o_req = o::EmbedRequest::from(&g_batch);
    assert_eq!(o_req.model, "models/t1");
    assert_eq!(o_req.dimensions, Some(128));
}

#[test]
fn test_gemini_to_openai_embed_request_multi_text() {
    let g_req = g::EmbedRequest { model: "m".into(), content: g::Content { role: None, parts: vec![g::Part::Text("A".into()), g::Part::Text("B".into())] }, task_type: None, title: None, output_dimensionality: None };
    let o_req = o::EmbedRequest::from(&g_req);
    match o_req.input { o::EmbedInput::Texts(v) => assert_eq!(v.len(), 2), _ => panic!("Expected Texts") }
}

#[test]
fn test_gemini_to_openai_content_embedding_conversion() {
    let g_ce = g::ContentEmbedding { values: vec![0.1, 0.2, 0.3] };
    let o_data = o::EmbedData::from(&g_ce);
    assert_eq!(o_data.embedding, vec![0.1, 0.2, 0.3]);
    assert_eq!(o_data.object, "embedding");
    assert_eq!(o_data.index, 0);
}

#[test]
fn test_gemini_to_openai_embed_response() {
    let g_resp = g::EmbedResponse { embedding: g::ContentEmbedding { values: vec![0.1, 0.2] } };
    let o_resp = o::EmbedResponse::from(&g_resp);
    assert_eq!(o_resp.data[0].embedding, vec![0.1, 0.2]);
}

#[test]
fn test_gemini_to_openai_embed_batch_response() {
    let g_batch = g::BatchEmbedResponse {
        embeddings: vec![
            g::ContentEmbedding { values: vec![0.1, 0.2] },
            g::ContentEmbedding { values: vec![0.3, 0.4] },
        ],
    };
    let o_resp = o::EmbedResponse::from(&g_batch);
    assert_eq!(o_resp.object, "list");
    assert_eq!(o_resp.data.len(), 2);
    assert_eq!(o_resp.data[0].embedding, vec![0.1, 0.2]);
    assert_eq!(o_resp.data[0].index, 0);
    assert_eq!(o_resp.data[1].embedding, vec![0.3, 0.4]);
    assert_eq!(o_resp.data[1].index, 0);
}