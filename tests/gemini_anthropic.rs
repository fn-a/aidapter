//! Gemini → Anthropic 单向转换测试

use aidapter::anthropic::types as a;
use aidapter::gemini::types as g;
use std::collections::HashMap;

// =============================================================================
// 基础消息转换
// =============================================================================

#[test]
fn test_gemini_to_anthropic_text_messages() {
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
    let a_req = a::ChatRequest::from(&gemini_req);
    assert_eq!(a_req.system.as_deref(), Some("Be helpful."));
    assert_eq!(a_req.messages.len(), 2);
    assert_eq!(a_req.max_tokens, 1024);
    assert_eq!(a_req.temperature, Some(0.5));
}

#[test]
fn test_gemini_to_anthropic_tools() {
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
    let a_req = a::ChatRequest::from(&gemini_req);
    assert!(a_req.tools.is_some());
    assert_eq!(a_req.tools.as_ref().unwrap()[0].name, "get_weather");
}

#[test]
fn test_gemini_to_anthropic_func_call() {
    let content = g::Content {
        role: Some(g::Role::Model),
        parts: vec![
            g::Part::Text("Checking.".into()),
            g::Part::FunctionCall(g::FunctionCall { name: "get_weather".into(), args: Some(serde_json::json!({"location": "Beijing"})) }),
        ],
    };
    let msg = a::Message::from(&content);
    assert_eq!(msg.role, a::Role::Assistant);
    match &msg.content {
        a::Content::Parts(parts) => assert!(matches!(&parts[1], a::ContentPart::ToolUse { name, .. } if name == "get_weather")),
        _ => panic!("Expected Parts"),
    }
}

#[test]
fn test_gemini_to_anthropic_image() {
    let content = g::Content {
        role: Some(g::Role::User),
        parts: vec![
            g::Part::Text("See this?".into()),
            g::Part::InlineData(g::Blob { mime_type: "image/jpeg".into(), data: "/9j/4AAQSkZJRg".into() }),
        ],
    };
    let msg = a::Message::from(&content);
    match &msg.content {
        a::Content::Parts(parts) => assert!(parts.iter().any(|p| matches!(p, a::ContentPart::Image { source } if source.media_type.to_string() == "image/jpeg"))),
        _ => panic!("Expected Parts"),
    }
}

#[test]
fn test_gemini_to_anthropic_response() {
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
    let a_resp = a::ChatResponse::from(&resp);
    assert_eq!(a_resp.usage.input_tokens, 10);
    assert_eq!(a_resp.usage.output_tokens, 15);
}

#[test]
fn test_gemini_to_anthropic_stream() {
    let chunk = g::ChatResponse {
        candidates: vec![g::Candidate {
            content: g::Content { role: Some(g::Role::Model), parts: vec![g::Part::Text("Hi".into())] },
            finish_reason: Some(g::FinishReason::Stop), safety_ratings: None, citation_metadata: None,
            token_count: None, grounding_attributions: None, index: Some(0),
        }],
        prompt_feedback: None, usage_metadata: None, model_version: Some("gemini-2.0-flash".into()),
    };
    let a_chunks: Vec<a::StreamChunk> = Vec::from(&chunk);
    assert!(a_chunks.iter().any(|c| matches!(&c.event, a::StreamEvent::ContentBlockStart { .. })));
}

#[test]
fn test_gemini_to_anthropic_stream_with_function_call() {
    let chunk = g::ChatResponse {
        candidates: vec![g::Candidate {
            content: g::Content { role: Some(g::Role::Model), parts: vec![
                g::Part::Text("Checking...".into()),
                g::Part::FunctionCall(g::FunctionCall { name: "get_weather".into(), args: Some(serde_json::json!({"location": "Beijing"})) }),
            ]},
            finish_reason: Some(g::FinishReason::Stop), safety_ratings: None, citation_metadata: None,
            token_count: None, grounding_attributions: None, index: Some(0),
        }],
        prompt_feedback: None, usage_metadata: None, model_version: Some("gemini-2.0-flash".into()),
    };
    let a_chunks: Vec<a::StreamChunk> = Vec::from(&chunk);
    assert!(a_chunks.iter().any(|c| matches!(&c.event, a::StreamEvent::ContentBlockStart { content_block, .. }
        if matches!(content_block, a::ContentPart::ToolUse { name, .. } if name == "get_weather"))));
}

#[test]
fn test_gemini_to_anthropic_multi_candidate_response() {
    let resp = g::ChatResponse {
        candidates: vec![
            g::Candidate { content: g::Content { role: Some(g::Role::Model), parts: vec![g::Part::Text("Answer A".into())] }, finish_reason: Some(g::FinishReason::Stop), safety_ratings: None, citation_metadata: None, token_count: None, grounding_attributions: None, index: Some(0) },
            g::Candidate { content: g::Content { role: Some(g::Role::Model), parts: vec![g::Part::Text("Answer B".into())] }, finish_reason: Some(g::FinishReason::Stop), safety_ratings: None, citation_metadata: None, token_count: None, grounding_attributions: None, index: Some(1) },
        ],
        prompt_feedback: None,
        usage_metadata: Some(g::UsageMetadata { prompt_token_count: 5, candidates_token_count: Some(10), total_token_count: 15, cached_content_token_count: None }),
        model_version: Some("gemini-2.0-flash".into()),
    };
    assert!(!a::ChatResponse::from(&resp).content.is_empty());
}

// =============================================================================
// 特殊内容
// =============================================================================

#[test]
fn test_gemini_to_anthropic_executable_code() {
    let content = g::Content {
        role: Some(g::Role::Model),
        parts: vec![g::Part::Text("Here's the code:".into()), g::Part::ExecutableCode(g::ExecutableCode { language: g::CodeLanguage::Python, code: "print('hello')".into() })],
    };
    let msg = a::Message::from(&content);
    assert_eq!(msg.role, a::Role::Assistant);
}

#[test]
fn test_gemini_to_anthropic_code_execution_result() {
    let content = g::Content {
        role: Some(g::Role::Model),
        parts: vec![g::Part::CodeExecutionResult(g::CodeExecutionResult { outcome: g::CodeExecutionOutcome::OutcomeOk, output: Some("hello world\n".into()) })],
    };
    let _ = a::Message::from(&content); // 不应 panic
}

// =============================================================================
// 参数映射
// =============================================================================

#[test]
fn test_gemini_to_anthropic_penalty() {
    let gemini_req = g::ChatRequest {
        contents: vec![g::Content { role: Some(g::Role::User), parts: vec![g::Part::Text("Hi".into())] }],
        system_instruction: None, tools: None, tool_config: None,
        generation_config: Some(g::GenerationConfig {
            presence_penalty: Some(0.5), frequency_penalty: Some(0.3),
            stop_sequences: None, response_mime_type: None, response_schema: None,
            candidate_count: None, max_output_tokens: Some(100), temperature: None, top_p: None, top_k: None,
            response_logprobs: None, logprobs: None,
        }),
        safety_settings: None, cached_content: None,
    };
    assert_eq!(a::ChatRequest::from(&gemini_req).max_tokens, 100);
}

#[test]
fn test_gemini_to_anthropic_stop_sequences() {
    let gemini_req = g::ChatRequest {
        contents: vec![g::Content { role: Some(g::Role::User), parts: vec![g::Part::Text("Hi".into())] }],
        system_instruction: None, tools: None, tool_config: None,
        generation_config: Some(g::GenerationConfig {
            stop_sequences: Some(vec!["END".into()]),
            response_mime_type: None, response_schema: None, candidate_count: None,
            max_output_tokens: None, temperature: None, top_p: None, top_k: None,
            presence_penalty: None, frequency_penalty: None, response_logprobs: None, logprobs: None,
        }),
        safety_settings: None, cached_content: None,
    };
    assert!(a::ChatRequest::from(&gemini_req).stop_sequences.is_some());
}

#[test]
fn test_gemini_to_anthropic_empty_contents() {
    let gemini_req = g::ChatRequest {
        contents: vec![], system_instruction: None, tools: None, tool_config: None,
        generation_config: None, safety_settings: None, cached_content: None,
    };
    assert!(a::ChatRequest::from(&gemini_req).messages.is_empty());
}

#[test]
fn test_gemini_to_anthropic_parameter_null_propagation() {
    let gemini_req = g::ChatRequest {
        contents: vec![g::Content { role: Some(g::Role::User), parts: vec![g::Part::Text("Hi".into())] }],
        system_instruction: None, tools: None, tool_config: None, generation_config: None,
        safety_settings: None, cached_content: None,
    };
    let a_req = a::ChatRequest::from(&gemini_req);
    assert_eq!(a_req.temperature, None);
    assert_eq!(a_req.top_p, None);
}

#[test]
fn test_gemini_to_anthropic_model_info() {
    let g_m = g::ModelInfo { name: "models/g1".into(), version: "1".into(), display_name: "G1".into(), description: "d".into(), input_token_limit: 100, output_token_limit: 50, supported_generation_methods: vec![], base_model_id: None, temperature: None, top_p: None, top_k: None };
    let a_m = a::ModelInfo::from(&g_m);
    assert_eq!(a_m.id, "g1");
    assert_eq!(a_m.display_name, "G1");
    assert_eq!(a_m.model_type, "model");
}

#[test]
fn test_gemini_to_anthropic_model_list() {
    let g_resp = g::ModelList { models: vec![
        g::ModelInfo { name: "models/g1".into(), version: "1".into(), display_name: "G1".into(), description: "d".into(), input_token_limit: 100, output_token_limit: 50, supported_generation_methods: vec![], base_model_id: None, temperature: None, top_p: None, top_k: None },
        g::ModelInfo { name: "models/g2".into(), version: "2".into(), display_name: "G2".into(), description: "e".into(), input_token_limit: 200, output_token_limit: 100, supported_generation_methods: vec![], base_model_id: None, temperature: None, top_p: None, top_k: None },
    ], next_page_token: Some("tok".into()) };
    let a_resp = a::ModelList::from(&g_resp);
    assert_eq!(a_resp.data.len(), 2);
    assert_eq!(a_resp.data[0].id, "g1");
    assert!(a_resp.has_more);
    assert!(a_resp.first_id.is_none());
}

#[test]
fn test_gemini_to_anthropic_model_name_no_prefix() {
    let g_m = g::ModelInfo { name: "gemini-pro".into(), version: "1".into(), display_name: "GP".into(), description: "d".into(), input_token_limit: 1, output_token_limit: 1, supported_generation_methods: vec![], base_model_id: None, temperature: None, top_p: None, top_k: None };
    assert_eq!(a::ModelInfo::from(&g_m).id, "gemini-pro");
}