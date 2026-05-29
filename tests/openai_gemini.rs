//! OpenAI → Gemini 单向转换测试

use aidapter::openai::types as o;
use aidapter::gemini::types as g;

// =============================================================================
// 基础消息转换
// =============================================================================

#[test]
fn test_openai_to_gemini_text_messages() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(),
        messages: vec![
            o::Message::System { content: o::MessageContent::String("Be helpful.".into()), name: None },
            o::Message::User { content: o::MessageContent::String("Hello!".into()), name: None },
            o::Message::Assistant { content: Some(o::MessageContent::String("Hi!".into())), tool_calls: None, audio: None, function_call: None, name: None, refusal: None },
        ],
        tools: None, tool_choice: None, parallel_tool_calls: None,
        temperature: Some(0.7), top_p: None, max_completion_tokens: Some(200), max_tokens: None, n: Some(1),
        modalities: None, audio: None, response_format: None, prediction: None, verbosity: None,
        stop: None, logprobs: None, top_logprobs: None, logit_bias: None,
        frequency_penalty: None, presence_penalty: None, reasoning_effort: None,
        stream: None, stream_options: None, service_tier: None,
        store: None, prompt_cache_key: None, prompt_cache_retention: None,
        metadata: None, safety_identifier: None, user: None, seed: None,
        function_call: None, functions: None, web_search_options: None,
    };
    let gemini_req = g::ChatRequest::from(&openai_req);
    assert!(gemini_req.system_instruction.is_some());
    assert_eq!(gemini_req.contents.len(), 2);
    let config = gemini_req.generation_config.as_ref().unwrap();
    assert_eq!(config.temperature, Some(0.7));
    assert_eq!(config.max_output_tokens, Some(200));
    assert_eq!(config.candidate_count, Some(1));
}

#[test]
fn test_openai_to_gemini_tools() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(),
        messages: vec![o::Message::User { content: o::MessageContent::String("Hi".into()), name: None }],
        tools: Some(vec![o::Tool {
            r#type: "function".into(), function: o::Function { name: "get_weather".into(), description: Some("Get weather".into()), parameters: serde_json::json!({"type":"object"}) },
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
    let gemini_req = g::ChatRequest::from(&openai_req);
    let decls = gemini_req.tools.as_ref().unwrap()[0].function_declarations.as_ref().unwrap();
    assert_eq!(decls[0].name, "get_weather");
    assert_eq!(gemini_req.tool_config.as_ref().unwrap().function_calling_config.as_ref().unwrap().mode, Some(g::FunctionCallingMode::Any));
}

#[test]
fn test_openai_to_gemini_tool_call() {
    let msg = o::Message::Assistant {
        content: Some(o::MessageContent::String("Checking.".into())),
        tool_calls: Some(vec![o::ToolCall::Function {
            id: "call_123".into(), function: o::FunctionCall { name: "get_weather".into(), arguments: r#"{"location":"Beijing"}"#.into() },
        }]),
        audio: None, function_call: None, name: None, refusal: None,
    };
    let content = g::Content::from(&msg);
    assert!(content.parts.iter().any(|p| matches!(p, g::Part::FunctionCall(c) if c.name == "get_weather")));
}

#[test]
fn test_openai_to_gemini_response() {
    let resp = o::ChatResponse {
        id: "chatcmpl-456".into(), model: "gpt-4o".into(),
        choices: vec![o::Choice {
            index: 0, message: o::Message::Assistant { content: Some(o::MessageContent::String("Nice.".into())), tool_calls: None, audio: None, function_call: None, name: None, refusal: None },
            finish_reason: Some("stop".into()),
        }],
        usage: o::Usage { prompt_tokens: 10, completion_tokens: 15, total_tokens: 25 },
        created: 1700000000, system_fingerprint: None,
    };
    let gemini_resp = g::ChatResponse::from(&resp);
    assert_eq!(gemini_resp.candidates.len(), 1);
    assert_eq!(gemini_resp.usage_metadata.as_ref().unwrap().prompt_token_count, 10);
}

#[test]
fn test_openai_to_gemini_stream() {
    let chunk = o::StreamChunk {
        id: "chatcmpl-123".into(), object: "chat.completion.chunk".into(), created: 1700000000, model: "gpt-4o".into(),
        choices: vec![o::StreamChoice {
            index: 0, delta: o::StreamDelta { role: Some(o::Role::Assistant), content: Some("Hello".into()), tool_calls: None }, finish_reason: None,
        }],
    };
    let gemini_chunks: Vec<g::StreamChunk> = Vec::from(&chunk);
    assert!(gemini_chunks.iter().any(|c| c.candidates.iter().any(|can| can.content.parts.iter().any(|p| matches!(p, g::Part::Text(t) if t == "Hello")))));
}

#[test]
fn test_openai_to_gemini_empty_messages() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(), messages: vec![],
        tools: None, tool_choice: None, parallel_tool_calls: None, temperature: None, top_p: None,
        max_completion_tokens: None, max_tokens: None, n: None, modalities: None, audio: None,
        response_format: None, prediction: None, verbosity: None, stop: None, logprobs: None,
        top_logprobs: None, logit_bias: None, frequency_penalty: None, presence_penalty: None,
        reasoning_effort: None, stream: None, stream_options: None, service_tier: None,
        store: None, prompt_cache_key: None, prompt_cache_retention: None, metadata: None,
        safety_identifier: None, user: None, seed: None, function_call: None, functions: None, web_search_options: None,
    };
    assert!(g::ChatRequest::from(&openai_req).contents.is_empty());
}

// =============================================================================
// 图像与函数结果
// =============================================================================

#[test]
fn test_openai_to_gemini_image_inline_data() {
    let msg = o::Message::User {
        content: o::MessageContent::Array(vec![
            o::ContentPart::Text { text: "What's this?".into() },
            o::ContentPart::ImageUrl { image_url: o::PartImageUrl { url: "data:image/png;base64,iVBORw0KGgo".into(), detail: Some(o::PartImageDetail::Auto) } },
        ]),
        name: None,
    };
    let content = g::Content::from(&msg);
    assert!(content.parts.iter().any(|p| matches!(p, g::Part::InlineData(d) if d.mime_type == "image/jpeg")));
}

#[test]
fn test_openai_to_gemini_tool_response() {
    let msg = o::Message::Tool { content: o::MessageContent::String("25°C".into()), tool_call_id: "call_123".into() };
    let content = g::Content::from(&msg);
    assert!(content.parts.iter().any(|p| matches!(p, g::Part::FunctionResponse(r) if r.name == "call_123")));
}

#[test]
fn test_openai_to_gemini_stream_with_tool_calls() {
    let chunk = o::StreamChunk {
        id: "chatcmpl-123".into(), object: "chat.completion.chunk".into(), created: 1700000000, model: "gpt-4o".into(),
        choices: vec![o::StreamChoice {
            index: 0, delta: o::StreamDelta {
                role: Some(o::Role::Assistant), content: None,
                tool_calls: Some(vec![o::ToolCall::Function {
                    id: "call_1".into(), function: o::FunctionCall { name: "get_weather".into(), arguments: r#"{"location":"Beijing"}"#.into() },
                }]),
            }, finish_reason: None,
        }],
    };
    let gemini_chunks: Vec<g::StreamChunk> = Vec::from(&chunk);
    assert!(gemini_chunks.iter().any(|c| c.candidates.iter().any(|can| can.content.parts.iter().any(|p| matches!(p, g::Part::FunctionCall(fc) if fc.name == "get_weather")))));
}

#[test]
fn test_openai_to_gemini_response_with_tool_calls() {
    let resp = o::ChatResponse {
        id: "chatcmpl-789".into(), model: "gpt-4o".into(),
        choices: vec![o::Choice {
            index: 0, message: o::Message::Assistant {
                content: Some(o::MessageContent::String("Done.".into())),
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
    assert!(g::ChatResponse::from(&resp).candidates.iter().any(|c| c.content.parts.iter().any(|p| matches!(p, g::Part::FunctionCall(..)))));
}

// =============================================================================
// 多媒体内容
// =============================================================================

#[test]
fn test_openai_to_gemini_audio_content() {
    let msg = o::Message::User {
        content: o::MessageContent::Array(vec![
            o::ContentPart::Text { text: "Hear this".into() },
            o::ContentPart::InputAudio { input_audio: o::PartInputAudio { data: "//uQxAAAAA".into(), format: o::InputAudioFormat::Wav } },
        ]),
        name: None,
    };
    let content = g::Content::from(&msg);
    assert!(content.parts.len() >= 1);
}

#[test]
fn test_openai_to_gemini_file_content() {
    let msg = o::Message::User {
        content: o::MessageContent::Array(vec![o::ContentPart::File { file: o::PartFileData { file_data: Some("base64data".into()), file_id: None, filename: Some("doc.pdf".into()) } }]),
        name: None,
    };
    let _ = g::Content::from(&msg); // 不应 panic
}

// =============================================================================
// 参数映射
// =============================================================================

#[test]
fn test_openai_to_gemini_candidate_count() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(), messages: vec![o::Message::User { content: o::MessageContent::String("Hi".into()), name: None }],
        n: Some(3),
        tools: None, tool_choice: None, parallel_tool_calls: None, temperature: None, top_p: None,
        max_completion_tokens: None, max_tokens: None, modalities: None, audio: None,
        response_format: None, prediction: None, verbosity: None, stop: None, logprobs: None,
        top_logprobs: None, logit_bias: None, frequency_penalty: None, presence_penalty: None,
        reasoning_effort: None, stream: None, stream_options: None, service_tier: None,
        store: None, prompt_cache_key: None, prompt_cache_retention: None, metadata: None,
        safety_identifier: None, user: None, seed: None, function_call: None, functions: None, web_search_options: None,
    };
    assert_eq!(g::ChatRequest::from(&openai_req).generation_config.as_ref().unwrap().candidate_count, Some(3));
}

#[test]
fn test_openai_to_gemini_logprobs() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(), messages: vec![o::Message::User { content: o::MessageContent::String("Hi".into()), name: None }],
        logprobs: Some(true), top_logprobs: Some(5),
        tools: None, tool_choice: None, parallel_tool_calls: None, temperature: None, top_p: None,
        max_completion_tokens: None, max_tokens: None, n: None, modalities: None, audio: None,
        response_format: None, prediction: None, verbosity: None, stop: None, logit_bias: None,
        frequency_penalty: None, presence_penalty: None, reasoning_effort: None,
        stream: None, stream_options: None, service_tier: None, store: None,
        prompt_cache_key: None, prompt_cache_retention: None, metadata: None, safety_identifier: None,
        user: None, seed: None, function_call: None, functions: None, web_search_options: None,
    };
    let config = g::ChatRequest::from(&openai_req).generation_config.unwrap();
    assert_eq!(config.response_logprobs, Some(true));
    assert_eq!(config.logprobs, Some(5));
}

#[test]
fn test_openai_to_gemini_penalty() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(), messages: vec![o::Message::User { content: o::MessageContent::String("Hi".into()), name: None }],
        presence_penalty: Some(0.5), frequency_penalty: Some(0.3),
        tools: None, tool_choice: None, parallel_tool_calls: None, temperature: None, top_p: None,
        max_completion_tokens: None, max_tokens: None, n: None, modalities: None, audio: None,
        response_format: None, prediction: None, verbosity: None, stop: None, logprobs: None,
        top_logprobs: None, logit_bias: None, reasoning_effort: None,
        stream: None, stream_options: None, service_tier: None, store: None,
        prompt_cache_key: None, prompt_cache_retention: None, metadata: None, safety_identifier: None,
        user: None, seed: None, function_call: None, functions: None, web_search_options: None,
    };
    let config = g::ChatRequest::from(&openai_req).generation_config.unwrap();
    assert_eq!(config.presence_penalty, Some(0.5));
    assert_eq!(config.frequency_penalty, Some(0.3));
}

#[test]
fn test_openai_to_gemini_stop() {
    let openai_req = o::ChatRequest {
        model: "gpt-4o".into(), messages: vec![o::Message::User { content: o::MessageContent::String("Hi".into()), name: None }],
        stop: Some(o::Stop::String("END".into())),
        tools: None, tool_choice: None, parallel_tool_calls: None, temperature: None, top_p: None,
        max_completion_tokens: None, max_tokens: None, n: None, modalities: None, audio: None,
        response_format: None, prediction: None, verbosity: None, logprobs: None, top_logprobs: None,
        logit_bias: None, frequency_penalty: None, presence_penalty: None, reasoning_effort: None,
        stream: None, stream_options: None, service_tier: None, store: None,
        prompt_cache_key: None, prompt_cache_retention: None, metadata: None, safety_identifier: None,
        user: None, seed: None, function_call: None, functions: None, web_search_options: None,
    };
    assert!(g::ChatRequest::from(&openai_req).generation_config.unwrap().stop_sequences.is_some());
}

#[test]
fn test_openai_to_gemini_model_info() {
    let o_m = o::ModelInfo { id: "gpt-4o".into(), created: 1, object: "model".into(), owned_by: "openai".into() };
    let g_m = g::ModelInfo::from(&o_m);
    assert_eq!(g_m.name, "models/gpt-4o");
    assert_eq!(g_m.display_name, "gpt-4o");
    assert!(!g_m.supported_generation_methods.is_empty());
}

#[test]
fn test_openai_to_gemini_model_list() {
    let o_resp = o::ModelList { object: "list".into(), data: vec![
        o::ModelInfo { id: "g1".into(), created: 1, object: "model".into(), owned_by: "o".into() },
        o::ModelInfo { id: "g2".into(), created: 2, object: "model".into(), owned_by: "o".into() },
    ]};
    let g_resp = g::ModelList::from(&o_resp);
    assert_eq!(g_resp.models.len(), 2);
    assert_eq!(g_resp.models[0].name, "models/g1");
    assert_eq!(g_resp.models[1].name, "models/g2");
    assert!(g_resp.next_page_token.is_none());
}

#[test]
fn test_openai_to_gemini_embed_request() {
    let o_req = o::EmbedRequest { input: o::EmbedInput::Text("Hi".into()), model: "t1".into(), encoding_format: None, dimensions: Some(512), user: None };
    let g_req = g::EmbedRequest::from(&o_req);
    match &g_req.content.parts[0] { g::Part::Text(t) => assert_eq!(t, "Hi"), _ => panic!("Expected Text") }
    assert_eq!(g_req.output_dimensionality, Some(512));
}

#[test]
fn test_openai_to_gemini_embed_batch_request() {
    let o_req = o::EmbedRequest {
        input: o::EmbedInput::Texts(vec!["A".into(), "B".into()]),
        model: "t1".into(),
        encoding_format: None,
        dimensions: Some(512),
        user: None,
    };
    let g_batch = g::BatchEmbedRequest::from(&o_req);
    assert_eq!(g_batch.requests.len(), 1);
    let g_req = &g_batch.requests[0];
    assert_eq!(g_req.model, "t1");
    assert_eq!(g_req.output_dimensionality, Some(512));
    assert_eq!(g_req.content.parts.len(), 2);
}

#[test]
fn test_openai_to_gemini_embed_request_multi_input() {
    let o_req = o::EmbedRequest { input: o::EmbedInput::Texts(vec!["A".into(), "B".into()]), model: "t1".into(), encoding_format: None, dimensions: None, user: None };
    let g_req = g::EmbedRequest::from(&o_req);
    assert_eq!(g_req.content.parts.len(), 2);
}

#[test]
fn test_openai_to_gemini_embed_data_conversion() {
    let o_data = o::EmbedData { object: "embedding".into(), embedding: vec![0.5, 0.6], index: 0 };
    let g_ce = g::ContentEmbedding::from(&o_data);
    assert_eq!(g_ce.values, vec![0.5, 0.6]);
}

#[test]
fn test_openai_to_gemini_embed_response() {
    let o_resp = o::EmbedResponse { object: "list".into(), data: vec![o::EmbedData { object: "embedding".into(), embedding: vec![0.1, 0.2], index: 0 }], model: "m".into(), usage: o::EmbedUsage { prompt_tokens: 1, total_tokens: 1 } };
    // 单次响应：取第一个 embedding
    assert_eq!(g::EmbedResponse::from(&o_resp).embedding.values, vec![0.1, 0.2]);
}

#[test]
fn test_openai_to_gemini_embed_batch_response() {
    // OpenAI 多 embedding → Gemini BatchEmbedResponse
    let o_resp = o::EmbedResponse {
        object: "list".into(),
        data: vec![
            o::EmbedData { object: "embedding".into(), embedding: vec![0.1, 0.2], index: 0 },
            o::EmbedData { object: "embedding".into(), embedding: vec![0.3, 0.4], index: 1 },
        ],
        model: "m".into(),
        usage: o::EmbedUsage { prompt_tokens: 2, total_tokens: 2 },
    };
    let g_batch = g::BatchEmbedResponse::from(&o_resp);
    assert_eq!(g_batch.embeddings.len(), 2);
    assert_eq!(g_batch.embeddings[0].values, vec![0.1, 0.2]);
    assert_eq!(g_batch.embeddings[1].values, vec![0.3, 0.4]);
}