//! Anthropic -> Gemini 转换

use crate::anthropic::prefix::{
    AnthropicChatRequest, AnthropicChatResponse, AnthropicMessage,
    AnthropicContentPart, AnthropicRole, AnthropicTool, AnthropicToolChoice,
    AnthropicStreamChunk, AnthropicStreamEvent, AnthropicContentDelta,
    AnthropicModelInfo, AnthropicModelList,
};

use super::types::{
    ChatRequest, ChatResponse, Content, Part, Role, Schema, Candidate, UsageMetadata,
    Tool, ToolConfig, FunctionDeclaration, FunctionCallingMode, FunctionCallingConfig,
    GenerationConfig, FunctionCall, FinishReason, StreamChunk, FunctionResponse, Blob,
    ModelInfo, ModelList,
};

// =============================================================================
// Request 转换: Anthropic -> Gemini
// =============================================================================

impl From<&AnthropicChatRequest> for ChatRequest {
    fn from(req: &AnthropicChatRequest) -> Self {
        let mut contents = Vec::new();
        let mut system_instruction = None;

        // 处理系统消息
        if let Some(sys) = &req.system {
            system_instruction = Some(Content {
                role: None,
                parts: vec![Part::Text(sys.clone())],
            });
        }

        // 处理消息
        for msg in &req.messages {
            contents.push(Content::from(msg));
        }

        // 转换工具定义
        let tools = req.tools.as_ref().map(|tools| {
            vec![Tool {
                function_declarations: Some(
                    tools.iter().map(FunctionDeclaration::from).collect()
                ),
                code_execution: None,
            }]
        });

        // 转换工具配置
        let tool_config = req.tool_choice.as_ref().map(|choice| {
            let (mode, allowed_function_names) = match choice {
                AnthropicToolChoice::Auto => (FunctionCallingMode::Auto, None),
                AnthropicToolChoice::Any => (FunctionCallingMode::Any, None),
                AnthropicToolChoice::None => (FunctionCallingMode::None, None),
                AnthropicToolChoice::Tool { name } => (FunctionCallingMode::Any, Some(vec![name.clone()])),
            };

            ToolConfig {
                function_calling_config: Some(FunctionCallingConfig {
                    mode: Some(mode),
                    allowed_function_names,
                }),
            }
        });

        // 转换生成配置
        let generation_config = Some(GenerationConfig {
            stop_sequences: req.stop_sequences.clone(),
            response_mime_type: None,
            response_schema: None,
            candidate_count: None,
            max_output_tokens: Some(req.max_tokens),
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            presence_penalty: None,
            frequency_penalty: None,
            response_logprobs: None,
            logprobs: None,
        });

        ChatRequest {
            contents,
            system_instruction,
            tools,
            tool_config,
            generation_config,
            safety_settings: None,
            cached_content: None,
        }
    }
}

impl From<&AnthropicTool> for FunctionDeclaration {
    fn from(tool: &AnthropicTool) -> Self {
        FunctionDeclaration {
            name: tool.name.clone(),
            description: tool.description.clone(),
            parameters: Some(Schema::from(&tool.input_schema)),
        }
    }
}

impl From<&AnthropicMessage> for Content {
    fn from(msg: &AnthropicMessage) -> Self {
        let mut parts = Vec::new();
        let role = Some(
            match &msg.role {
                AnthropicRole::System => Role::User,
                AnthropicRole::User => Role::User,
                AnthropicRole::Assistant => Role::Model,
                AnthropicRole::Tool => Role::User,
            }
        );

        for part in msg.content.to_parts().iter() {
            match part {
                AnthropicContentPart::Text { text } => {
                    parts.push(Part::Text(text.clone()));
                }
                AnthropicContentPart::Image { source } => {
                    parts.push(Part::InlineData(Blob {
                        mime_type: source.media_type.to_string(),
                        data: source.data.clone(),
                    }));
                }
                AnthropicContentPart::Document { source } => {
                    parts.push(Part::InlineData(Blob {
                        mime_type: source.media_type.to_string(),
                        data: source.data.clone(),
                    }));
                }
                AnthropicContentPart::ToolUse { id: _, name, input } => {
                    parts.push(Part::FunctionCall(FunctionCall {
                        name: name.clone(),
                        args: Some(input.clone()),
                    }));
                }
                AnthropicContentPart::ToolResult { tool_use_id, content, .. } => {
                    parts.push(Part::FunctionResponse(FunctionResponse {
                        name: tool_use_id.clone(),
                        response: serde_json::json!({ "result": content }),
                    }));
                }
                AnthropicContentPart::Thinking { thinking, .. } => {
                    parts.push(Part::Text(format!("[Thinking: {}]", thinking)));
                }
            }
        }

        Content { role, parts }
    }
}

// =============================================================================
// Response 转换: Anthropic -> Gemini
// =============================================================================

impl From<&AnthropicChatResponse> for ChatResponse {
    fn from(resp: &AnthropicChatResponse) -> Self {
        let mut parts = Vec::new();
        
        for content_part in &resp.content {
            match content_part {
                AnthropicContentPart::Text { text } => {
                    parts.push(Part::Text(text.clone()));
                }
                AnthropicContentPart::ToolUse { name, input, .. } => {
                    parts.push(Part::FunctionCall(FunctionCall {
                        name: name.clone(),
                        args: Some(input.clone()),
                    }));
                }
                AnthropicContentPart::Thinking { thinking, .. } => {
                    parts.push(Part::Text(format!("[Thinking: {}]", thinking)));
                }
                _ => {}
            }
        }

        // 如果没有内容，添加空文本
        if parts.is_empty() {
            parts.push(Part::Text(String::new()));
        }

        let finish_reason = resp.stop_reason.as_ref().map(|r| {
            match r.as_str() {
                "end_turn" | "stop_sequence" => FinishReason::Stop,
                "max_tokens" => FinishReason::MaxTokens,
                "tool_use" => FinishReason::Stop,
                _ => FinishReason::Other,
            }
        });

        let candidates = vec![Candidate {
            content: Content {
                role: Some(Role::Model),
                parts,
            },
            finish_reason,
            safety_ratings: None,
            citation_metadata: None,
            token_count: None,
            grounding_attributions: None,
            index: Some(0),
        }];

        let usage_metadata = Some(UsageMetadata {
            prompt_token_count: resp.usage.input_tokens,
            candidates_token_count: Some(resp.usage.output_tokens),
            total_token_count: resp.usage.input_tokens + resp.usage.output_tokens,
            cached_content_token_count: resp.usage.cache_read_input_tokens.map(|v| v as u32),
        });

        ChatResponse {
            candidates,
            prompt_feedback: None,
            usage_metadata,
            model_version: Some(resp.model.clone()),
        }
    }
}

// =============================================================================
// Stream 转换: Anthropic -> Gemini
// =============================================================================

impl From<&AnthropicStreamChunk> for Vec<StreamChunk> {
    fn from(chunk: &AnthropicStreamChunk) -> Self {
        let mut chunks = Vec::new();
        let model = chunk.model.clone();

        match &chunk.event {
            AnthropicStreamEvent::ContentBlockStart { content_block, .. } => {
                let mut parts = Vec::new();
                match content_block {
                    AnthropicContentPart::Text { text } => {
                        parts.push(Part::Text(text.clone()));
                    }
                    AnthropicContentPart::ToolUse { name, input, .. } => {
                        parts.push(Part::FunctionCall(FunctionCall {
                            name: name.clone(),
                            args: Some(input.clone()),
                        }));
                    }
                    _ => {}
                }

                if !parts.is_empty() {
                    chunks.push(StreamChunk {
                        candidates: vec![Candidate {
                            content: Content {
                                role: Some(Role::Model),
                                parts,
                            },
                            finish_reason: None,
                            safety_ratings: None,
                            citation_metadata: None,
                            token_count: None,
                            grounding_attributions: None,
                            index: Some(0),
                        }],
                        prompt_feedback: None,
                        usage_metadata: None,
                        model_version: Some(model.clone()),
                    });
                }
            }
            AnthropicStreamEvent::ContentBlockDelta { delta, .. } => {
                let mut parts = Vec::new();
                match delta {
                    AnthropicContentDelta::TextDelta { text } => {
                        parts.push(Part::Text(text.clone()));
                    }
                    AnthropicContentDelta::PartialJson { partial_json } => {
                        // 工具调用的参数增量 - 将其作为文本处理
                        if !partial_json.is_empty() {
                            parts.push(Part::Text(partial_json.clone()));
                        }
                    }
                }

                if !parts.is_empty() {
                    chunks.push(StreamChunk {
                        candidates: vec![Candidate {
                            content: Content {
                                role: Some(Role::Model),
                                parts,
                            },
                            finish_reason: None,
                            safety_ratings: None,
                            citation_metadata: None,
                            token_count: None,
                            grounding_attributions: None,
                            index: Some(0),
                        }],
                        prompt_feedback: None,
                        usage_metadata: None,
                        model_version: Some(model.clone()),
                    });
                }
            }
            AnthropicStreamEvent::MessageDelta { stop_reason, .. } |
            AnthropicStreamEvent::MessageStop { stop_reason } => {
                let finish_reason = stop_reason.as_ref().map(|r| {
                    match r.as_str() {
                        "end_turn" | "stop_sequence" => FinishReason::Stop,
                        "max_tokens" => FinishReason::MaxTokens,
                        "tool_use" => FinishReason::Stop,
                        _ => FinishReason::Other,
                    }
                });

                chunks.push(StreamChunk {
                    candidates: vec![Candidate {
                        content: Content {
                            role: Some(Role::Model),
                            parts: vec![Part::Text(String::new())],
                        },
                        finish_reason,
                        safety_ratings: None,
                        citation_metadata: None,
                        token_count: None,
                        grounding_attributions: None,
                        index: Some(0),
                    }],
                    prompt_feedback: None,
                    usage_metadata: None,
                    model_version: Some(model.clone()),
                });
            }
            _ => {}
        }

        // 如果没有任何chunks，返回空vec
        chunks
    }
}

// =============================================================================
// 模型列表/详情转换: Anthropic → Gemini
// =============================================================================

impl From<&AnthropicModelInfo> for ModelInfo {
    fn from(m: &AnthropicModelInfo) -> Self {
        ModelInfo {
            name: format!("models/{}", m.id),
            version: String::new(),
            display_name: m.display_name.clone(),
            description: String::new(),
            input_token_limit: 0,
            output_token_limit: 0,
            supported_generation_methods: vec!["generateContent".into()],
            base_model_id: None,
            temperature: None,
            top_p: None,
            top_k: None,
        }
    }
}

impl From<&AnthropicModelList> for ModelList {
    fn from(resp: &AnthropicModelList) -> Self {
        ModelList {
            models: resp.data.iter().map(|m| ModelInfo::from(m)).collect(),
            next_page_token: None,
        }
    }
}