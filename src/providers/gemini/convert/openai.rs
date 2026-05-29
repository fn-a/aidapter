//! OpenAI -> Gemini 转换

use crate::openai::prefix::{
    OpenAIChatRequest, OpenAIChatResponse, OpenAITool, OpenAIToolChoice, OpenAIMessage,
    OpenAIMessageContent, OpenAIStop, OpenAIFunctionName, OpenAIContentPart, OpenAIToolCall, 
    OpenAIStreamChunk, OpenAIInputAudioFormat, OpenAIModelInfo, OpenAIModelList,
    OpenAIEmbedRequest, OpenAIEmbedResponse, OpenAIEmbedInput, OpenAIEmbedData,
};

use super::types::{
    ChatRequest, ChatResponse, Content, Part, Role, Candidate, UsageMetadata, Schema,
    FunctionDeclaration, FunctionCallingMode, FunctionCallingConfig, GenerationConfig,
    Tool, ToolConfig, FunctionCall, FinishReason, StreamChunk, FunctionResponse, Blob,
    FileData, ModelInfo, ModelList, EmbedRequest, EmbedResponse, ContentEmbedding,
    BatchEmbedRequest, BatchEmbedResponse,
};

// =============================================================================
// Request 转换: OpenAI -> Gemini
// =============================================================================

impl From<&OpenAIChatRequest> for ChatRequest {
    fn from(req: &OpenAIChatRequest) -> Self {
        let mut contents = Vec::new();
        let mut system_instruction = None;

        // 处理消息
        for msg in &req.messages {
            match msg {
                OpenAIMessage::System { content, .. } |
                OpenAIMessage::Developer { content, .. } => {
                    // System messages become system_instruction
                    let text = match content {
                        OpenAIMessageContent::String(s) => s.clone(),
                        OpenAIMessageContent::Array(parts) => {
                            parts.iter()
                                .filter_map(|p| match p {
                                    OpenAIContentPart::Text { text } => Some(text.clone()),
                                    _ => None,
                                })
                                .collect::<Vec<_>>()
                                .join("\n")
                        }
                    };
                    system_instruction = Some(Content {
                        role: None,
                        parts: vec![Part::Text(text)],
                    });
                }
                _ => {
                    contents.push(Content::from(msg));
                }
            }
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
        let tool_config = req.tool_choice.as_ref().map(ToolConfig::from);

        // 转换生成配置
        let generation_config = Some(GenerationConfig {
            stop_sequences: req.stop.as_ref().map(|s| match s {
                OpenAIStop::String(s) => vec![s.clone()],
                OpenAIStop::Array(arr) => arr.clone(),
            }),
            response_mime_type: None,
            response_schema: None,
            candidate_count: req.n,
            max_output_tokens: req.max_completion_tokens.or(req.max_tokens),
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: None,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            response_logprobs: req.logprobs,
            logprobs: req.top_logprobs.map(|v| v as u32),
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

impl From<&OpenAIMessage> for Content {
    fn from(msg: &OpenAIMessage) -> Self {
    let mut parts = Vec::new();
    
    let role = match msg {
        OpenAIMessage::Developer { .. } |
        OpenAIMessage::System { .. } => None,
        OpenAIMessage::User { .. } => Some(Role::User),
        OpenAIMessage::Assistant { .. } => Some(Role::Model),
        OpenAIMessage::Tool { .. } => Some(Role::User),
        OpenAIMessage::Function { .. } => Some(Role::Model),
    };

    match msg {
        OpenAIMessage::Developer { content, .. } |
        OpenAIMessage::System { content, .. } |
        OpenAIMessage::User { content, .. } => {
            match content {
                OpenAIMessageContent::String(text) => {
                    parts.push(Part::Text(text.clone()));
                }
                OpenAIMessageContent::Array(content_parts) => {
                    for part in content_parts {
                        match part {
                            OpenAIContentPart::Text { text } => {
                                parts.push(Part::Text(text.clone()));
                            }
                            OpenAIContentPart::ImageUrl { image_url } => {
                                // Convert image URL to Gemini format
                                parts.push(Part::InlineData(Blob {
                                    mime_type: "image/jpeg".to_string(),
                                    data: image_url.url.clone(),
                                }));
                            }
                            OpenAIContentPart::InputAudio { input_audio } => {
                                parts.push(Part::InlineData(Blob {
                                    mime_type: format!("audio/{}", 
                                        match input_audio.format {
                                            OpenAIInputAudioFormat::Wav => "wav",
                                            OpenAIInputAudioFormat::Mp3 => "mp3",
                                        }
                                    ),
                                    data: input_audio.data.clone(),
                                }));
                            }
                            OpenAIContentPart::File { file } => {
                                if let Some(data) = &file.file_data {
                                    parts.push(Part::InlineData(Blob {
                                        mime_type: "application/octet-stream".to_string(),
                                        data: data.clone(),
                                    }));
                                } else if let Some(file_id) = &file.file_id {
                                    parts.push(Part::FileData(FileData {
                                        mime_type: None,
                                        file_uri: file_id.clone(),
                                    }));
                                }
                            }
                            OpenAIContentPart::Refusal { refusal } => {
                                parts.push(Part::Text(format!("[Refusal: {}]", refusal)));
                            }
                        }
                    }
                }
            }
        }
        OpenAIMessage::Assistant { content, tool_calls, .. } => {
            if let Some(content) = content {
                match content {
                    OpenAIMessageContent::String(text) => {
                        if !text.is_empty() {
                            parts.push(Part::Text(text.clone()));
                        }
                    }
                    OpenAIMessageContent::Array(content_parts) => {
                        for part in content_parts {
                            if let OpenAIContentPart::Text { text } = part {
                                parts.push(Part::Text(text.clone()));
                            }
                        }
                    }
                }
            }
            
            // 处理工具调用
            if let Some(calls) = tool_calls {
                for call in calls {
                    match call {
                        OpenAIToolCall::Function { function, .. } => {
                            let args: serde_json::Value = serde_json::from_str(&function.arguments)
                                .unwrap_or(serde_json::Value::Null);
                            
                            parts.push(Part::FunctionCall(FunctionCall {
                                name: function.name.clone(),
                                args: Some(args),
                            }));
                        }
                        _ => {}
                    }
                }
            }
        }
        OpenAIMessage::Tool { content, tool_call_id } => {
            let response_text = match content {
                OpenAIMessageContent::String(text) => text.clone(),
                _ => "".to_string(),
            };
            
            parts.push(Part::FunctionResponse(FunctionResponse {
                name: tool_call_id.clone(),
                response: serde_json::json!({ "result": response_text }),
            }));
        }
        OpenAIMessage::Function { content, name } => {
            let response_text = content.as_deref().unwrap_or("");
            parts.push(Part::FunctionResponse(FunctionResponse {
                name: name.clone(),
                response: serde_json::json!({ "result": response_text }),
            }));
        }
    }

        Content { role, parts }
    }
}

impl From<&OpenAITool> for FunctionDeclaration {
    fn from(tool: &OpenAITool) -> Self {
        FunctionDeclaration {
            name: tool.function.name.clone(),
            description: tool.function.description.clone(),
            parameters: Some(Schema::from(&tool.function.parameters)),
        }
    }
}

impl From<&OpenAIToolChoice> for ToolConfig {
    fn from(choice: &OpenAIToolChoice) -> Self {
    let mode = match choice {
        OpenAIToolChoice::String(s) => match s.as_str() {
            "none" => FunctionCallingMode::None,
            "auto" => FunctionCallingMode::Auto,
            "required" => FunctionCallingMode::Any,
            _ => FunctionCallingMode::Auto,
        },
        OpenAIToolChoice::Object { function, .. } => {
            match function {
                OpenAIFunctionName::None => FunctionCallingMode::None,
                OpenAIFunctionName::Auto => FunctionCallingMode::Auto,
                OpenAIFunctionName::Named { .. } => FunctionCallingMode::Any,
            }
        }
    };

    let allowed_function_names = match choice {
        OpenAIToolChoice::Object { function, .. } => {
            match function {
                OpenAIFunctionName::Named { name } => Some(vec![name.clone()]),
                _ => None,
            }
        }
        _ => None,
    };

        ToolConfig {
            function_calling_config: Some(FunctionCallingConfig {
                mode: Some(mode),
                allowed_function_names,
            }),
        }
    }
}

// =============================================================================
// Response 转换: OpenAI -> Gemini
// =============================================================================

impl From<&OpenAIChatResponse> for ChatResponse {
    fn from(resp: &OpenAIChatResponse) -> Self {
        let candidates: Vec<Candidate> = resp.choices.iter().map(|choice| {
            let mut parts = Vec::new();
            
            // 处理消息内容
            if let OpenAIMessage::Assistant { content, tool_calls, .. } = &choice.message {
                if let Some(content) = content {
                    match content {
                        OpenAIMessageContent::String(text) => {
                            if !text.is_empty() {
                                parts.push(Part::Text(text.clone()));
                            }
                        }
                        OpenAIMessageContent::Array(content_parts) => {
                            for part in content_parts {
                                if let OpenAIContentPart::Text { text } = part {
                                    parts.push(Part::Text(text.clone()));
                                }
                            }
                        }
                    }
                }
                
                // 处理工具调用
                if let Some(calls) = tool_calls {
                    for call in calls {
                        match call {
                            OpenAIToolCall::Function { function, .. } => {
                                let args: serde_json::Value = serde_json::from_str(&function.arguments)
                                    .unwrap_or(serde_json::Value::Null);
                                
                                parts.push(Part::FunctionCall(FunctionCall {
                                    name: function.name.clone(),
                                    args: Some(args),
                                }));
                            }
                            _ => {}
                        }
                    }
                }
            }

            // 如果没有内容，添加空文本
            if parts.is_empty() {
                parts.push(Part::Text(String::new()));
            }

            let finish_reason = choice.finish_reason.as_ref().map(|r| {
                match r.as_str() {
                    "stop" => FinishReason::Stop,
                    "length" => FinishReason::MaxTokens,
                    "content_filter" => FinishReason::Safety,
                    "tool_calls" | "function_call" => FinishReason::Stop,
                    _ => FinishReason::Other,
                }
            });

            Candidate {
                content: Content {
                    role: Some(Role::Model),
                    parts,
                },
                finish_reason,
                safety_ratings: None,
                citation_metadata: None,
                token_count: None,
                grounding_attributions: None,
                index: Some(choice.index),
            }
        }).collect();

        let usage_metadata = Some(UsageMetadata {
            prompt_token_count: resp.usage.prompt_tokens,
            candidates_token_count: Some(resp.usage.completion_tokens),
            total_token_count: resp.usage.total_tokens,
            cached_content_token_count: None,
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
// Stream 转换: OpenAI -> Gemini
// =============================================================================

impl From<&OpenAIStreamChunk> for Vec<StreamChunk> {
    fn from(chunk: &OpenAIStreamChunk) -> Self {
        let mut chunks = Vec::new();

        for choice in &chunk.choices {
            let mut parts = Vec::new();
            
            // 处理文本内容
            if let Some(content) = &choice.delta.content {
                if !content.is_empty() {
                    parts.push(Part::Text(content.clone()));
                }
            }
            
            // 处理工具调用
            if let Some(tool_calls) = &choice.delta.tool_calls {
                for call in tool_calls {
                    match call {
                        OpenAIToolCall::Function { function, .. } => {
                            let args: serde_json::Value = serde_json::from_str(&function.arguments)
                                .unwrap_or(serde_json::Value::Null);
                            
                            parts.push(Part::FunctionCall(FunctionCall {
                                name: function.name.clone(),
                                args: Some(args),
                            }));
                        }
                        _ => {}
                    }
                }
            }

            // 如果没有内容，跳过这个选择
            if parts.is_empty() && choice.finish_reason.is_none() {
                continue;
            }

            // 如果没有内容但有结束原因，添加空文本
            if parts.is_empty() {
                parts.push(Part::Text(String::new()));
            }

            let finish_reason = choice.finish_reason.as_ref().map(|r| {
                match r.as_str() {
                    "stop" => FinishReason::Stop,
                    "length" => FinishReason::MaxTokens,
                    "content_filter" => FinishReason::Safety,
                    "tool_calls" | "function_call" => FinishReason::Stop,
                    _ => FinishReason::Other,
                }
            });

            chunks.push(StreamChunk {
                candidates: vec![Candidate {
                    content: Content {
                        role: Some(Role::Model),
                        parts,
                    },
                    finish_reason,
                    safety_ratings: None,
                    citation_metadata: None,
                    token_count: None,
                    grounding_attributions: None,
                    index: Some(choice.index),
                }],
                prompt_feedback: None,
                usage_metadata: None,
                model_version: Some(chunk.model.clone()),
            });
        }

        // 如果没有任何chunks，返回一个空响应
        if chunks.is_empty() {
            chunks.push(StreamChunk {
                candidates: vec![Candidate {
                    content: Content {
                        role: Some(Role::Model),
                        parts: vec![Part::Text(String::new())],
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
                model_version: Some(chunk.model.clone()),
            });
        }

        chunks
    }
}

// =============================================================================
// 模型列表/详情转换: OpenAI → Gemini
// =============================================================================

impl From<&OpenAIModelInfo> for ModelInfo {
    fn from(m: &OpenAIModelInfo) -> Self {
        ModelInfo {
            name: format!("models/{}", m.id),
            version: String::new(),
            display_name: m.id.clone(),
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

impl From<&OpenAIModelList> for ModelList {
    fn from(resp: &OpenAIModelList) -> Self {
        ModelList {
            models: resp.data.iter().map(|m| ModelInfo::from(m)).collect(),
            next_page_token: None,
        }
    }
}

// =============================================================================
// Embed 转换: OpenAI → Gemini
// =============================================================================

impl From<&OpenAIEmbedRequest> for EmbedRequest {
    fn from(req: &OpenAIEmbedRequest) -> Self {
        // 将 OpenAI input 提取为文本放入 Gemini Content
        let texts: Vec<String> = match &req.input {
            OpenAIEmbedInput::Text(s) => vec![s.clone()],
            OpenAIEmbedInput::Texts(v) => v.clone(),
        };
        EmbedRequest {
            model: req.model.clone(),
            content: Content {
                role: None,
                parts: texts.into_iter().map(|t| Part::Text(t)).collect(),
            },
            task_type: None,
            title: None,
            output_dimensionality: req.dimensions.map(|d| d as u32),
        }
    }
}

impl From<&OpenAIEmbedRequest> for BatchEmbedRequest {
    fn from(req: &OpenAIEmbedRequest) -> Self {
        BatchEmbedRequest {
            requests: vec![EmbedRequest::from(req)],
        }
    }
}

impl From<&OpenAIEmbedData> for ContentEmbedding {
    fn from(d: &OpenAIEmbedData) -> Self {
        ContentEmbedding {
            values: d.embedding.clone(),
        }
    }
}

impl From<&OpenAIEmbedResponse> for BatchEmbedResponse {
    fn from(resp: &OpenAIEmbedResponse) -> Self {
        BatchEmbedResponse {
            embeddings: resp.data.iter().map(|d| ContentEmbedding::from(d)).collect(),
        }
    }
}

impl From<&OpenAIEmbedResponse> for EmbedResponse {
    fn from(resp: &OpenAIEmbedResponse) -> Self {
        // 向后兼容：取第一个，无数据时返回空向量
        let embedding = resp.data.first()
            .map(|d| ContentEmbedding::from(d))
            .unwrap_or(ContentEmbedding { values: vec![] });
        EmbedResponse { embedding }
    }
}