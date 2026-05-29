//! Gemini -> OpenAI 转换

use chrono::Utc;

use crate::gemini::prefix::{
    GeminiChatRequest, GeminiChatResponse, GeminiPart, GeminiRole, GeminiContent,
    GeminiToolConfig, GeminiFunctionDeclaration, GeminiFunctionCallingMode,
    GeminiStreamChunk, GeminiModelInfo, GeminiModelList,
    GeminiContentEmbedding, GeminiEmbedRequest, GeminiEmbedResponse,
    GeminiBatchEmbedRequest, GeminiBatchEmbedResponse,
};

use super::types::{
    ChatRequest, ChatResponse, Usage, Message, MessageContent, Role, Choice,
    StreamChunk, StreamChoice, StreamDelta, Tool, ToolChoice, ToolCall, 
    Function, FunctionName, FunctionCall, ContentPart, PartImageUrl, Stop,
    ModelInfo, ModelList, EmbedData, EmbedInput, EmbedUsage,
    EmbedRequest, EmbedResponse,
};

// =============================================================================
// Role 转换
// =============================================================================

impl From<GeminiRole> for Role {
    fn from(role: GeminiRole) -> Self {
        match role {
            GeminiRole::User => Role::User,
            GeminiRole::Model => Role::Assistant,
        }
    }
}

// =============================================================================
// Request 转换: Gemini -> OpenAI
// =============================================================================

impl From<&GeminiChatRequest> for ChatRequest {
    fn from(req: &GeminiChatRequest) -> Self {
        let mut messages = Vec::new();

        // 处理系统指令
        if let Some(sys_instruction) = &req.system_instruction {
            let text = sys_instruction.parts.iter()
                .filter_map(|p| match p {
                    GeminiPart::Text(t) => Some(t.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");
            
            if !text.is_empty() {
                messages.push(Message::System {
                    content: MessageContent::String(text),
                    name: None,
                });
            }
        }

        // 处理消息
        for content in &req.contents {
            messages.push(Message::from(content));
        }

        // 转换工具定义
        let tools = req.tools.as_ref().and_then(|tools| {
            let tool_list: Vec<Tool> = tools.iter()
                .flat_map(|t| {
                    t.function_declarations.as_ref()
                        .map(|decls| decls.iter().map(Tool::from).collect::<Vec<_>>())
                        .unwrap_or_default()
                })
                .collect();
            if tool_list.is_empty() { None } else { Some(tool_list) }
        });

        // 转换工具配置
        let tool_choice = req.tool_config.as_ref().map(ToolChoice::from);

        // 转换生成配置
        let (temperature, top_p, max_tokens, stop, n, logprobs, top_logprobs, presence_penalty, frequency_penalty) =
            if let Some(config) = &req.generation_config {
                (
                    config.temperature,
                    config.top_p,
                    config.max_output_tokens,
                    config.stop_sequences.as_ref().map(|s| {
                        if s.len() == 1 {
                            Stop::String(s[0].clone())
                        } else {
                            Stop::Array(s.clone())
                        }
                    }),
                    config.candidate_count,
                    config.response_logprobs,
                    config.logprobs.map(|v| v as u8),
                    config.presence_penalty,
                    config.frequency_penalty,
                )
            } else {
                (None, None, None, None, None, None, None, None, None)
            };

        ChatRequest {
            model: "unknown".to_string(), // Gemini 请求中没有 model 字段，使用默认值
            messages,
            tools,
            tool_choice,
            parallel_tool_calls: None,
            temperature,
            top_p,
            max_completion_tokens: max_tokens,
            max_tokens: None,
            n,
            modalities: None,
            audio: None,
            response_format: None,
            prediction: None,
            verbosity: None,
            stop,
            logprobs,
            top_logprobs,
            logit_bias: None,
            frequency_penalty,
            presence_penalty,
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
        }
    }
}

impl From<(&GeminiChatRequest, String)> for ChatRequest {
    fn from((req, model): (&GeminiChatRequest, String)) -> Self {
        let mut req = Self::from(req);
        req.model = model;
        req
    }
}

impl From<&GeminiContent> for Message {
    fn from(content: &GeminiContent) -> Self {
        let role = content.role.as_ref().map(|r| match r {
            GeminiRole::User => "user",
            GeminiRole::Model => "assistant",
        }).unwrap_or("user");

        let mut texts = Vec::new();
        let mut tool_calls = Vec::new();
        let mut content_parts = Vec::new();
        // 收集 FunctionResponse，避免直接返回导致丢弃其他 parts
        let mut refer_resp: Option<(String, String)> = None;
        // 确定性 ID 计数器，代替时间戳
        let mut call_index: u32 = 0;

        for part in &content.parts {
            match part {
                GeminiPart::Text(text) => {
                    texts.push(text.clone());
                    content_parts.push(ContentPart::Text { text: text.clone() });
                }
                GeminiPart::FunctionCall(call) => {
                    let args = call.args.as_ref()
                        .map(|a| serde_json::to_string(a).unwrap_or_else(|_| "{}".to_string()))
                        .unwrap_or_else(|| "{}".to_string());
                    
                    let tool_call_id = format!("call_{}_{}", call.name, call_index);
                    call_index += 1;
                    
                    tool_calls.push(ToolCall::Function {
                        id: tool_call_id,
                        function: FunctionCall {
                            name: call.name.clone(),
                            arguments: args,
                        },
                    });
                }
                GeminiPart::FunctionResponse(resp) => {
                    // 收集函数响应，循环结束后统一处理（避免直接返回导致其他 parts 丢失）
                    refer_resp = Some((
                        resp.name.clone(),
                        serde_json::to_string(&resp.response).unwrap_or_default(),
                    ));
                }
                GeminiPart::InlineData(blob) => {
                    content_parts.push(ContentPart::ImageUrl {
                        image_url: PartImageUrl {
                            url: format!("data:{};base64,{}", blob.mime_type, blob.data),
                            detail: None,
                        },
                    });
                }
                _ => {}
            }
        }

        // FunctionResponse → Tool 消息，在循环完成后处理
        if let Some((tool_name, tool_content)) = refer_resp {
            Message::Tool {
                content: MessageContent::String(tool_content),
                tool_call_id: tool_name,
            }
        } else {
            match role {
                "assistant" => {
                    let content = if texts.is_empty() {
                        None
                    } else {
                        Some(MessageContent::String(texts.join("\n")))
                    };
                    
                    Message::Assistant {
                        content,
                        tool_calls: if tool_calls.is_empty() { None } else { Some(tool_calls) },
                        audio: None,
                        function_call: None,
                        name: None,
                        refusal: None,
                    }
                }
                _ => {
                    let content = if content_parts.len() == 1 {
                        if let ContentPart::Text { text } = &content_parts[0] {
                            MessageContent::String(text.clone())
                        } else {
                            MessageContent::Array(content_parts)
                        }
                    } else if content_parts.is_empty() {
                        MessageContent::String(String::new())
                    } else {
                        MessageContent::Array(content_parts)
                    };
                    
                    Message::User {
                        content,
                        name: None,
                    }
                }
            }
        }
    }
}

// =============================================================================
// Tool 转换: Gemini -> OpenAI
// =============================================================================

impl From<&GeminiFunctionDeclaration> for Tool {
    fn from(decl: &GeminiFunctionDeclaration) -> Self {
        let parameters = decl.parameters.as_ref()
            .map(|s| serde_json::Value::from(s))
            .unwrap_or(serde_json::json!({}));

        Tool {
            r#type: "function".to_string(),
            function: Function {
                name: decl.name.clone(),
                description: decl.description.clone(),
                parameters,
            },
        }
    }
}

impl From<&GeminiToolConfig> for ToolChoice {
    fn from(config: &GeminiToolConfig) -> Self {
        if let Some(fc_config) = &config.function_calling_config {
            if let Some(mode) = &fc_config.mode {
                match mode {
                    GeminiFunctionCallingMode::None => ToolChoice::String("none".to_string()),
                    GeminiFunctionCallingMode::Auto => ToolChoice::String("auto".to_string()),
                    GeminiFunctionCallingMode::Any => {
                        if let Some(names) = &fc_config.allowed_function_names {
                            if names.len() == 1 {
                                ToolChoice::Object {
                                    r#type: "function".to_string(),
                                    function: FunctionName::Named { name: names[0].clone() },
                                }
                            } else {
                                ToolChoice::String("required".to_string())
                            }
                        } else {
                            ToolChoice::String("required".to_string())
                        }
                    }
                    _ => ToolChoice::String("auto".to_string()),
                }
            } else {
                ToolChoice::String("auto".to_string())
            }
        } else {
            ToolChoice::String("auto".to_string())
        }
    }
}

// =============================================================================
// Response 转换: Gemini -> OpenAI
// =============================================================================

impl From<&GeminiChatResponse> for ChatResponse {
    fn from(resp: &GeminiChatResponse) -> Self {
        let choices: Vec<Choice> = resp.candidates.iter().enumerate().map(|(i, candidate)| {
            let mut texts = Vec::new();
            let mut tool_calls = Vec::new();
            let mut call_index: u32 = 0;

            for part in &candidate.content.parts {
                match part {
                    GeminiPart::Text(text) => {
                        texts.push(text.clone());
                    }
                    GeminiPart::FunctionCall(call) => {
                        let args = call.args.as_ref()
                            .map(|a| serde_json::to_string(a).unwrap_or_else(|_| "{}".to_string()))
                            .unwrap_or_else(|| "{}".to_string());
                        
                        let tool_call_id = format!("call_{}_{}", call.name, call_index);
                        call_index += 1;
                        
                        tool_calls.push(ToolCall::Function {
                            id: tool_call_id,
                            function: FunctionCall {
                                name: call.name.clone(),
                                arguments: args,
                            },
                        });
                    }
                    _ => {}
                }
            }

            let content = if texts.is_empty() {
                None
            } else {
                Some(MessageContent::String(texts.join("\n")))
            };

            let tool_calls_option = if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls)
            };

            Choice {
                index: i as u32,
                message: Message::Assistant {
                    content,
                    tool_calls: tool_calls_option,
                    audio: None,
                    function_call: None,
                    name: None,
                    refusal: None,
                },
                finish_reason: candidate.finish_reason.as_ref().map(|r| r.to_string()),
            }
        }).collect();

        let usage = resp.usage_metadata.as_ref()
            .map(|u| Usage {
                prompt_tokens: u.prompt_token_count,
                completion_tokens: u.candidates_token_count.unwrap_or(0),
                total_tokens: u.total_token_count,
            })
            .unwrap_or(Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            });

        ChatResponse {
            id: format!("gemini-{}", Utc::now().timestamp_millis()),
            model: resp.model_version.clone().unwrap_or_else(|| "gemini".to_string()),
            choices,
            usage,
            created: Utc::now().timestamp(),
            system_fingerprint: None,
        }
    }
}

// =============================================================================
// Stream 转换: Gemini -> OpenAI
// =============================================================================

impl From<&GeminiStreamChunk> for Vec<StreamChunk> {
    fn from(chunk: &GeminiStreamChunk) -> Self {
        let mut chunks = Vec::new();
        let created = Utc::now().timestamp();
        let model = chunk.model_version.clone().unwrap_or_else(|| "gemini".to_string());
        let chunk_id = format!("gemini-stream-{}", Utc::now().timestamp_millis());

        for (i, candidate) in chunk.candidates.iter().enumerate() {
            let mut delta_content = None;
            let mut delta_tool_calls = Vec::new();
            let mut call_index: u32 = 0;

            for part in &candidate.content.parts {
                match part {
                    GeminiPart::Text(text) => {
                        delta_content = Some(text.clone());
                    }
                    GeminiPart::FunctionCall(call) => {
                        let args = call.args.as_ref()
                            .map(|a| serde_json::to_string(a).unwrap_or_else(|_| "{}".to_string()))
                            .unwrap_or_else(|| "{}".to_string());
                        
                        let tool_call_id = format!("call_{}_{}", call.name, call_index);
                        call_index += 1;
                        
                        delta_tool_calls.push(ToolCall::Function {
                            id: tool_call_id,
                            function: FunctionCall {
                                name: call.name.clone(),
                                arguments: args,
                            },
                        });
                    }
                    _ => {}
                }
            }

            let finish_reason = candidate.finish_reason.as_ref().map(|r| r.to_string());
            
            // 确定role - 只在第一个chunk设置role
            let role = if i == 0 && (delta_content.is_some() || !delta_tool_calls.is_empty()) {
                Some(Role::Assistant)
            } else {
                None
            };

            chunks.push(StreamChunk {
                id: chunk_id.clone(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: model.clone(),
                choices: vec![StreamChoice {
                    index: i as u32,
                    delta: StreamDelta {
                        role,
                        content: delta_content,
                        tool_calls: if delta_tool_calls.is_empty() { None } else { Some(delta_tool_calls) },
                    },
                    finish_reason,
                }],
            });
        }

        chunks
    }
}

// =============================================================================
// 模型列表/详情转换: Gemini → OpenAI
// =============================================================================

impl From<&GeminiModelInfo> for ModelInfo {
    fn from(m: &GeminiModelInfo) -> Self {
        // Gemini name 形如 "models/gemini-2.0-flash"，提取纯 ID
        let id = m.name.rsplit('/').next().unwrap_or(&m.name).to_string();
        ModelInfo {
            id,
            created: 0,
            object: "model".into(),
            owned_by: "google".into(),
        }
    }
}

impl From<&GeminiModelList> for ModelList {
    fn from(resp: &GeminiModelList) -> Self {
        ModelList {
            object: "list".into(),
            data: resp.models.iter().map(|m| ModelInfo::from(m)).collect(),
        }
    }
}

// =============================================================================
// Embed 转换: Gemini → OpenAI
// =============================================================================

impl From<&GeminiEmbedRequest> for EmbedRequest {
    fn from(req: &GeminiEmbedRequest) -> Self {
        // 从 Gemini Content 提取文本作为 OpenAI input
        let text: Vec<String> = req.content.parts.iter()
            .filter_map(|p| match p {
                GeminiPart::Text(t) => Some(t.clone()),
                _ => None,
            })
            .collect();
        let input = match text.len() {
            0 => EmbedInput::Text(String::new()),
            1 => EmbedInput::Text(text.into_iter().next().unwrap()),
            _ => EmbedInput::Texts(text),
        };
        EmbedRequest {
            input,
            model: req.model.clone(),
            encoding_format: None,
            dimensions: req.output_dimensionality.map(|d| d as usize),
            user: None,
        }
    }
}

impl From<&GeminiBatchEmbedRequest> for EmbedRequest {
    fn from(req: &GeminiBatchEmbedRequest) -> Self {
        req.requests.first().map(|r| EmbedRequest::from(r))
            .unwrap_or(EmbedRequest {
                input: EmbedInput::Text(String::new()),
                model: String::new(),
                encoding_format: None,
                dimensions: None,
                user: None,
            })
    }
}

impl From<&GeminiContentEmbedding> for EmbedData {
    fn from(d: &GeminiContentEmbedding) -> Self {
        EmbedData {
            object: "embedding".into(),
            index: 0,
            embedding: d.values.clone(),
        }
    }
}

impl From<&GeminiBatchEmbedResponse> for EmbedResponse {
    fn from(resp: &GeminiBatchEmbedResponse) -> Self {
        EmbedResponse {
            object: "list".into(),
            data: resp.embeddings.iter().map(|d| EmbedData::from(d)).collect(),
            model: String::new(),
            usage: EmbedUsage { prompt_tokens: 0, total_tokens: 0 },
        }
    }
}

impl From<&GeminiEmbedResponse> for EmbedResponse {
    fn from(resp: &GeminiEmbedResponse) -> Self {
        EmbedResponse {
            object: "list".into(),
            data: vec![EmbedData::from(&resp.embedding)],
            model: String::new(),
            usage: EmbedUsage { prompt_tokens: 0, total_tokens: 0 },
        }
    }
}