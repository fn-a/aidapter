//! Gemini -> Anthropic 转换

use crate::gemini::prefix::{
    GeminiChatRequest, GeminiChatResponse, GeminiPart, GeminiRole, GeminiContent,
    GeminiToolConfig, GeminiFunctionDeclaration, GeminiFunctionCallingMode,
    GeminiStreamChunk, GeminiModelInfo, GeminiModelList,
};

use super::types::{
    ChatRequest, ChatResponse, Message, Content, Role, ContentPart, Usage,
    StreamEvent, StreamChunk, ContentDelta, MessageDelta, Tool, ToolChoice,
    MediaType, Source, SourceType, ModelInfo, ModelList,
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
// Request 转换: Gemini -> Anthropic
// =============================================================================

impl From<&GeminiChatRequest> for ChatRequest {
    fn from(req: &GeminiChatRequest) -> Self {
        let mut messages = Vec::new();
        let mut system = None;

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
                system = Some(text);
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
        let (temperature, top_p, top_k, stop_sequences, max_tokens) =
            if let Some(config) = &req.generation_config {
                (
                    config.temperature,
                    config.top_p,
                    config.top_k,
                    config.stop_sequences.clone(),
                    config.max_output_tokens.unwrap_or(4096),
                )
            } else {
                (None, None, None, None, 4096)
            };

        ChatRequest {
            model: "unknown".to_string(), // Gemini 请求中没有 model 字段，使用默认值
            messages,
            max_tokens,
            system,
            temperature,
            top_p,
            top_k,
            stop_sequences,
            stream: None,
            tools,
            tool_choice,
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
            GeminiRole::User => Role::User,
            GeminiRole::Model => Role::Assistant,
        }).unwrap_or(Role::User);

        let mut content_parts = Vec::new();
        let mut call_index = 0u32;

        for part in &content.parts {
            match part {
                GeminiPart::Text(text) => {
                    content_parts.push(ContentPart::Text { text: text.clone() });
                }
                GeminiPart::FunctionCall(call) => {
                    let tool_use_id = format!("toolu_{}_{}", call.name, call_index);
                    call_index += 1;
                    content_parts.push(ContentPart::ToolUse {
                        id: tool_use_id,
                        name: call.name.clone(),
                        input: call.args.clone().unwrap_or(serde_json::Value::Null),
                    });
                }
                GeminiPart::FunctionResponse(resp) => {
                    content_parts.push(ContentPart::ToolResult {
                        tool_use_id: resp.name.clone(),
                        content: serde_json::to_string(&resp.response).unwrap_or_default(),
                        is_error: None,
                    });
                }
                GeminiPart::InlineData(blob) => {
                    // 将内联数据转换为图像
                    let media_type = match blob.mime_type.as_str() {
                        "image/jpeg" => MediaType::JPEG,
                        "image/png" => MediaType::PNG,
                        "image/gif" => MediaType::GIF,
                        "image/webp" => MediaType::WEBP,
                        "application/pdf" => MediaType::PDF,
                        _ => MediaType::JPEG, // 默认为JPEG
                    };
                    content_parts.push(ContentPart::Image {
                        source: Source {
                            data: blob.data.clone(),
                            media_type,
                            r#type: SourceType::BASE64,
                        },
                    });
                }
                _ => {}
            }
        }

        // 如果没有内容，添加空文本
        let content = if content_parts.is_empty() {
            Content::Text(String::new())
        } else if content_parts.len() == 1 {
            if let ContentPart::Text { text } = &content_parts[0] {
                Content::Text(text.clone())
            } else {
                Content::Parts(content_parts)
            }
        } else {
            Content::Parts(content_parts)
        };

        Message { role, content }
    }
}

// =============================================================================
// Tool 转换: Gemini -> Anthropic
// =============================================================================

impl From<&GeminiFunctionDeclaration> for Tool {
    fn from(decl: &GeminiFunctionDeclaration) -> Self {
        let input_schema = decl.parameters.as_ref()
            .map(|s| serde_json::Value::from(s))
            .unwrap_or(serde_json::json!({}));

        Tool {
            name: decl.name.clone(),
            description: decl.description.clone(),
            input_schema,
        }
    }
}

impl From<&GeminiToolConfig> for ToolChoice {
    fn from(config: &GeminiToolConfig) -> Self {
        if let Some(fc_config) = &config.function_calling_config {
            if let Some(mode) = &fc_config.mode {
                match mode {
                    GeminiFunctionCallingMode::None => ToolChoice::None,
                    GeminiFunctionCallingMode::Auto => ToolChoice::Auto,
                    GeminiFunctionCallingMode::Any => {
                        if let Some(names) = &fc_config.allowed_function_names {
                            if names.len() == 1 {
                                ToolChoice::Tool { name: names[0].clone() }
                            } else {
                                ToolChoice::Any
                            }
                        } else {
                            ToolChoice::Any
                        }
                    }
                    _ => ToolChoice::Auto,
                }
            } else {
                ToolChoice::Auto
            }
        } else {
            ToolChoice::Auto
        }
    }
}

// =============================================================================
// Response 转换: Gemini -> Anthropic
// =============================================================================

impl From<&GeminiChatResponse> for ChatResponse {
    fn from(resp: &GeminiChatResponse) -> Self {
        let mut content_parts = Vec::new();

        // 处理第一个候选响应
        if let Some(candidate) = resp.candidates.first() {
            let mut call_index = 0u32;
            for part in &candidate.content.parts {
                match part {
                    GeminiPart::Text(text) => {
                        content_parts.push(ContentPart::Text {
                            text: text.clone(),
                        });
                    }
                    GeminiPart::FunctionCall(call) => {
                        let tool_use_id = format!("toolu_{}_{}", call.name, call_index);
                        call_index += 1;
                        
                        content_parts.push(ContentPart::ToolUse {
                            id: tool_use_id,
                            name: call.name.clone(),
                            input: call.args.clone().unwrap_or(serde_json::Value::Null),
                        });
                    }
                    _ => {}
                }
            }
        }

        // 如果没有内容，添加空文本
        if content_parts.is_empty() {
            content_parts.push(ContentPart::Text {
                text: String::new(),
            });
        }

        let usage = resp.usage_metadata.as_ref()
            .map(|u| Usage {
                input_tokens: u.prompt_token_count,
                cache_read_input_tokens: u.cached_content_token_count.map(|c| c as u64),
                cache_creation_input_tokens: None,
                output_tokens: u.candidates_token_count.unwrap_or(0),
            })
            .unwrap_or(Usage {
                input_tokens: 0,
                cache_read_input_tokens: None,
                cache_creation_input_tokens: None,
                output_tokens: 0,
            });

        let stop_reason = resp.candidates.first()
            .and_then(|c| c.finish_reason.as_ref())
            .map(|r| r.to_string());

        ChatResponse {
            id: format!("msg_gemini_{}", chrono::Utc::now().timestamp_millis()),
            r#type: "message".to_string(),
            role: Role::Assistant,
            content: content_parts,
            model: resp.model_version.clone().unwrap_or_else(|| "gemini".to_string()),
            stop_reason,
            stop_sequence: None,
            usage,
        }
    }
}

// =============================================================================
// Stream 转换: Gemini -> Anthropic
// =============================================================================

impl From<&GeminiStreamChunk> for Vec<StreamChunk> {
    fn from(chunk: &GeminiStreamChunk) -> Self {
        let mut chunks = Vec::new();
        let model = chunk.model_version.clone().unwrap_or_else(|| "gemini".to_string());
        let chunk_id = format!("msg_gemini_{}", chrono::Utc::now().timestamp_millis());

        // 处理第一个候选响应
        if let Some(candidate) = chunk.candidates.first() {
            let mut block_index = 0u32;
            let mut call_index = 0u32;

            for part in &candidate.content.parts {
                match part {
                    GeminiPart::Text(text) => {
                        // 发送 content_block_start
                        chunks.push(StreamChunk {
                            id: chunk_id.clone(),
                            model: model.clone(),
                            event: StreamEvent::ContentBlockStart {
                                index: block_index,
                                content_block: ContentPart::Text {
                                    text: String::new(),
                                },
                            },
                        });

                        // 发送文本增量
                        if !text.is_empty() {
                            chunks.push(StreamChunk {
                                id: chunk_id.clone(),
                                model: model.clone(),
                                event: StreamEvent::ContentBlockDelta {
                                    index: block_index,
                                    delta: ContentDelta::TextDelta {
                                        text: text.clone(),
                                    },
                                },
                            });
                        }

                        // 发送 content_block_stop
                        chunks.push(StreamChunk {
                            id: chunk_id.clone(),
                            model: model.clone(),
                            event: StreamEvent::ContentBlockStop {
                                index: block_index,
                            },
                        });

                        block_index += 1;
                    }
                    GeminiPart::FunctionCall(call) => {
                        let tool_use_id = format!("toolu_{}_{}", call.name, call_index);
                        call_index += 1;
                        
                        // 发送工具调用开始
                        chunks.push(StreamChunk {
                            id: chunk_id.clone(),
                            model: model.clone(),
                            event: StreamEvent::ContentBlockStart {
                                index: block_index,
                                content_block: ContentPart::ToolUse {
                                    id: tool_use_id,
                                    name: call.name.clone(),
                                    input: serde_json::Value::Object(serde_json::Map::new()),
                                },
                            },
                        });

                        // 发送参数增量
                        if let Some(args) = &call.args {
                            let args_str = serde_json::to_string(args).unwrap_or_else(|_| "{}".to_string());
                            chunks.push(StreamChunk {
                                id: chunk_id.clone(),
                                model: model.clone(),
                                event: StreamEvent::ContentBlockDelta {
                                    index: block_index,
                                    delta: ContentDelta::PartialJson {
                                        partial_json: args_str,
                                    },
                                },
                            });
                        }

                        // 发送 content_block_stop
                        chunks.push(StreamChunk {
                            id: chunk_id.clone(),
                            model: model.clone(),
                            event: StreamEvent::ContentBlockStop {
                                index: block_index,
                            },
                        });

                        block_index += 1;
                    }
                    _ => {}
                }
            }

            // 发送消息结束事件
            let stop_reason = candidate.finish_reason.as_ref().map(|r| r.to_string());
            
            if stop_reason.is_some() {
                chunks.push(StreamChunk {
                    id: chunk_id.clone(),
                    model: model.clone(),
                    event: StreamEvent::MessageDelta {
                        delta: MessageDelta {
                            stop_reason: stop_reason.clone(),
                            stop_sequence: None,
                        },
                        stop_reason: stop_reason.clone(),
                    },
                });

                chunks.push(StreamChunk {
                    id: chunk_id.clone(),
                    model: model.clone(),
                    event: StreamEvent::MessageStop {
                        stop_reason,
                    },
                });
            }
        }

        chunks
    }
}

// =============================================================================
// 模型列表/详情转换: Gemini → Anthropic
// =============================================================================

impl From<&GeminiModelInfo> for ModelInfo {
    fn from(m: &GeminiModelInfo) -> Self {
        let id = m.name.rsplit('/').next().unwrap_or(&m.name).to_string();
        ModelInfo {
            id,
            model_type: "model".into(),
            display_name: m.display_name.clone(),
            created_at: String::new(), // Gemini 无创建时间
            capabilities: None,
        }
    }
}

impl From<&GeminiModelList> for ModelList {
    fn from(resp: &GeminiModelList) -> Self {
        ModelList {
            data: resp.models.iter().map(|m| ModelInfo::from(m)).collect(),
            has_more: resp.next_page_token.is_some(),
            first_id: None,
            last_id: None,
        }
    }
}