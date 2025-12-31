use chrono::Utc;

use crate::anthropic::prefix::{
    AnthropicChatRequest, AnthropicChatResponse, AnthropicMessage, AnthropicContent,
    AnthropicContentPart, AnthropicRole, AnthropicTool, AnthropicToolChoice,
    AnthropicStreamEvent, AnthropicStreamChunk, AnthropicContentDelta,
};

use super::types::{
    ChatRequest, ChatResponse, Usage, Message, Role, Stop,
    StreamChunk, StreamChoice, StreamDelta, PartImageUrl,
    Tool, ToolChoice, Function, FunctionName, Choice,
    MessageContent, ToolCall, FunctionCall, ContentPart,
};

impl From<&str> for Role {
    fn from(role: &str) -> Self {
        match role {
            "system" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            _ => Role::User, // 默认为user
        }
    }
}

impl From<AnthropicRole> for Role {
    fn from(role: AnthropicRole) -> Self {  
        match role {
            AnthropicRole::System => Role::System,
            AnthropicRole::User => Role::User,
            AnthropicRole::Assistant => Role::Assistant,
            AnthropicRole::Tool => Role::Tool,
        }
    }
}

impl From<&AnthropicChatRequest> for ChatRequest {
    fn from(req: &AnthropicChatRequest) -> Self {
        let mut messages = Vec::new();
        
        // 处理系统消息
        if let Some(sys) = &req.system {
            messages.push(Message::System {
                content: MessageContent::String(sys.clone()),
                name: None,
            });
        }
        
        // 处理普通消息
        for msg in &req.messages {
            messages.push(Message::from(msg));
        }

        // 转换工具定义
        let tools = req.tools.as_ref().map(|t| {
            t.iter().map(Tool::from).collect()
        });

        // 转换工具选择
        let tool_choice = req.tool_choice.as_ref().map(ToolChoice::from);

        ChatRequest {
            model: req.model.clone(),
            messages,
            temperature: req.temperature,
            top_p: req.top_p,
            max_tokens: Some(req.max_tokens),
            max_completion_tokens: None,
            stream: req.stream,
            stop: req.stop_sequences.clone().map(|seqs| {
                if seqs.len() == 1 {
                    Stop::String(seqs[0].clone())
                } else {
                    Stop::Array(seqs)
                }
            }),
            tools,
            tool_choice,
            parallel_tool_calls: None,
            n: None,
            modalities: None,
            audio: None,
            response_format: None,
            prediction: None,
            verbosity: None,
            logprobs: None,
            top_logprobs: None,
            logit_bias: None,
            frequency_penalty: None,
            presence_penalty: None,
            reasoning_effort: None,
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

impl From<&AnthropicTool> for Tool {
    fn from(tool: &AnthropicTool) -> Self {
        Tool {
            r#type: "function".to_string(),
            function: Function {
                name: tool.name.clone(),
                description: tool.description.clone(),
                parameters: tool.input_schema.clone(),
            },
        }
    }
}

impl From<&AnthropicToolChoice> for ToolChoice {
    fn from(choice: &AnthropicToolChoice) -> Self {
        match choice {
            AnthropicToolChoice::Auto => ToolChoice::String("auto".to_string()),
            AnthropicToolChoice::Any => ToolChoice::String("required".to_string()),
            AnthropicToolChoice::None => ToolChoice::String("none".to_string()),
            AnthropicToolChoice::Tool { name } => ToolChoice::Object {
                r#type: "function".to_string(),
                function: FunctionName::Named { name: name.clone() },
            },
        }
    }
}

impl From<&AnthropicMessage> for Message {
    fn from(msg: &AnthropicMessage) -> Self {
        match msg.role {
            AnthropicRole::System => {
                let content = match &msg.content {
                    AnthropicContent::Text(text) => MessageContent::String(text.clone()),
                    AnthropicContent::Parts(parts) => {
                        let texts: Vec<String> = parts.iter()
                            .filter_map(|part| {
                                match part {
                                    AnthropicContentPart::Text { text } => Some(text.clone()),
                                    _ => None,
                                }
                            })
                            .collect();
                        MessageContent::String(texts.join("\n"))
                    }
                };
                
                Message::System {
                    content,
                    name: None,
                }
            }
            AnthropicRole::User => {
                let content = match &msg.content {
                    AnthropicContent::Text(text) => MessageContent::String(text.clone()),
                    AnthropicContent::Parts(parts) => {
                        let mut content_parts = Vec::new();
                        
                        for part in parts {
                            match part {
                                AnthropicContentPart::Text { text } => {
                                    content_parts.push(ContentPart::Text { text: text.clone() });
                                }
                                AnthropicContentPart::Image { source } => {
                                    content_parts.push(ContentPart::ImageUrl {
                                        image_url: PartImageUrl {
                                            url: source.data.clone(),
                                            detail: None,
                                        }
                                    });
                                }
                                AnthropicContentPart::Document { source } => {
                                    content_parts.push(ContentPart::Text { 
                                        text: format!("[Document: {}]", source.media_type.to_string()) 
                                    });
                                }
                                AnthropicContentPart::ToolUse { .. } => {
                                    content_parts.push(ContentPart::Text { 
                                        text: "[Tool use not supported in user messages]".to_string() 
                                    });
                                }
                                AnthropicContentPart::ToolResult { .. } => {
                                    content_parts.push(ContentPart::Text { 
                                        text: "[Tool result not supported in user messages]".to_string() 
                                    });
                                }
                                AnthropicContentPart::Thinking { thinking, .. } => {
                                    content_parts.push(ContentPart::Text { 
                                        text: format!("[Thinking] {}", thinking) 
                                    });
                                }
                            }
                        }
                        
                        if content_parts.len() == 1 {
                            match &content_parts[0] {
                                ContentPart::Text { text } => MessageContent::String(text.clone()),
                                _ => MessageContent::Array(content_parts),
                            }
                        } else {
                            MessageContent::Array(content_parts)
                        }
                    }
                };
                
                Message::User {
                    content,
                    name: None,
                }
            }
            AnthropicRole::Assistant => {
                let mut texts = Vec::new();
                let mut calls = Vec::new();
                
                match &msg.content {
                    AnthropicContent::Text(text) => {
                        texts.push(text.clone());
                    }
                    AnthropicContent::Parts(parts) => {
                        for part in parts {
                            match part {
                                AnthropicContentPart::Text { text } => {
                                    texts.push(text.clone());
                                }
                                AnthropicContentPart::ToolUse { id, name, input } => {
                                    let args = serde_json::to_string(input)
                                        .unwrap_or_else(|_| "{}".to_string());
                                    
                                    calls.push(ToolCall::Function {
                                        id: id.clone(),
                                        function: FunctionCall {
                                            name: name.clone(),
                                            arguments: args,
                                        },
                                    });
                                }
                                AnthropicContentPart::ToolResult { .. } => {
                                    // Tool results shouldn't appear in assistant messages
                                }
                                AnthropicContentPart::Image { source } => {
                                    texts.push(format!("[Image: {}]", source.media_type.to_string()));
                                }
                                AnthropicContentPart::Document { source } => {
                                    texts.push(format!("[Document: {}]", source.media_type.to_string()));
                                }
                                AnthropicContentPart::Thinking { thinking, .. } => {
                                    texts.push(format!("[Thinking] {}", thinking));
                                }
                            }
                        }
                    }
                }
                
                let content = if texts.is_empty() { None } else { 
                    Some(MessageContent::String(texts.join("\n"))) 
                };
                let tool_calls = if calls.is_empty() { None } else { Some(calls) };
                
                Message::Assistant {
                    content,
                    tool_calls,
                    audio: None,
                    function_call: None,
                    name: None,
                    refusal: None,
                }
            }
            AnthropicRole::Tool => {
                // Anthropic的Tool角色消息应该从content中提取tool_use_id
                let mut tool_call_id = String::new();
                let mut content_text = String::new();
                
                match &msg.content {
                    AnthropicContent::Text(text) => {
                        content_text = text.clone();
                    }
                    AnthropicContent::Parts(parts) => {
                        for part in parts {
                            match part {
                                AnthropicContentPart::Text { text } => {
                                    content_text.push_str(text);
                                }
                                AnthropicContentPart::ToolResult { tool_use_id, content, .. } => {
                                    tool_call_id = tool_use_id.clone();
                                    content_text = content.clone();
                                }
                                _ => {}
                            }
                        }
                    }
                };
                
                // 如果没有找到tool_use_id，使用默认值
                if tool_call_id.is_empty() {
                    tool_call_id = "unknown_tool_call".to_string();
                }
                
                Message::Tool {
                    content: MessageContent::String(content_text),
                    tool_call_id,
                }
            }
        }
    }
}

impl From<&AnthropicChatResponse> for ChatResponse {
    fn from(resp: &AnthropicChatResponse) -> Self {
        let usage = Usage {
            prompt_tokens: resp.usage.input_tokens,
            completion_tokens: resp.usage.output_tokens,
            total_tokens: resp.usage.input_tokens + resp.usage.output_tokens,
        };

        // 转换Anthropic响应为OpenAI消息
        let mut texts = Vec::new();
        let mut tool_calls = Vec::new();
        
        for part in &resp.content {
            match part {
                AnthropicContentPart::Text { text } => {
                    texts.push(text.clone());
                }
                AnthropicContentPart::ToolUse { id, name, input } => {
                    let args = serde_json::to_string(input)
                        .unwrap_or_else(|_| "{}".to_string());
                    
                    tool_calls.push(ToolCall::Function {
                        id: id.clone(),
                        function: FunctionCall {
                            name: name.clone(),
                            arguments: args,
                        },
                    });
                }
                AnthropicContentPart::ToolResult { .. } => {
                    // Tool results are typically handled separately
                }
                AnthropicContentPart::Image { source } => {
                    texts.push(format!("[Image: {}]", source.media_type.to_string()));
                }
                AnthropicContentPart::Document { source } => {
                    texts.push(format!("[Document: {}]", source.media_type.to_string()));
                }
                AnthropicContentPart::Thinking { thinking, .. } => {
                    texts.push(format!("[Thinking] {}", thinking));
                }
            }
        }
        
        let content = if texts.is_empty() { None } else { 
            Some(MessageContent::String(texts.join("\n"))) 
        };
        let tool_calls_option = if tool_calls.is_empty() { None } else { Some(tool_calls) };

        ChatResponse {
            id: resp.id.clone(),
            model: resp.model.clone(),
            choices: vec![Choice {
                index: 0,
                message: Message::Assistant {
                    content,
                    tool_calls: tool_calls_option,
                    audio: None,
                    function_call: None,
                    name: None,
                    refusal: None,
                },
                finish_reason: resp.stop_reason.clone(),
            }],
            usage,
            created: Utc::now().timestamp(),
            system_fingerprint: None,
        }
    }
}

impl From<&AnthropicStreamChunk> for Vec<StreamChunk> {
    fn from(chunk: &AnthropicStreamChunk) -> Self {
        let mut chunks = Vec::new();
        let model = chunk.model.clone();
        let chunk_id = chunk.id.clone();
        let object = "chat.completion.chunk".to_string();
        let created = chrono::Utc::now().timestamp();

        match &chunk.event {
            AnthropicStreamEvent::MessageStart { message } => {
                chunks.push(StreamChunk {
                    id: chunk_id.clone(),
                    object: object.clone(),
                    created,
                    model: model.clone(),
                    choices: vec![StreamChoice {
                        index: 0,
                        delta: StreamDelta {
                            role: Some(message.role.clone().into()),
                            content: None,
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                });
            }
            AnthropicStreamEvent::ContentBlockStart { index, content_block } => {
                match content_block {
                    AnthropicContentPart::ToolUse { id, name, .. } => {
                        chunks.push(StreamChunk {
                            id: chunk_id.clone(),
                            object: object.clone(),
                            created,
                            model: model.clone(),
                            choices: vec![StreamChoice {
                                index: *index,
                                delta: StreamDelta {
                                    role: None,
                                    content: None,
                                    tool_calls: Some(vec![ToolCall::Function {
                                        id: id.clone(),
                                        function: FunctionCall {
                                            name: name.clone(),
                                            arguments: "".to_string(),
                                        },
                                    }]),
                                },
                                finish_reason: None,
                            }],
                        });
                    }
                    _ => {
                        chunks.push(StreamChunk {
                            id: chunk_id.clone(),
                            object: object.clone(),
                            created,
                            model: model.clone(),
                            choices: vec![StreamChoice {
                                index: *index,
                                delta: StreamDelta {
                                    role: None,
                                    content: None,
                                    tool_calls: None,
                                },
                                finish_reason: None,
                            }],
                        });
                    }
                }
            }
            AnthropicStreamEvent::ContentBlockDelta { index, delta } => {
                match delta {
                    AnthropicContentDelta::TextDelta { text } => {
                        if !text.is_empty() {
                            chunks.push(StreamChunk {
                                id: chunk_id.clone(),
                                object: object.clone(),
                                created,
                                model: model.clone(),
                                choices: vec![StreamChoice {
                                    index: *index,
                                    delta: StreamDelta {
                                        role: None,
                                        content: Some(text.clone()),
                                        tool_calls: None,
                                    },
                                    finish_reason: None,
                                }],
                            });
                        }
                    }
                    AnthropicContentDelta::PartialJson { partial_json } => {
                        chunks.push(StreamChunk {
                            id: chunk_id.clone(),
                            object: object.clone(),
                            created,
                            model: model.clone(),
                            choices: vec![StreamChoice {
                                index: *index,
                                delta: StreamDelta {
                                    role: None,
                                    content: None,
                                    tool_calls: Some(vec![ToolCall::Function {
                                        id: "".to_string(),
                                        function: FunctionCall {
                                            name: "".to_string(),
                                            arguments: partial_json.clone(),
                                        },
                                    }]),
                                },
                                finish_reason: None,
                            }],
                        });
                    }
                }
            }
            AnthropicStreamEvent::ContentBlockStop { index } => {
                chunks.push(StreamChunk {
                    id: chunk_id.clone(),
                    object: object.clone(),
                    created,
                    model: model.clone(),
                    choices: vec![StreamChoice {
                        index: *index,
                        delta: StreamDelta {
                            role: None,
                            content: None,
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                });
            }
            AnthropicStreamEvent::MessageDelta { delta, stop_reason } => {
                let finish_reason = delta.stop_reason.as_ref().or(stop_reason.as_ref());
                
                if let Some(reason) = finish_reason {
                    chunks.push(StreamChunk {
                        id: chunk_id.clone(),
                        object: object.clone(),
                        created,
                        model: model.clone(),
                        choices: vec![StreamChoice {
                            index: 0,
                            delta: StreamDelta {
                                role: None,
                                content: None,
                                tool_calls: None,
                            },
                            finish_reason: Some(reason.clone()),
                        }],
                    });
                }
            }
            AnthropicStreamEvent::MessageStop { stop_reason } => {
                if let Some(reason) = stop_reason {
                    chunks.push(StreamChunk {
                        id: chunk_id.clone(),
                        object: object.clone(),
                        created,
                        model: model.clone(),
                        choices: vec![StreamChoice {
                            index: 0,
                            delta: StreamDelta {
                                role: None,
                                content: None,
                                tool_calls: None,
                            },
                            finish_reason: Some(reason.clone()),
                        }],
                    });
                }
            }
            AnthropicStreamEvent::Error { error_type, error } => {
                chunks.push(StreamChunk {
                    id: chunk_id.clone(),
                    object: object.clone(),
                    created,
                    model: model.clone(),
                    choices: vec![StreamChoice {
                        index: 0,
                        delta: StreamDelta {
                            role: None,
                            content: Some(format!("Error: {} - {}", error_type, error.message.as_deref().unwrap_or(""))),
                            tool_calls: None,
                        },
                        finish_reason: Some("error".to_string()),
                    }],
                });
            }
        }

        chunks
    }
}