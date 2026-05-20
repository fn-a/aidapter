use serde_json::Value;

use crate::openai::prefix::{
    OpenAIChatRequest, OpenAIChatResponse, OpenAIStreamChunk, OpenAITool,
    OpenAIToolChoice, OpenAIMessage, OpenAIRole, OpenAIStop, OpenAIToolCall,
    OpenAIContentPart, OpenAIMessageContent, OpenAIFunctionName,
    OpenAIModelInfo, OpenAIModelList,
};

use super::types::{
    ChatRequest, ChatResponse,  Role, Message, Content, ContentPart, Usage,
    StreamEvent, StreamChunk, ContentDelta, MessageStart, MessageDelta,
    Tool, ToolChoice, Source, MediaType, SourceType, ModelInfo, ModelList,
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

impl From<OpenAIRole> for Role {
    fn from(role: OpenAIRole) -> Self {
        match role {
            OpenAIRole::System => Role::System,
            OpenAIRole::User => Role::User,
            OpenAIRole::Assistant => Role::Assistant,
            // Anthropic 不支持 Tool 角色，转换为 User 角色
            OpenAIRole::Tool => Role::User,
            // Function角色也转换为User角色
            OpenAIRole::Function => Role::User,
        }
    }
}

impl From<&OpenAIChatRequest> for ChatRequest {
    fn from(req: &OpenAIChatRequest) -> Self {
        let mut system = None;
        let mut messages = Vec::new();

        for reqmsg in &req.messages {
            match reqmsg {
                OpenAIMessage::System { content, .. } => {
                    match content {
                        OpenAIMessageContent::String(text) => {
                            system = Some(text.clone());
                        }
                        _ => {
                            system = Some(format!("[Unsupported system content: {:?}]", content));
                        }
                    }
                }
                OpenAIMessage::Developer { content, .. } => {
                    match content {
                        OpenAIMessageContent::String(text) => {
                            system = Some(text.clone());
                        }
                        _ => {
                            system = Some(format!("[Unsupported developer content: {:?}]", content));
                        }
                    }
                }
                _ => {
                    messages.push(Message::from(reqmsg));
                }
            }
        }

        let tools = req.tools.as_ref().map(|tools| {
            tools.iter().map(Tool::from).collect()
        });

        let tool_choice = req.tool_choice.as_ref().map(ToolChoice::from);

        // 转换 stop sequences
        let stop_sequences = req.stop.as_ref().map(|stop| {
            match stop {
                OpenAIStop::String(s) => vec![s.clone()],
                OpenAIStop::Array(arr) => arr.clone(),
            }
        });

        ChatRequest {
            model: req.model.clone(),
            messages,
            max_tokens: req.max_completion_tokens.or(req.max_tokens).unwrap_or(1024),
            system,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: None,
            stop_sequences,
            stream: req.stream,
            tools,
            tool_choice,
        }
    }
}

impl From<&OpenAITool> for Tool {
    fn from(tool: &OpenAITool) -> Self {
        Tool {
            name: tool.function.name.clone(),
            description: tool.function.description.clone(),
            input_schema: tool.function.parameters.clone(),
        }
    }
}

impl From<&OpenAIToolChoice> for ToolChoice {
    fn from(choice: &OpenAIToolChoice) -> Self {
        match choice {
            OpenAIToolChoice::String(s) => match s.as_str() {
                "none" => ToolChoice::None,
                "auto" => ToolChoice::Auto,
                "required" => ToolChoice::Any,
                _ => ToolChoice::Auto,
            },
            OpenAIToolChoice::Object { function, .. } => {
                match function {
                    OpenAIFunctionName::Named { name } => {
                        ToolChoice::Tool {
                            name: name.clone(),
                        }
                    }
                    _ => ToolChoice::Auto, // 默认处理
                }
            }
        }
    }
}

impl From<&OpenAIMessage> for Message {
    fn from(msg: &OpenAIMessage) -> Self {
        let mut parts = Vec::new();
        let role: Role = match msg {
            OpenAIMessage::Developer { .. } => Role::System,
            OpenAIMessage::System { .. } => Role::System,
            OpenAIMessage::User { .. } => Role::User,
            OpenAIMessage::Assistant { .. } => Role::Assistant,
            OpenAIMessage::Tool { .. } => Role::Tool,
            OpenAIMessage::Function { .. } => Role::Assistant,
        };
        
        // 提取内容，根据OpenAI Message enum的不同变体
        match msg {
            OpenAIMessage::Developer { content, .. } |
            OpenAIMessage::System { content, .. } |
            OpenAIMessage::User { content, .. } => {
                match content {
                    OpenAIMessageContent::String(text) => {
                        if !text.is_empty() {
                            parts.push(ContentPart::Text { text: text.clone() });
                        }
                    }
                    OpenAIMessageContent::Array(content_parts) => {
                        for part in content_parts {
                            match part {
                                OpenAIContentPart::Text { text } => {
                                    parts.push(ContentPart::Text { text: text.clone() });
                                }
                                OpenAIContentPart::ImageUrl { image_url } => {
                                    parts.push(ContentPart::Image {
                                        source: Source {
                                            data: image_url.url.clone(),
                                            media_type: MediaType::JPEG,
                                            r#type: SourceType::URL,
                                        }
                                    });
                                }
                                // 对于其他类型的ContentPart，暂时转换为文本
                                _ => {
                                    parts.push(ContentPart::Text { 
                                        text: format!("[Unsupported content type: {:?}]", part) 
                                    });
                                }
                            }
                        }
                    }
                }
            }
            OpenAIMessage::Assistant { content, tool_calls, .. } => {
                // 处理文本内容
                if let Some(text) = content {
                    match text {
                        OpenAIMessageContent::String(text_content) => {
                            if !text_content.is_empty() {
                                parts.push(ContentPart::Text { text: text_content.clone() });
                            }
                        }
                        OpenAIMessageContent::Array(content_parts) => {
                            for part in content_parts {
                                match part {
                                    OpenAIContentPart::Text { text } => {
                                        parts.push(ContentPart::Text { text: text.clone() });
                                    }
                                    _ => {
                                        parts.push(ContentPart::Text { 
                                            text: format!("[Unsupported content type: {:?}]", part) 
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                
                // 处理工具调用
                if let Some(calls) = tool_calls {
                    for call in calls {
                        match call {
                            OpenAIToolCall::Function { id, function } => {
                                let input: Value = serde_json::from_str(&function.arguments)
                                    .unwrap_or(Value::Null);
                                
                                parts.push(ContentPart::ToolUse {
                                    id: id.clone(),
                                    name: function.name.clone(),
                                    input,
                                });
                            }
                            // 对于其他类型的tool call，暂时转换为文本
                            _ => {
                                parts.push(ContentPart::Text { 
                                    text: format!("[Unsupported tool call: {:?}]", call) 
                                });
                            }
                        }
                    }
                }
            }
            OpenAIMessage::Tool { content, tool_call_id } => {
                // 工具响应应该转换为ToolResult
                let content_text = match content {
                    OpenAIMessageContent::String(text) => text.clone(),
                    _ => format!("[Unsupported tool response content: {:?}]", content),
                };
                
                parts.push(ContentPart::ToolResult {
                    tool_use_id: tool_call_id.clone(),
                    content: content_text,
                    is_error: Some(false),
                });
            }
            OpenAIMessage::Function { content, name, .. } => {
                // 函数调用转换为工具调用
                let func_content = content.as_deref().unwrap_or("");
                let input: Value = serde_json::from_str(func_content)
                    .unwrap_or(Value::Null);
                
                parts.push(ContentPart::ToolUse {
                    id: format!("func_{}", name),
                    name: name.clone(),
                    input,
                });
            }
        }
        
        let content = if parts.is_empty() {
            Content::Text("".to_string())
        } else if parts.len() == 1 {
            // 如果只有一个文本部分，使用简化格式
            if let ContentPart::Text { text } = &parts[0] {
                Content::Text(text.clone())
            } else {
                Content::Parts(parts)
            }
        } else {
            Content::Parts(parts)
        };

        Message {
            role,
            content,
        }
    }
}

impl From<&OpenAIChatResponse> for ChatResponse {
    fn from(resp: &OpenAIChatResponse) -> Self {
        let mut parts = Vec::new();
        
        // 处理所有choices，合并内容
        for choice in &resp.choices {
            match &choice.message {
                OpenAIMessage::Assistant { content, tool_calls, .. } => {
                    // 处理文本内容
                    if let Some(text_content) = content {
                        match text_content {
                            OpenAIMessageContent::String(text) => {
                                if !text.is_empty() {
                                    parts.push(ContentPart::Text { text: text.clone() });
                                }
                            }
                            OpenAIMessageContent::Array(content_parts) => {
                                for part in content_parts {
                                    match part {
                                        OpenAIContentPart::Text { text } => {
                                            parts.push(ContentPart::Text { text: text.clone() });
                                        }
                                        _ => {
                                            parts.push(ContentPart::Text { 
                                                text: format!("[Unsupported content type: {:?}]", part) 
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                    
                    // 处理工具调用
                    if let Some(calls) = tool_calls {
                        for call in calls {
                            match call {
                                OpenAIToolCall::Function { id, function } => {
                                    let input: Value = serde_json::from_str(&function.arguments)
                                        .unwrap_or(Value::Null);
                                    
                                    parts.push(ContentPart::ToolUse {
                                        id: id.clone(),
                                        name: function.name.clone(),
                                        input,
                                    });
                                }
                                _ => {
                                    parts.push(ContentPart::Text { 
                                        text: format!("[Unsupported tool call: {:?}]", call) 
                                    });
                                }
                            }
                        }
                    }
                }
                // 对于其他类型的消息，转换为文本
                _ => {
                    parts.push(ContentPart::Text { 
                        text: format!("[Unsupported message type: {:?}]", choice.message) 
                    });
                }
            }
        }
        
        // 如果没有内容部分，添加空文本
        if parts.is_empty() {
            parts.push(ContentPart::Text { text: "".to_string() });
        }

        ChatResponse {
            id: resp.id.clone(),
            r#type: "message".to_string(),
            role: Role::Assistant,
            content: parts,
            model: resp.model.clone(),
            stop_reason: resp.choices.first().and_then(|choice| choice.finish_reason.clone()),
            stop_sequence: None,
            usage: Usage {
                input_tokens: resp.usage.prompt_tokens,
                cache_read_input_tokens: None,
                cache_creation_input_tokens: None,
                output_tokens: resp.usage.completion_tokens,
            },
        }
    }
}

impl From<&OpenAIStreamChunk> for Vec<StreamChunk> {
    fn from(chunk: &OpenAIStreamChunk) -> Self {
        let mut chunks = Vec::new();
        let chunk_id = chunk.id.clone();
        let model = chunk.model.clone();
        
        for choice in &chunk.choices {
            // 如果有role信息，创建message_start事件
            if choice.index == 0 {
                if let Some(role) = &choice.delta.role {
                    chunks.push(StreamChunk {
                        id: chunk_id.clone(),
                        model: model.clone(),
                        event: StreamEvent::MessageStart {
                            message: MessageStart {
                                role: role.clone().into(),
                                content: None,
                                id: chunk_id.clone(),
                                model: model.clone(),
                                stop_sequence: None,
                                stop_reason: choice.finish_reason.clone(),
                                usage: None,
                            },
                        }
                    });
                }
            }
            
            // 如果有文本内容，创建content_block_delta事件
            if let Some(text) = &choice.delta.content {
                if !text.is_empty() {
                    chunks.push(StreamChunk {
                        id: chunk_id.clone(),
                        model: model.clone(),
                        event: StreamEvent::ContentBlockDelta {
                            index: choice.index,
                            delta: ContentDelta::TextDelta {
                                text: text.clone(),
                            },
                        }
                    });
                }
            }

            // 处理工具调用增量
            if let Some(calls) = &choice.delta.tool_calls {
                for call in calls {
                    match call {
                        OpenAIToolCall::Function { id, function } => {
                            // 如果有工具调用ID和名称，创建content_block_start事件
                            if !id.is_empty() && !function.name.is_empty() {
                                chunks.push(StreamChunk {
                                    id: chunk_id.clone(),
                                    model: model.clone(),
                                    event: StreamEvent::ContentBlockStart {
                                        index: choice.index,
                                        content_block: ContentPart::ToolUse {
                                            id: id.clone(),
                                            name: function.name.clone(),
                                            input: Value::Object(serde_json::Map::new()),
                                        }
                                    }
                                });
                            }
                            
                            // 如果有参数内容，创建content_block_delta事件
                            if !function.arguments.is_empty() {
                                chunks.push(StreamChunk {
                                    id: chunk_id.clone(),
                                    model: model.clone(),
                                    event: StreamEvent::ContentBlockDelta {
                                        index: choice.index,
                                        delta: ContentDelta::PartialJson {
                                            partial_json: function.arguments.clone(),
                                        },
                                    }
                                });
                            }
                        }
                        _ => {
                            // 对于其他类型的tool call，转换为文本
                            chunks.push(StreamChunk {
                                id: chunk_id.clone(),
                                model: model.clone(),
                                event: StreamEvent::ContentBlockDelta {
                                    index: choice.index,
                                    delta: ContentDelta::TextDelta {
                                        text: format!("[Unsupported tool call: {:?}]", call),
                                    },
                                }
                            });
                        }
                    }
                }
            }
            
            // 如果有finish_reason，创建message_delta和message_stop事件
            if let Some(ref reason) = choice.finish_reason {
                chunks.push(StreamChunk {
                    id: chunk_id.clone(),
                    model: model.clone(),
                    event: StreamEvent::MessageDelta {
                        delta: MessageDelta {
                            stop_reason: Some(reason.clone()),
                            stop_sequence: None,
                        },
                        stop_reason: Some(reason.clone()),
                    }
                });
                
                chunks.push(StreamChunk {
                    id: chunk_id.clone(),
                    model: model.clone(),
                    event: StreamEvent::MessageStop {
                        stop_reason: Some(reason.clone()),
                    }
                });
            }
        }

        chunks
    }
}

// =============================================================================
// 模型列表/详情转换: OpenAI → Anthropic
// =============================================================================

impl From<&OpenAIModelInfo> for ModelInfo {
    fn from(m: &OpenAIModelInfo) -> Self {
        // 将 Unix 时间戳转为 RFC 3339 字符串
        let datetime = chrono::DateTime::from_timestamp(m.created, 0)
            .map(|dt| dt.to_rfc3339())
            .unwrap_or_default();
        ModelInfo {
            id: m.id.clone(),
            model_type: "model".into(),
            display_name: m.id.clone(), // 无 display_name，回退到 id
            created_at: datetime,
            capabilities: None,
        }
    }
}

impl From<&OpenAIModelList> for ModelList {
    fn from(resp: &OpenAIModelList) -> Self {
        ModelList {
            data: resp.data.iter().map(|m| ModelInfo::from(m)).collect(),
            has_more: false,
            first_id: None,
            last_id: None,
        }
    }
}