use std::fmt;
use std::borrow::Cow;
use serde::{Serialize, Deserialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Content,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl Content {
    /// 将 Content 统一转为 ContentPart 列表，消除 Text/Parts 分支
    /// Parts 变体返回借用引用（零分配），Text 变体才分配
    pub fn to_parts(&self) -> Cow<'_, [ContentPart]> {
        match self {
            Content::Text(s) => Cow::Owned(vec![ContentPart::Text { text: s.clone() }]),
            Content::Parts(parts) => Cow::Borrowed(parts),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text {
        text: String,
    },
    Image {
        source: Source,
    },
    Document {
        source: Source,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        is_error: Option<bool>,
    },
    Thinking {
        thinking: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
}

#[derive(Debug, Deserialize, Serialize, Clone, PartialEq)]
pub struct Source {
    pub data: String,
    pub media_type: MediaType,
    pub r#type: SourceType,
}

#[derive(Debug, Deserialize, Serialize, Clone, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum MediaType {
    #[serde(rename = "image/jpeg")]
    JPEG,
    #[serde(rename = "image/png")]
    PNG,
    #[serde(rename = "image/gif")]
    GIF,
    #[serde(rename = "image/webp")]
    WEBP,
    #[serde(rename = "application/pdf")]
    PDF,
}

impl fmt::Display for MediaType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mtype = match self {
            MediaType::JPEG => "image/jpeg",
            MediaType::PNG => "image/png",
            MediaType::GIF => "image/gif",
            MediaType::WEBP => "image/webp",
            MediaType::PDF => "application/pdf",
        };
        write!(f, "{}", mtype)
    }
}


#[derive(Debug, Deserialize, Serialize, Clone, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum SourceType {
    BASE64,
    URL,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub input_schema: Value,
}

#[derive(Default, Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolChoice {
    #[default]
    Auto,
    Any,
    None,
    Tool {
        name: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: String,
    pub r#type: String,
    // API 中 role 永远是 "assistant"
    #[serde(default = "Role::default")] 
    pub role: Role,
    pub content: Vec<ContentPart>,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Usage {
    pub input_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_creation_input_tokens: Option<u64>,
    pub output_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Default for Role {
    fn default() -> Self { Self::Assistant }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StreamChunk {
    pub id: String,
    pub model: String,
    pub event: StreamEvent,
}

/// Anthropic流式响应中的事件类型
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "event_type", rename_all = "snake_case")]
pub enum StreamEvent {
    ContentBlockStart {
        index: u32,
        content_block: ContentPart,
    },
    ContentBlockDelta {
        index: u32,
        delta: ContentDelta,
    },
    ContentBlockStop {
        index: u32,
    },
    MessageDelta {
        delta: MessageDelta,
        #[serde(skip_serializing_if = "Option::is_none")]
        stop_reason: Option<String>,
    },
    MessageStart {
        message: MessageStart,
    },
    MessageStop {
        #[serde(skip_serializing_if = "Option::is_none")]
        stop_reason: Option<String>,
    },
    Error {
        error_type: String,
        error: StreamError,
    },
}

/// Anthropic内容增量
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentDelta {
    TextDelta {
        text: String,
    },
    PartialJson {
        partial_json: String,
    },
}

/// Anthropic消息增量
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
}

/// Anthropic消息开始
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MessageStart {
    pub id: String,
    pub role: Role,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Vec<ContentPart>>,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    pub stop_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

/// Anthropic错误
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StreamError {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

impl From<&StreamChunk> for Vec<u8> {
    fn from(chunk: &StreamChunk) -> Self {
        match &chunk.event {
            StreamEvent::MessageStop { .. } => {
                format!(
                    "event: message_stop\ndata: {}\n\n",
                    serde_json::to_string(&chunk.event).unwrap_or_default()
                ).into_bytes()
            }
            StreamEvent::ContentBlockStart { .. } => {
                format!(
                    "event: content_block_start\ndata: {}\n\n",
                    serde_json::to_string(&chunk.event).unwrap_or_default()
                ).into_bytes()
            }
            StreamEvent::ContentBlockDelta { .. } => {
                format!(
                    "event: content_block_delta\ndata: {}\n\n",
                    serde_json::to_string(&chunk.event).unwrap_or_default()
                ).into_bytes()
            }
            StreamEvent::ContentBlockStop { .. } => {
                format!(
                    "event: content_block_stop\ndata: {}\n\n",
                    serde_json::to_string(&chunk.event).unwrap_or_default()
                ).into_bytes()
            }
            StreamEvent::MessageStart { .. } => {
                format!(
                    "event: message_start\ndata: {}\n\n",
                    serde_json::to_string(&chunk.event).unwrap_or_default()
                ).into_bytes()
            }
            StreamEvent::MessageDelta { .. } => {
                format!(
                    "event: message_delta\ndata: {}\n\n",
                    serde_json::to_string(&chunk.event).unwrap_or_default()
                ).into_bytes()
            }
            StreamEvent::Error { .. } => {
                format!(
                    "event: error\ndata: {}\n\n",
                    serde_json::to_string(&chunk.event).unwrap_or_default()
                ).into_bytes()
            }
        }
    }
}

// =============================================================================
// 模型列表 / 详情 相关类型
// API: GET https://api.anthropic.com/v1/models
//      GET https://api.anthropic.com/v1/models/{model_id}
// =============================================================================

/// Anthropic 模型信息
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    #[serde(rename = "type")]
    pub model_type: String,
    pub display_name: String,
    /// RFC 3339 格式的创建时间
    pub created_at: String,
    /// 模型能力，结构复杂，用 Value 兜底
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<serde_json::Value>,
}

/// Anthropic 模型列表响应（分页）
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelList {
    pub data: Vec<ModelInfo>,
    pub has_more: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_id: Option<String>,
}