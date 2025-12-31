use serde::{Deserialize, Serialize};

/// AI服务提供商枚举
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    OpenAI,
    Anthropic,
    Gemini,
}

pub mod providers;

pub use providers::openai;
pub use providers::anthropic;
pub use providers::gemini;