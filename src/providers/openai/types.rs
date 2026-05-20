use serde::{Serialize, Deserialize};
use std::collections::HashMap;

// =============================================================================
// API 请求相关类型
// =============================================================================

/// Parameters for creating chat completion requests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    /// Model ID used to generate the response, like `gpt-4o` or `o3`. OpenAI offers a
    /// wide range of models with different capabilities, performance characteristics,
    /// and price points. Refer to the
    /// [model guide](https://platform.openai.com/docs/models) to browse and compare
    /// available models.
    pub model: String,
    /// A list of messages comprising the conversation so far. Depending on the
    /// [model](https://platform.openai.com/docs/models) you use, different message
    /// types (modalities) are supported, like
    /// [text](https://platform.openai.com/docs/guides/text-generation),
    /// [images](https://platform.openai.com/docs/guides/vision), and
    /// [audio](https://platform.openai.com/docs/guides/audio).
    pub messages: Vec<Message>,
    /// A list of tools the model may call. You can provide either
    /// [custom tools](https://platform.openai.com/docs/guides/function-calling#custom-tools)
    /// or [function tools](https://platform.openai.com/docs/guides/function-calling).
    pub tools: Option<Vec<Tool>>,
    /// Controls which (if any) tool is called by the model. `none` means the model will
    /// not call any tool and instead generates a message. `auto` means the model can
    /// pick between generating a message or calling one or more tools. `required` means
    /// the model must call one or more tools. Specifying a particular tool via
    /// `{"type": "function", "function": {"name": "my_function"}}` forces the model to
    /// call that tool.
    ///
    /// `none` is the default when no tools are present. `auto` is the default if tools
    /// are present.
    pub tool_choice: Option<ToolChoice>,
    /// Whether to enable
    /// [parallel function calling](https://platform.openai.com/docs/guides/function-calling#configuring-parallel-function-calling)
    /// during tool use.
    pub parallel_tool_calls: Option<bool>,
    
    // Sampling and generation parameters
    /// What sampling temperature to use, between 0 and 2. Higher values like 0.8 will
    /// make the output more random, while lower values like 0.2 will make it more
    /// focused and deterministic. We generally recommend altering this or `top_p` but
    /// not both.
    pub temperature: Option<f32>,
    /// An alternative to sampling with temperature, called nucleus sampling, where the
    /// model considers the results of the tokens with top_p probability mass. So 0.1
    /// means only the tokens comprising the top 10% probability mass are considered.
    ///
    /// We generally recommend altering this or `temperature` but not both.
    pub top_p: Option<f32>,
    /// An upper bound for the number of tokens that can be generated for a completion,
    /// including visible output tokens and
    /// [reasoning tokens](https://platform.openai.com/docs/guides/reasoning).
    pub max_completion_tokens: Option<u32>,
    /// @deprecated The maximum number of [tokens](/tokenizer) that can be generated in
    /// the chat completion. This value can be used to control
    /// [costs](https://openai.com/api/pricing/) for text generated via API.
    ///
    /// This value is now deprecated in favor of `max_completion_tokens`, and is not
    /// compatible with
    /// [o-series models](https://platform.openai.com/docs/guides/reasoning).
    pub max_tokens: Option<u32>,
    /// How many chat completion choices to generate for each input message. Note that
    /// you will be charged based on the number of generated tokens across all of the
    /// choices. Keep `n` as `1` to minimize costs.
    pub n: Option<u32>,
    
    // Output formatting and content control
    /// Output types that you would like the model to generate. Most models are capable
    /// of generating text, which is the default:
    ///
    /// `["text"]`
    ///
    /// The `gpt-4o-audio-preview` model can also be used to
    /// [generate audio](https://platform.openai.com/docs/guides/audio). To request that
    /// this model generate both text and audio responses, you can use:
    ///
    /// `["text", "audio"]`
    pub modalities: Option<Vec<Modality>>,
    /// Parameters for audio output. Required when audio output is requested with
    /// `modalities: ["audio"]`.
    /// [Learn more](https://platform.openai.com/docs/guides/audio).
    pub audio: Option<Audio>,
    /// An object specifying the format that the model must output.
    ///
    /// Setting to `{ "type": "json_schema", "json_schema": {...} }` enables Structured
    /// Outputs which ensures the model will match your supplied JSON schema. Learn more
    /// in the
    /// [Structured Outputs guide](https://platform.openai.com/docs/guides/structured-outputs).
    ///
    /// Setting to `{ "type": "json_object" }` enables the older JSON mode, which
    /// ensures the message the model generates is valid JSON. Using `json_schema` is
    /// preferred for models that support it.
    pub response_format: Option<ResponseFormat>,
    /// Static predicted output content, such as the content of a text file that is
    /// being regenerated.
    pub prediction: Option<Prediction>,
    /// Constrains the verbosity of the model's response. Lower values will result in
    /// more concise responses, while higher values will result in more verbose
    /// responses. Currently supported values are `low`, `medium`, and `high`.
    pub verbosity: Option<Verbosity>,
    
    // Stop conditions
    /// Not supported with latest reasoning models `o3` and `o4-mini`.
    ///
    /// Up to 4 sequences where the API will stop generating further tokens. The
    /// returned text will not contain the stop sequence.
    pub stop: Option<Stop>,
    
    // Probability and logging
    /// Whether to return log probabilities of the output tokens or not. If true,
    /// returns the log probabilities of each output token returned in the `content` of
    /// `message`.
    pub logprobs: Option<bool>,
    /// An integer between 0 and 20 specifying the number of most likely tokens to
    /// return at each token position, each with an associated log probability.
    /// `logprobs` must be set to `true` if this parameter is used.
    pub top_logprobs: Option<u8>,
    /// Modify the likelihood of specified tokens appearing in the completion.
    ///
    /// Accepts a JSON object that maps tokens (specified by their token ID in the
    /// tokenizer) to an associated bias value from -100 to 100. Mathematically, the
    /// bias is added to the logits generated by the model prior to sampling. The exact
    /// effect will vary per model, but values between -1 and 1 should decrease or
    /// increase likelihood of selection; values like -100 or 100 should result in a ban
    /// or exclusive selection of the relevant token.
    pub logit_bias: Option<HashMap<String, f32>>,
    
    // Repetition penalties
    /// Number between -2.0 and 2.0. Positive values penalize new tokens based on their
    /// existing frequency in the text so far, decreasing the model's likelihood to
    /// repeat the same line verbatim.
    pub frequency_penalty: Option<f32>,
    /// Number between -2.0 and 2.0. Positive values penalize new tokens based on
    /// whether they appear in the text so far, increasing the model's likelihood to
    /// talk about new topics.
    pub presence_penalty: Option<f32>,
    
    // Reasoning and advanced features
    /// Constrains effort on reasoning for
    /// [reasoning models](https://platform.openai.com/docs/guides/reasoning). Currently
    /// supported values are `none`, `minimal`, `low`, `medium`, and `high`. Reducing
    /// reasoning effort can result in faster responses and fewer tokens used on
    /// reasoning in a response.
    ///
    /// - `gpt-5.1` defaults to `none`, which does not perform reasoning. The supported
    ///   reasoning values for `gpt-5.1` are `none`, `low`, `medium`, and `high`. Tool
    ///   calls are supported for all reasoning values in gpt-5.1.
    /// - All models before `gpt-5.1` default to `medium` reasoning effort, and do not
    ///   support `none`.
    /// - The `gpt-5-pro` model defaults to (and only supports) `high` reasoning effort.
    pub reasoning_effort: Option<ReasoningEffort>,
    
    // Streaming
    /// If set to true, the model response data will be streamed to the client as it is
    /// generated using
    /// [server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events#Event_stream_format).
    /// See the
    /// [Streaming section below](https://platform.openai.com/docs/api-reference/chat/streaming)
    /// for more information, along with the
    /// [streaming responses](https://platform.openai.com/docs/guides/streaming-responses)
    /// guide for more information on how to handle the streaming events.
    pub stream: Option<bool>,
    /// Options for streaming response. Only set this when you set `stream: true`.
    pub stream_options: Option<StreamOptions>,
    
    // Service and performance
    /// Specifies the processing type used for serving the request.
    ///
    /// - If set to 'auto', then the request will be processed with the service tier
    ///   configured in the Project settings. Unless otherwise configured, the Project
    ///   will use 'default'.
    /// - If set to 'default', then the request will be processed with the standard
    ///   pricing and performance for the selected model.
    /// - If set to '[flex](https://platform.openai.com/docs/guides/flex-processing)' or
    ///   '[priority](https://openai.com/api-priority-processing/)', then the request
    ///   will be processed with the corresponding service tier.
    /// - When not set, the default behavior is 'auto'.
    ///
    /// When the `service_tier` parameter is set, the response body will include the
    /// `service_tier` value based on the processing mode actually used to serve the
    /// request. This response value may be different from the value set in the
    /// parameter.
    pub service_tier: Option<ServiceTier>,
    
    // Storage and caching
    /// Whether or not to store the output of this chat completion request for use in
    /// our [model distillation](https://platform.openai.com/docs/guides/distillation)
    /// or [evals](https://platform.openai.com/docs/guides/evals) products.
    ///
    /// Supports text and image inputs. Note: image inputs over 8MB will be dropped.
    pub store: Option<bool>,
    /// Used by OpenAI to cache responses for similar requests to optimize your cache
    /// hit rates. Replaces the `user` field.
    /// [Learn more](https://platform.openai.com/docs/guides/prompt-caching).
    pub prompt_cache_key: Option<String>,
    /// The retention policy for the prompt cache. Set to `24h` to enable extended
    /// prompt caching, which keeps cached prefixes active for longer, up to a maximum
    /// of 24 hours.
    /// [Learn more](https://platform.openai.com/docs/guides/prompt-caching#prompt-cache-retention).
    pub prompt_cache_retention: Option<PromptRetention>,
    
    // Metadata and identification
    /// Set of 16 key-value pairs that can be attached to an object. This can be useful
    /// for storing additional information about the object in a structured format, and
    /// querying for objects via API or the dashboard.
    ///
    /// Keys are strings with a maximum length of 64 characters. Values are strings with
    /// a maximum length of 512 characters.
    pub metadata: Option<HashMap<String, String>>,
    /// A stable identifier used to help detect users of your application that may be
    /// violating OpenAI's usage policies. The IDs should be a string that uniquely
    /// identifies each user. We recommend hashing their username or email address, in
    /// order to avoid sending us any identifying information.
    /// [Learn more](https://platform.openai.com/docs/guides/safety-best-practices#safety-identifiers).
    pub safety_identifier: Option<String>,
    /// @deprecated This field is being replaced by `safety_identifier` and
    /// `prompt_cache_key`. Use `prompt_cache_key` instead to maintain caching
    /// optimizations. A stable identifier for your end-users. Used to boost cache hit
    /// rates by better bucketing similar requests and to help OpenAI detect and prevent
    /// abuse.
    /// [Learn more](https://platform.openai.com/docs/guides/safety-best-practices#safety-identifiers).
    pub user: Option<String>,
    /// @deprecated This feature is in Beta. If specified, our system will make a best
    /// effort to sample deterministically, such that repeated requests with the same
    /// `seed` and parameters should return the same result. Determinism is not
    /// guaranteed, and you should refer to the `system_fingerprint` response parameter
    /// to monitor changes in the backend.
    pub seed: Option<i32>,
    
    // Deprecated function calling (superseded by tools)
    /// @deprecated Deprecated in favor of `tool_choice`.
    ///
    /// Controls which (if any) function is called by the model.
    ///
    /// `none` means the model will not call a function and instead generates a message.
    ///
    /// `auto` means the model can pick between generating a message or calling a
    /// function.
    ///
    /// Specifying a particular function via `{"name": "my_function"}` forces the model
    /// to call that function.
    ///
    /// `none` is the default when no functions are present. `auto` is the default if
    /// functions are present.
    pub function_call: Option<FunctionName>,
    /// @deprecated Deprecated in favor of `tools`.
    ///
    /// A list of functions the model may generate JSON inputs for.
    pub functions: Option<Vec<Function>>,
    
    // Additional tools and features
    /// This tool searches the web for relevant results to use in a response. Learn more
    /// about the
    /// [web search tool](https://platform.openai.com/docs/guides/tools-web-search?api-mode=chat).
    pub web_search_options: Option<WebSearchOptions>,
}

// =============================================================================
// 消息相关类型
// =============================================================================

/// Developer-provided instructions that the model should follow, regardless of
/// messages sent by the user. With o1 models and newer, `developer` messages
/// replace the previous `system` messages.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "role")]
pub enum Message {
    /// The role of the messages author, in this case `developer`.
    #[serde(rename = "developer")]
    Developer {
        /// The contents of the developer message.
        content: MessageContent,
        /// An optional name for the participant. Provides the model information to
        /// differentiate between participants of the same role.
        name: Option<String>,
    },
    /// Developer-provided instructions that the model should follow, regardless of
    /// messages sent by the user. With o1 models and newer, use `developer` messages
    /// for this purpose instead.
    #[serde(rename = "system")]
    System {
        /// The contents of the system message.
        content: MessageContent,
        /// An optional name for the participant. Provides the model information to
        /// differentiate between participants of the same role.
        name: Option<String>,
    },
    /// Messages sent by an end user, containing prompts or additional context
    /// information.
    #[serde(rename = "user")]
    User {
        /// The contents of the user message.
        content: MessageContent,
        /// An optional name for the participant. Provides the model information to
        /// differentiate between participants of the same role.
        name: Option<String>,
    },
    /// Messages sent by the model in response to user messages.
    #[serde(rename = "assistant")]
    Assistant {
        /// Data about a previous audio response from the model.
        /// [Learn more](https://platform.openai.com/docs/guides/audio).
        audio: Option<MessageAudio>,
        /// The contents of the assistant message. Required unless `tool_calls` or
        /// `function_call` is specified.
        content: Option<MessageContent>,
        /// @deprecated Deprecated and replaced by `tool_calls`. The name and arguments of a
        /// function that should be called, as generated by the model.
        function_call: Option<FunctionCall>,
        /// An optional name for the participant. Provides the model information to
        /// differentiate between participants of the same role.
        name: Option<String>,
        /// The refusal message by the assistant.
        refusal: Option<String>,
        /// The tool calls generated by the model, such as function calls.
        tool_calls: Option<Vec<ToolCall>>,
    },
    /// A call to a function tool created by the model.
    #[serde(rename = "tool")]
    Tool {
        /// The contents of the tool message.
        content: MessageContent,
        /// Tool call that this message is responding to.
        tool_call_id: String,
    },
    /// @deprecated
    #[serde(rename = "function")]
    Function {
        /// The contents of the function message.
        content: Option<String>,
        /// The name of the function to call.
        name: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    String(String),
    Array(Vec<ContentPart>),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MessageAudio {
    /// Unique identifier for a previous audio response from the model.
    pub id: String,
}

/// Learn about [text inputs](https://platform.openai.com/docs/guides/text-generation).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum ContentPart {
    /// The text content.
    #[serde(rename = "text")]
    Text {
        /// The text content.
        text: String,
    },
    /// Learn about [image inputs](https://platform.openai.com/docs/guides/vision).
    #[serde(rename = "image_url")]
    ImageUrl {
        image_url: PartImageUrl,
    },
    /// Learn about [audio inputs](https://platform.openai.com/docs/guides/audio).
    #[serde(rename = "input_audio")]
    InputAudio {
        input_audio: PartInputAudio,
    },
    /// Learn about [file inputs](https://platform.openai.com/docs/guides/text) for text
    /// generation.
    #[serde(rename = "file")]
    File {
        file: PartFileData,
    },
    /// The refusal message generated by the model.
    #[serde(rename = "refusal")]
    Refusal {
        /// The refusal message generated by the model.
        refusal: String,
    },
}

/// Learn about [image inputs](https://platform.openai.com/docs/guides/vision).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartImageUrl {
    /// Either a URL of the image or the base64 encoded image data.
    pub url: String,
    /// Specifies the detail level of the image. Learn more in the
    /// [Vision guide](https://platform.openai.com/docs/guides/vision#low-or-high-fidelity-image-understanding).
    pub detail: Option<PartImageDetail>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartImageDetail {
    Auto,
    Low,
    High,
}

/// Learn about [audio inputs](https://platform.openai.com/docs/guides/audio).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartInputAudio {
    /// Base64 encoded audio data.
    pub data: String,
    /// The format of the encoded audio data. Currently supports "wav" and "mp3".
    pub format: InputAudioFormat,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum InputAudioFormat {
    Wav,
    #[default]
    Mp3,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PartFileData {
    /// The base64 encoded file data, used when passing the file to the model as a string.
    pub file_data: Option<String>,
    /// The ID of an uploaded file to use as input.
    pub file_id: Option<String>,
    /// The name of the file, used when passing the file to the model as a string.
    pub filename: Option<String>,
}

// =============================================================================
// 音频相关类型
// =============================================================================

/// Parameters for audio output. Required when audio output is requested with `modalities: ["audio"]`.
/// [Learn more](https://platform.openai.com/docs/guides/audio).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Audio {
    /// Specifies the output audio format. Must be one of `wav`, `mp3`, `flac`, `opus`,
    /// or `pcm16`.
    pub format: AudioFormat,
    /// The voice the model uses to respond. Supported voices are `alloy`, `ash`,
    /// `ballad`, `coral`, `echo`, `fable`, `nova`, `onyx`, `sage`, and `shimmer`.
    pub voice: AudioVoice,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioFormat {
    Wav,
    Aac,
    Mp3,
    Flac,
    Opus,
    Pcm16,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AudioVoice {
    Alloy,
    Ash,
    Ballad,
    Coral,
    Echo,
    Fable,
    Nova,
    Onyx,
    Sage,
    Shimmer,
    Verse,
    Marin,
    Cedar,
}

// =============================================================================
// 工具调用相关类型
// =============================================================================

/// A function tool that can be used to generate a response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    /// The type of the tool. Currently, only `function` is supported.
    pub r#type: String,
    pub function: Function,
}

/// A function tool that can be used to generate a response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Function {
    /// The name of the function to be called. Must be a-z, A-Z, 0-9, or contain
    /// underscores and dashes, with a maximum length of 64.
    pub name: String,
    /// A description of what the function does, used by the model to choose when and
    /// how to call the function.
    pub description: Option<String>,
    /// The parameters the functions accepts, described as a JSON Schema object. See the
    /// [guide](https://platform.openai.com/docs/guides/function-calling) for examples,
    /// and the
    /// [JSON Schema reference](https://json-schema.org/understanding-json-schema/) for
    /// documentation about the format.
    ///
    /// Omitting `parameters` defines a function with an empty parameter list.
    pub parameters: serde_json::Value,
}

/// Controls which (if any) tool is called by the model. `none` means the model will
/// not call any tool and instead generates a message. `auto` means the model can
/// pick between generating a message or calling one or more tools. `required` means
/// the model must call one or more tools. Specifying a particular tool via
/// `{"type": "function", "function": {"name": "my_function"}}` forces the model to
/// call that tool.
///
/// `none` is the default when no tools are present. `auto` is the default if tools
/// are present.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    String(String),
    Object {
        r#type: String,
        function: FunctionName,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub enum FunctionName {
    /// "none" literal
    #[serde(rename = "none")]
    #[default]
    None,
    /// "auto" literal
    #[serde(rename = "auto")]
    Auto,
    /// Object with name field
    #[serde(untagged)]
    Named { name: String },
}

/// A call to a function tool created by the model.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type")]
pub enum ToolCall {
    /// A call to a function tool created by the model.
    #[serde(rename = "function")]
    Function {
        /// The ID of the tool call.
        id: String,
        /// The function that the model called.
        function: FunctionCall,
    },
    /// A call to a custom tool created by the model.
    #[serde(rename = "custom")]
    Custom {
        /// The ID of the tool call.
        id: String,
        /// The custom tool that the model called.
        custom: CustomCall,
    },
}

/// A function tool that can be used to generate a response.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    /// The name of the function to call.
    pub name: String,
    /// The arguments to call the function with, as generated by the model in JSON
    /// format. Note that the model does not always generate valid JSON, and may
    /// hallucinate parameters not defined by your function schema. Validate the
    /// arguments in your code before calling your function.
    pub arguments: String,
}

/// The custom tool that the model called.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomCall {
    /// The input for the custom tool call generated by the model.
    pub input: String,
    /// The name of the custom tool to call.
    pub name: String,
}

// =============================================================================
// API 响应相关类型
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: String,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
    pub created: i64,
    /// This fingerprint represents the backend configuration that the model runs with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_fingerprint: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Choice {
    pub index: u32,
    pub message: Message,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// Role for messages - used in StreamDelta
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    #[default]
    User,
    Assistant,
    Tool,
    Function,
}


// =============================================================================
// 流式响应相关类型
// =============================================================================

/// OpenAI流式响应中的内容块
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StreamChunk {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub model: String,
    pub choices: Vec<StreamChoice>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StreamChoice {
    pub index: u32,
    pub delta: StreamDelta,
    pub finish_reason: Option<String>,
}

/// OpenAI流式响应的增量内容
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StreamDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<Role>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
}

// =============================================================================
// 配置和枚举类型
// =============================================================================

/// Constrains the tools available to the model to a pre-defined set.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    Text,
    Audio,
}

/// Static predicted output content, such as the content of a text file that is
/// being regenerated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prediction {
    /// The content that should be matched when generating a model response. If
    /// generated tokens would match this content, the entire model response can be
    /// returned much more quickly.
    pub content: MessageContent,
    /// The type of the predicted content you want to provide. This type is currently
    /// always `content`.
    pub r#type: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PromptRetention {
    #[serde(rename = "in-memory")]
    InMemory,
    #[serde(rename = "24h")]
    Duration24h,
}

#[derive(Clone, Serialize, Debug, Deserialize, PartialEq, Default)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    #[default]
    Medium,
    High,
}

#[derive(Debug, Deserialize, Serialize, Clone, PartialEq)]
#[serde(tag = "type")]
pub enum ResponseFormat {
    /// The type of response format being defined: `text`
    #[serde(rename = "text")]
    Text,
    /// The type of response format being defined: `json_object`
    #[serde(rename = "json_object")]
    JsonObject,
    /// The type of response format being defined: `json_schema`
    #[serde(rename = "json_schema")]
    JsonSchema {
        json_schema: ResponseFormatJsonSchema,
    },
}

#[derive(Debug, Deserialize, Serialize, Clone, PartialEq)]
pub struct ResponseFormatJsonSchema {
    /// The name of the response format.
    pub name: Option<String>,
    /// The schema for the response format.
    pub schema: Option<serde_json::Value>,
    /// Whether to enable strict JSON schema adherence.
    pub strict: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ServiceTier {
    Auto,
    Default,
    Flex,
    Scale,
    Priority,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    String(String),
    Array(Vec<String>),
}

/// Options for streaming response. Only set this when you set `stream: true`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamOptions {
    /// When true, stream obfuscation will be enabled. Stream obfuscation adds random
    /// characters to an `obfuscation` field on streaming delta events to normalize
    /// payload sizes as a mitigation to certain side-channel attacks. These obfuscation
    /// fields are included by default, but add a small amount of overhead to the data
    /// stream. You can set `include_obfuscation` to false to optimize for bandwidth if
    /// you trust the network links between your application and the OpenAI API.
    pub include_obfuscation: Option<bool>,
    /// If set, an additional chunk will be streamed before the `data: [DONE]` message.
    /// The `usage` field on this chunk shows the token usage statistics for the entire
    /// request, and the `choices` field will always be an empty array.
    ///
    /// All other chunks will also include a `usage` field, but with a null value.
    /// **NOTE:** If the stream is interrupted, you may not receive the final usage
    /// chunk which contains the total token usage for the request.
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Verbosity {
    Low,
    #[default]
    Medium,
    High,
}

// =============================================================================
// Web 搜索相关类型
// =============================================================================

/// This tool searches the web for relevant results to use in a response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebSearchOptions {
    /// High level guidance for the amount of context window space to use for the search.
    pub search_context_size: Option<WebSearchContextSize>,
    /// Approximate location parameters for the search.
    pub user_location: Option<WebSearchUserLocation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum WebSearchContextSize {
    Low,
    #[default]
    Medium,
    High,
}

/// Approximate location parameters for the search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebSearchUserLocation {
    /// Approximate location parameters for the search.
    pub approximate: WebSearchUserLocationApproximate,
    /// The type of location approximation. Always `approximate`.
    pub r#type: WebSearchUserLocationType,
}

#[derive(Clone, Serialize, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum WebSearchUserLocationType {
    Approximate,
}

/// Approximate location parameters for the search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WebSearchUserLocationApproximate {
    /// Free text input for the city of the user.
    pub city: Option<String>,
    /// The two-letter ISO country code of the user.
    pub country: Option<String>,
    /// Free text input for the region of the user.
    pub region: Option<String>,
    /// The IANA timezone of the user.
    pub timezone: Option<String>,
}

// =============================================================================
// 嵌入向量相关类型
// =============================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedRequest {
    pub input: EmbedInput,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encoding_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbedInput {
    Text(String),
    Texts(Vec<String>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedResponse {
    pub object: String,
    pub data: Vec<EmbedData>,
    pub model: String,
    pub usage: EmbedUsage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedData {
    pub object: String,
    pub embedding: Vec<f32>,
    pub index: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedUsage {
    pub prompt_tokens: u32,
    pub total_tokens: u32,
}

impl From<&StreamChunk> for Vec<u8> {
    fn from(chunk: &StreamChunk) -> Self {
        format!(
            "data: {}\n\n",
            serde_json::to_string(chunk).unwrap_or_default()
        ).into_bytes()
    }
}

// =============================================================================
// 模型列表 / 详情 相关类型
// API: GET https://api.openai.com/v1/models
//      GET https://api.openai.com/v1/models/{model}
// =============================================================================

/// 单个模型信息
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelInfo {
    /// 模型标识符，如 "gpt-4o"
    pub id: String,
    /// Unix 时间戳（秒）
    pub created: i64,
    /// 始终为 "model"
    pub object: String,
    /// 模型所有者组织
    pub owned_by: String,
}

/// 模型列表响应
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelList {
    pub object: String,
    pub data: Vec<ModelInfo>,
}