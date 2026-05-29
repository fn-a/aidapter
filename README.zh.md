# AI Adapter

统一多个AI服务供应商接口的Rust库，提供标准化的API访问方式。

## 功能特性

- **统一接口**: 跨不同AI供应商的一致性接口
- **多供应商支持**: OpenAI、Anthropic、DeepSeek、Google Gemini、Ollama
- **标准化数据结构**: 统一的请求/响应格式

## 支持的供应商

| 供应商 | 聊天 | 向量嵌入 | 模型列表 |
|--------|------|----------|----------|
| OpenAI | ✅ | ✅ | ✅ |
| Anthropic | ✅ | ❌ | ✅ |
| Google Gemini | ✅ | ✅ | ✅ |

## 项目架构

- **providers**: 各供应商特定实现

## 与 OpenAI API 兼容

### DeepSeek 实现
API 参考: https://api-docs.deepseek.com/
模型名称: https://api-docs.deepseek.com/quick_start/pricing

### Ollama 实现
API 参考: https://github.com/ollama/ollama/blob/main/docs/api.md
模型名称: https://ollama.com/library
兼容性: https://github.com/ollama/ollama/blob/main/docs/openai.md

## 许可证

MIT