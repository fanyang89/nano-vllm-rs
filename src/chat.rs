use std::path::Path;

use anyhow::Result;
use serde::Deserialize;

use crate::config::ModelConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    Plain,
    Qwen2,
    Qwen3,
}

impl ChatFormat {
    pub fn from_model_config(model_config: &ModelConfig) -> Self {
        Self::from_model_config_and_template(model_config, None)
    }

    pub fn from_model_dir(model_path: &Path, model_config: &ModelConfig) -> Result<Self> {
        let tokenizer_config_path = model_path.join("tokenizer_config.json");
        let chat_template = std::fs::read_to_string(&tokenizer_config_path)
            .ok()
            .and_then(|content| serde_json::from_str::<TokenizerConfig>(&content).ok())
            .and_then(|cfg| cfg.chat_template);
        Ok(Self::from_model_config_and_template(
            model_config,
            chat_template.as_deref(),
        ))
    }

    fn from_model_config_and_template(
        model_config: &ModelConfig,
        chat_template: Option<&str>,
    ) -> Self {
        let Some(template) = chat_template.filter(|template| !template.trim().is_empty()) else {
            return Self::Plain;
        };

        match model_config.model_type.as_deref() {
            Some("qwen3" | "qwen35moe") => Self::Qwen3,
            Some("qwen2") if template.contains("<think>") => Self::Qwen3,
            Some("qwen2") => Self::Qwen2,
            _ => Self::Plain,
        }
    }
}

#[derive(Debug, Deserialize)]
struct TokenizerConfig {
    #[serde(default)]
    chat_template: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
}

impl ChatRole {
    pub fn label(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: String,
}

impl ChatMessage {
    pub fn new(role: ChatRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }
}

pub fn format_single_prompt(prompt: &str, format: ChatFormat) -> String {
    match format {
        ChatFormat::Plain => prompt.to_string(),
        ChatFormat::Qwen2 | ChatFormat::Qwen3 => {
            let messages = vec![ChatMessage::new(ChatRole::User, prompt)];
            render_chat_prompt(&messages, format, true)
        }
    }
}

pub fn render_chat_prompt(
    messages: &[ChatMessage],
    format: ChatFormat,
    enable_thinking: bool,
) -> String {
    match format {
        ChatFormat::Plain => render_plain_chat_prompt(messages),
        ChatFormat::Qwen2 => render_qwen3_chat_prompt(messages, false),
        ChatFormat::Qwen3 => render_qwen3_chat_prompt(messages, enable_thinking),
    }
}

pub fn strip_think_blocks(text: &str) -> String {
    let mut remaining = text;
    let mut output = String::new();

    loop {
        let Some(start) = remaining.find("<think>") else {
            output.push_str(remaining);
            break;
        };

        output.push_str(&remaining[..start]);
        let after_start = &remaining[start + "<think>".len()..];
        let Some(end) = after_start.find("</think>") else {
            break;
        };
        remaining = &after_start[end + "</think>".len()..];
    }

    output.trim().to_string()
}

fn render_plain_chat_prompt(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();

    for message in messages {
        prompt.push_str(message.role.label());
        prompt.push_str(":\n");
        prompt.push_str(&message.content);
        prompt.push_str("\n\n");
    }

    prompt.push_str("assistant:\n");
    prompt
}

fn render_qwen3_chat_prompt(messages: &[ChatMessage], enable_thinking: bool) -> String {
    let mut prompt = String::new();

    for message in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(message.role.label());
        prompt.push('\n');
        prompt.push_str(&message.content);
        prompt.push_str("<|im_end|>\n");
    }

    prompt.push_str("<|im_start|>assistant\n");
    if enable_thinking {
        prompt.push_str("<think>\n\n</think>\n\n");
    }
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    fn qwen_model_config(model_type: &str) -> ModelConfig {
        ModelConfig {
            model_type: Some(model_type.to_string()),
            vocab_size: 1,
            hidden_size: 1,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: Some(1),
            intermediate_size: 1,
            max_position_embeddings: 1,
            rms_norm_eps: 1e-6,
            rope_theta: 1.0,
            tie_word_embeddings: true,
            attention_bias: false,
            bos_token_id: None,
            eos_token_id: None,
        }
    }

    #[test]
    fn strips_think_block_from_reply() {
        let text = "<think>internal</think>\n\nVisible answer";
        assert_eq!(strip_think_blocks(text), "Visible answer");
    }

    #[test]
    fn renders_qwen3_prompt_with_generation_prefix() {
        let messages = vec![
            ChatMessage::new(ChatRole::System, "Be concise."),
            ChatMessage::new(ChatRole::User, "Hello"),
        ];
        let prompt = render_chat_prompt(&messages, ChatFormat::Qwen3, true);

        assert!(prompt.contains("<|im_start|>system\nBe concise.<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn qwen2_without_chat_template_defaults_to_plain() {
        let config = qwen_model_config("qwen2");
        assert_eq!(
            ChatFormat::from_model_config_and_template(&config, None),
            ChatFormat::Plain
        );
    }

    #[test]
    fn qwen2_with_chat_template_uses_qwen2_format() {
        let config = qwen_model_config("qwen2");
        assert_eq!(
            ChatFormat::from_model_config_and_template(&config, Some("<|im_start|>assistant\n")),
            ChatFormat::Qwen2
        );
    }

    #[test]
    fn qwen2_thinking_template_promotes_to_qwen3_format() {
        let config = qwen_model_config("qwen2");
        assert_eq!(
            ChatFormat::from_model_config_and_template(
                &config,
                Some("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            ),
            ChatFormat::Qwen3
        );
    }

    #[test]
    fn qwen35moe_with_chat_template_uses_qwen3_format() {
        let config = qwen_model_config("qwen35moe");
        assert_eq!(
            ChatFormat::from_model_config_and_template(&config, Some("<|im_start|>assistant\n")),
            ChatFormat::Qwen3
        );
    }
}
