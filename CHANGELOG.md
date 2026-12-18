# Changelog

Mylodon follows semantic versioning. Below 1.0, a minor release (0.x) may change the command line, the HTTP
extensions or the library's API; a patch release (0.x.y) does not.

## 0.1.0 - 2026-12-18

The first public release.

- `mylodon serve`: a GGUF chat model behind OpenAI's chat-completions API on an NVIDIA GPU, with streaming,
  tool calls held to their schemas, JSON-schema output and several chats at once.
- The `mylodon` library: open a model, chat, stream, cancel.
- Llama 3, Qwen3, Mistral, Gemma 3, Phi-3.5 and Phi-4-mini, in `Q4_K_M`, `Q5_K_M`, `Q6_K` and `Q8_0`.
- Known faults: Phi-3.5 mini and Qwen3-8B generate far too slowly with one chat, and Phi-3.5 mini fails on
  prompts of about 4,000 tokens and more (see the README).
