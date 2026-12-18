# Changelog

Mylodon follows semantic versioning. Below 1.0, a minor release (0.x) may change the command line, the HTTP
extensions or the library's API; a patch release (0.x.y) does not.

## 0.1.1 - 2026-12-18

- Fixed: with one session, a reply reran part of its prompt for every token. It hit every reply of a model with
  its own output weights (Phi-3.5 mini, Qwen3-8B), and sampled or penalised replies of any model (#1).
- Fixed: `frequency_penalty` and `presence_penalty` were ignored at temperature 0 with more than one session (#9).
- Fixed: a Phi-3.5 conversation past 4,096 tokens failed with `launch geometry out of range`. The server now
  opens Phi with the 4,096 positions it can serve, says so in `context_length`, and refuses a longer
  conversation with `context_length_exceeded` (#2).
- Added: the server reads `repetition_penalty`.

## 0.1.0 - 2026-12-18

The first public release.

- `mylodon serve`: a GGUF chat model behind OpenAI's chat-completions API on an NVIDIA GPU, with streaming,
  tool calls held to their schemas, JSON-schema output and several chats at once.
- The `mylodon` library: open a model, chat, stream, cancel.
- Llama 3, Qwen3, Mistral, Gemma 3, Phi-3.5 and Phi-4-mini, in `Q4_K_M`, `Q5_K_M`, `Q6_K` and `Q8_0`.
- Known faults: Phi-3.5 mini and Qwen3-8B generate far too slowly with one chat, and Phi-3.5 mini fails on
  prompts of about 4,000 tokens and more (see the README).
