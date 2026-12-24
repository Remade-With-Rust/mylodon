[![CI](https://github.com/Remade-With-Rust/mylodon/actions/workflows/ci.yml/badge.svg)](https://github.com/Remade-With-Rust/mylodon/actions)
[![license](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![remade with rust](https://img.shields.io/badge/remade--with--rust-portfolio-orange.svg)](https://github.com/Remade-With-Rust)

### In the wild

> [Emptyhand](https://github.com/Remade-With-Rust/emptyhand), the Remade With Rust agent harness, runs on
> `mylodon serve` as its local model server: it reads the context window from `/v1/models`, compacts on
> Mylodon's context-full error, and with its MCP tools offered as native tools (its default) every tool call
> is held to the tool's schema by Mylodon's grammar.

# Mylodon

## A GGUF model server for NVIDIA GPUs, remade in Rust. Vulkan is experimental.

**One binary, OpenAI's chat-completions API, your GGUF file.** Streaming, tool calls that cannot be
malformed, JSON-schema output, many chats at once, and every batched reply identical to the same reply
generated alone. No C toolchain, no Python, no CUDA toolkit: the GPU driver is loaded at run time and the
kernels are compiled in.

```sh
cargo install --git https://github.com/Remade-With-Rust/mylodon --tag v0.2.0 --locked mylodon-serve
mylodon serve Qwen3-4B-Q4_K_M.gguf --port 8080
```

The first start after installing takes a minute or more, while the NVIDIA driver compiles the kernels for your
card; later starts take seconds, plus the time to read the model from disk.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model": "Qwen3-4B-Q4_K_M", "messages": [{"role": "user", "content": "Hello"}]}'
```

## Measured against llama.cpp

We publish where Mylodon loses as well as where it wins. Every number below is from one overnight run on one
laptop, and fixing the losses is the work for the next releases.

**The machine:** an RTX 4060 Laptop GPU (8 GB, driver 616.64) and an Intel Core i7-14650HX, on Windows 11.
**The opponent:** llama.cpp b13368, its official Windows CUDA build, with the same GGUF files, the same
prompts and the same limits on chats and context. mistral.rs v0.9.5 does not build on Windows as released
(two Linux-only calls), so it is not in this run; it will be added.
**The method:** 15 runs an engine for one chat, 6 for first token, 5 for chats at once, 3 for the agent loop and loading, and
1 for JSON schema and GSM8K. The tables give the median, with the least and
most in brackets. About half the tests (153 of 294) were disturbed at every try: 150 by the card slowing for
heat, 11 by other programs using the CPU (8 by both). Heat hit both engines, in 77 of Mylodon's 147 tests and 73
of llama.cpp's, but not equally: Mylodon's median test ran slowed for 4.4% of its time, llama.cpp's for 2.0%.
"Mylodon / llama.cpp" is a speed ratio for tokens per second and a time ratio for milliseconds: above 1.00x is
better for tok/s and worse for ms.

### Where it stands

The comparison with llama.cpp was made on v0.1.0. Since then:

- **v0.1.2:** several chats at once are faster in Q5_K_M and Q8_0 and on Phi-3.5, long prompts are faster on
  Phi-3.5 and Gemma 3, and most files take less card memory.
- **v0.1.3:** long prompts are faster on every family, and Q6_K replies are faster.
- **v0.2.0:** models with separate input and output word tables (Llama 3.1 8B, Qwen3-8B, Mistral 7B, Phi-3.5)
  take up to 1.2 GB less host memory in Q4_K_M, agents on one session no longer have their conversation read
  again at each tool request, and there is an experimental Vulkan build.

Of these, only v0.1.2's chats at once have been run against llama.cpp again: the same laptop and llama.cpp build,
2 runs each, every test disturbed by heat or other programs. Read them as rough:

| Chats at once: tok/s, v0.1.2 | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| Qwen3-4B Q5_K_M, 4 chats | 225.3 | 234.3 | 0.96x |
| Qwen3-4B Q5_K_M, 16 chats | 589.4 | 552.0 | 1.07x |
| Qwen3-4B Q8_0, 8 chats | 274.0 | 280.5 | 0.98x |
| Phi-3.5 mini Q4_K_M, 8 chats | 476.8 | 426.1 | 1.12x |

Gemma 3's chats still take turns, and stay far behind. A full new comparison will follow. The
[changelog](CHANGELOG.md) has the details.

In v0.1.0's comparison:

- **Answers are as good:** GSM8K scores are level on every model (within 3 of 200), and every JSON-schema
  reply was valid, 300 of 300 on every model.
- **Level on Qwen3-4B Q4_K_M and Llama 3.2 3B:** one chat at 0.92-0.96x of llama.cpp's speed, 8 and 16 chats at
  once level or ahead (Llama 3.2 3B: 1.04x at 8 chats, 1.02x at 16).
- **Behind on many chats at once with Q5_K_M and Q8_0** (0.35x at 16 chats on Q5_K_M), and with Gemma 3 and
  Phi-3.5, whose chats took turns rather than share a step (Gemma 3's still do).
- **Behind on long prompts:** first token 1.2-1.5x slower from 512 tokens up, 2-5x on Gemma 3 and Phi-3.5.
- **Behind on later agent turns:** a cached conversation is reused in 512-token blocks, so the second turn
  onwards starts 2.5-3.8x later than llama.cpp's.
- **More card memory:** 1.1-1.7x llama.cpp's for one chat of 4,096 tokens.

### Known faults in v0.1.0, the version measured here

Both are fixed in v0.1.1; the tables below are v0.1.0's.

- **Phi-3.5 mini and Qwen3-8B with one chat** generate far slower than they should (14.5 and 9.2 tok/s, against
  82 and 38 tok/s for the same model in the concurrent test), and slower still after a long prompt.
- **Phi-3.5 mini fails on prompts of about 4,000 tokens and more** with `launch geometry out of range`.

### The numbers

| Qwen3-4B Q4_K_M | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| one chat: decode tok/s | 78.7 (76.2-78.8) | 82.3 (77.6-82.5) | 0.96x |
| 4 chats at once: tok/s | 263.0 (262.4-263.3) | 268.9 (266.4-271.8) | 0.98x |
| 16 chats at once: tok/s | 661.7 (660.3-663.4) | 662.1 (654.3-673.7) | 1.00x |
| ~512-token prompt: first token ms | 233.9 (223.9-238.4) | 149.3 (131.5-157.2) | 1.57x |
| ~8000-token prompt: first token ms | 3,869.3 (3,829.2-3,886.7) | 2,807.9 (2,710.6-2,938.8) | 1.38x |
| agent loop, 12 turns: s | 14.75 (14.56-14.85) | 12.14 (12.04-12.17) | 1.22x |
| JSON schema: tok/s | 172.6 | 229.1 | 0.75x |
| GSM8K: right of 200 | 170 | 170 | level |
| card memory, one chat of 4,096: MiB | 4,283 | 3,145 | 1.36x |

| One chat, short prompt: decode tok/s | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| Qwen3-4B Q5_K_M | 69.5 | 72.7 | 0.96x |
| Qwen3-4B Q8_0 | 49.8 | 53.6 | 0.93x |
| Llama 3.2 3B Q4_K_M | 98.9 | 107.1 | 0.92x |
| Gemma 3 4B Q4_K_M | 42.1 | 80.8 | 0.52x |
| Phi-3.5 mini Q4_K_M | 14.5 (fault above) | 90.5 | 0.16x |
| Qwen3-8B Q4_K_M | 9.2 (fault above) | 48.9 | 0.19x |

| Chats at once: tok/s (most the card holds) | Mylodon | llama.cpp | Mylodon / llama.cpp |
|---|---:|---:|---:|
| Qwen3-4B Q5_K_M, 16 chats | 215.7 | 613.7 | 0.35x |
| Qwen3-4B Q8_0, 8 chats | 192.6 | 319.5 | 0.60x |
| Llama 3.2 3B Q4_K_M, 16 chats | 851.3 | 835.0 | 1.02x |
| Gemma 3 4B Q4_K_M, 16 chats | 40.3 | 559.7 | 0.07x |
| Phi-3.5 mini Q4_K_M, 8 chats | 81.0 | 451.2 | 0.18x |
| Qwen3-8B Q4_K_M, 8 chats | 242.5 | 262.5 | 0.92x |

| GSM8K: right of 200 | Mylodon | llama.cpp |
|---|---:|---:|
| Qwen3-4B Q4_K_M / Q5_K_M / Q8_0 | 170 / 177 / 174 | 170 / 174 / 174 |
| Llama 3.2 3B Q4_K_M | 148 | 151 |
| Gemma 3 4B Q4_K_M | 167 | 169 |
| Phi-3.5 mini Q4_K_M | 161 | 159 |
| Qwen3-8B Q4_K_M | 183 | 184 |

The full run, every test on every model, is in [BENCHMARKS.md](BENCHMARKS.md).

**Every batched reply is the same bits as that reply generated alone:** batching changes speed, never
output.

## What it serves

- **Families:** Llama 3, Qwen3, Mistral, Gemma 3, Phi-3.5 and Phi-4-mini. The Phi files are served up to 4,096
  positions, whatever `--max-seq` asks for.
- **Files:** GGUF `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`; the quantised weights are read where the file holds
  them.
- **Cards:** NVIDIA with bf16 tensor cores (RTX 30 / 40 class, compute capability 8.0 and up), through the
  CUDA driver (11.4 or newer). Measured on Windows and on Linux under WSL2. Not RTX 20-series, or a CPU.
- **Other cards, through Vulkan:** experimental, and a build option; see below.

## Vulkan (experimental)

```sh
# Vulkan only, for a machine without an NVIDIA card:
cargo install --git https://github.com/Remade-With-Rust/mylodon --tag v0.2.0 --locked mylodon-serve --no-default-features --features vulkan
# Both; `MYLODON_GPU=vulkan` then picks Vulkan where CUDA would run:
cargo install --git https://github.com/Remade-With-Rust/mylodon --tag v0.2.0 --locked mylodon-serve --features vulkan
```

- **Tested on one card:** an RTX 4060 Laptop GPU, on Windows. **AMD cards have not been tried**, and may be
  refused or slow. If you have one, an issue with what `mylodon serve` printed helps.
- **Intel cards are refused:** the kernels give wrong answers on them.
- **A card we have not tested has to answer a known question** before the server starts. If the answer is
  wrong, the server stops and says so.
- **Files:** the families and the four formats above. Anything else is refused before it loads.
- **Mostly slower than CUDA on the same card,** measured with one chat on the RTX 4060:
  - Replies in `Q4_K_M` run from level (Llama 3.1 8B, Mistral 7B, Qwen3-8B) to about 20% slower (Llama 3.2 1B).
    Gemma 3 1B runs at under a third of the speed.
  - Replies on Qwen3-4B are about 7% slower in `Q6_K` and 16% slower in `Q5_K_M`; on Llama 3.2 1B in `Q8_0` they
    run at half the speed.
  - Prompts of about 200 tokens are level in `Q4_K_M` and `Q6_K` on Llama, Qwen3 and Mistral, and up to 1.6 times
    slower on Phi and Gemma 3 4B. In `Q5_K_M` and `Q8_0` they take 3 to 4 times as long.
  - Prompts of 5,000 tokens and more take about 1.5 times as long on Qwen3-4B, and longer on Phi.
- **One reply at a time.** Several at once need CUDA in this release.
- **The first start compiles the kernels**, which can take a minute or more. They are then kept in
  `mylodon/vk-cache` under your user cache folder, or in `MYLODON_VK_CACHE_DIR`.
- **The first prompt after a start can take several seconds** on a newly installed build (3 to 8 s measured on
  Qwen3-4B); from the second prompt it is at full speed.
- **With more than one card,** `MYLODON_VK_ADAPTER` picks one by part of its name.

## For agents

- **Tool calls that cannot be malformed.** Under `tool_choice: "auto"`, a call the model opens is held to the
  tool's JSON Schema from `<tool_call>` to its end, while its text and its choice to call stay free. A tool
  whose schema makes no grammar is held to its name and a JSON object, and each reply says which tools are
  which (`"mylodon": {"tools_held", "tools_loose"}`). `MYLODON_TOOL_GRAMMAR=0` turns this off.
- **Which models call tools on their own:** those that write `<tool_call>` blocks, the Qwen3 family. In this
  release another family's own call format (Llama 3's, for one) comes back as plain text, not as `tool_calls`.
  With `tool_choice` `"required"` or a named tool, the grammar writes the call for the other families too.
- **History comes back as the model wrote it.** A call's `arguments` are the model's own JSON text (its key
  order, its spacing), and a conversation sent back is written in the model's own form, so the cached prefix
  holds across turns.
- **The window is told, not guessed:** `/v1/models` carries `context_length`; a conversation past it is
  refused with `"code": "context_length_exceeded"`, never cut.
- **`--sessions N`** replies at once, each with its own KV cache. Without it, 4, or as many as the card has
  room for. Gemma 3's replies take turns rather than share a step, so several chats are no faster than one; a
  later turn reuses its conversation's cache in whole 512-token blocks (`--prefix-chunk`).

## Built to be depended on

- **Permissive licence:** MIT OR Apache-2.0. No GPL, no LGPL, no C in the build.
- **No panic from a request:** out-of-range and non-finite values are refused before anything is queued,
  and a fault inside the engine becomes that request's error with the server still serving.
- **A machine that cannot run it is told so** before anything loads: no driver, a card too old, a driver
  too old, or a model too big for the card's free memory, with what it needs.
- **Put a proxy in front of it.** `mylodon serve` listens on `127.0.0.1` by default and has no login and no
  TLS of its own.

## As a library

Mylodon stands on three forks with fixes that are not upstream, and cargo does not apply a dependency's
patches. A program that uses the library repeats them in its own workspace:

```toml
[dependencies]
mylodon = { git = "https://github.com/Remade-With-Rust/mylodon", tag = "v0.2.0", features = ["cuda"] }

[patch.crates-io]
serde_json = { git = "https://github.com/Remade-With-Rust/rusty_json_turbo", branch = "master" }
tokenizers = { git = "https://github.com/Remade-With-Rust/tokenizers", branch = "v0.22-rusty-expressions" }
minijinja = { git = "https://github.com/Remade-With-Rust/minijinja", branch = "v2.24-size-limit" }
minijinja-contrib = { git = "https://github.com/Remade-With-Rust/minijinja", branch = "v2.24-size-limit" }
```

```rust
let model = mylodon::Model::open(std::path::Path::new("Qwen3-4B-Q4_K_M.gguf"), &mylodon::Options::default())?;
let request = mylodon::Request::new(vec![mylodon::Message { role: "user".into(), content: "Hello".into() }]);
for event in model.chat(request) {
    match event {
        mylodon::Event::Text(piece) => print!("{piece}"),
        mylodon::Event::Done(done) => println!("\n{} tokens", done.completion_tokens),
        mylodon::Event::Failed(why) => return Err(why),
    }
}
```

The library declares no global allocator; a program chooses its own.

## What is in this repository

The whole engine and server in Rust, and the GPU kernels as the binary embeds them: compiled PTX
and SPIR-V (`kernels/`), and WGSL (`crates/mylodon-kernels/src/wgsl`). The compiled kernels' Rust source, the test suite and the benchmark tooling are developed
elsewhere and are not here.

## The Remade With Rust ecosystem

<!-- ORG BOILERPLATE — keep identical across repos -->

**Remade With Rust** is an initiative by **[Mata Network](https://www.mata.network/)**
to rebuild essential C and C++ tools in Rust — for the memory safety, the
predictable performance, and the freedom of a permissive license. Each project
is a reimplementation, not a fork: same wire protocols and file formats, new
code you can actually depend on.

We build the core to production grade and open-source it so the community can
extend it. No copyleft. No surprises. Just the tools we rely on, made faster and
safer.

| Project | What it is |
|---|---|
| 🎬 **[remade_ffmpeg_rs](https://github.com/Remade-With-Rust/remade_ffmpeg_rs)** | **Our FFmpeg alternative.** Drop-in `ffmpeg` and `ffprobe` binaries — demux → decode → filter → encode → mux, rebuilt as composable Rust crates with **zero GPL/LGPL**. Apache-2.0. `rusty_h264` is its H.264 codec. |
| 🧠 **[FFAI](https://github.com/Remade-With-Rust/FFAI)** | **Our sister project: media *for* AI.** "The AI media toolkit, remade with rust." Embedded ASR + TTS (**Mercury**), OCR (**Carmenta**) and vision-language captioning (**Argus**) behind an ffmpeg-style, swap-by-name architecture — no Python, no CUDA. MIT OR Apache-2.0. |
| 🌐 **[Mata Network](https://www.mata.network/)** | **The home page.** *"Stop sacrificing your privacy for convenience."* Sovereign, self-hostable privacy infrastructure — wallet & identity, password manager, contact manager, and a browser extension that stops information leaking as you browse. Remade With Rust is its open-source arm. |

→ All projects: **[github.com/Remade-With-Rust](https://github.com/Remade-With-Rust)**

<!-- /ORG BOILERPLATE -->

## License

MIT OR Apache-2.0, at your option. Third-party credits: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Hardening status

Not yet audited. The security audit is planned for a later release; until then, run Mylodon on machines and
networks you trust. Report a vulnerability as [SECURITY.md](SECURITY.md) says.
