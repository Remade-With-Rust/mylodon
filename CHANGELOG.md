# Changelog

Mylodon follows semantic versioning. Below 1.0, a minor release (0.x) may change the command line, the HTTP
extensions or the library's API; a patch release (0.x.y) does not.

## 0.2.1 - 2026-12-30

- Fixed: the server kept working for clients that had left. A client that closes its connection is now noticed within
  about half a second, also while its request waits in line and while a reply that is not streamed is being made. A
  request whose client left while it waited is never started.
  A client that closes only its sending side counts as gone: keep both open until the reply has arrived.
- Fixed: one client could use up the server's memory. The first line and headers of a request are now held to 64 KB
  while they are read, and room for a body is taken as it arrives, not when its size is announced.
- Added: limits on connections. At most 256 are open at once, and one more is answered with status 503. A connection on
  which nothing is sent or taken for two minutes is closed.
- Fixed: a client that hung up before its connection was accepted could stop the server.
- Not covered: there is still no login and no limit per person, and a body sent slowly but steadily is waited for.
  Keep a proxy in front of a server that others can reach.
- Unchanged: kernels, speed and the words of replies.

## 0.2.0 - 2026-12-24

- Added: Vulkan, experimental, as a build option (`--features vulkan`). One reply at a time, on
  the same model families and file formats as CUDA, mostly slower than CUDA on the same card. Tested on one NVIDIA
  card; AMD cards have not been tried, and Intel cards are refused. A card we have not tested must answer a known
  question before the server starts. NVIDIA users stay on CUDA.
- Less host memory for `Q4_K_M` files whose input and output word tables are separate: about 1.2 GB less on
  Qwen3-8B, 1.05 GB on Llama 3.1 8B, 270 MB on Mistral 7B and 200 MB on Phi-3.5 mini. The input table is now read
  on the card as the file holds it, which takes 350, 300, 75 and 55 MB of card memory. Where the card has no room
  to spare for it, it stays in host memory as before, so a model that fitted still fits.
- Faster: agents on one session (`--sessions 1`). A request that offers tools or asks for JSON now keeps the
  conversation the card already holds, where it used to read it all again. On Qwen3-4B at about 5,000 tokens the wait
  before an answer went from 2.1 s to between 0.3 and 0.5 s, with the same replies.
- Faster: one chat on Phi-3.5 mini in `Q4_K_M`, by about 6% on an RTX 4060 Laptop GPU.
- Unchanged: through CUDA, replies are 0.1.3's, word for word, in every check.

## 0.1.3 - 2026-12-20

- Faster: long prompts, on every family. Prompts of 512 tokens and more run their matrix products on half-precision
  sums, added into full-precision ones every 32 terms. If a sum ever overflows, the server says so, runs that
  prompt again on the earlier path and stays on it until it is restarted.
- Faster: long prompts again, with no change to a reply: less memory traffic between a product's parts, and the
  work left over at its end shared out over the idle cores.
- Faster: prompts of about 200 to 510 tokens in `Q4_K_M`, `Q5_K_M` and `Q6_K`.
- Faster: replies in `Q6_K`, for one chat and for several.
- Faster: prompts of 13 to 16 tokens in `Q4_K_M`.
- Added: `mylodon --version`.
- Changed: replies to prompts of 512 tokens and more, and in `Q4_K_M` to those of 13 to 16 tokens, can be worded
  differently from 0.1.2's. On Qwen3-4B, scores on GSM8K questions with worked examples in front are level.

## 0.1.2 - 2026-12-18

- Faster: several chats at once in `Q5_K_M` and `Q8_0`, whose weights now take the products `Q4_K_M` had (#3).
- Faster: Phi-3.5's chats share a step rather than take turns (#4; Gemma 3's still take turns).
- Faster: long prompts on Phi-3.5 and Gemma 3, whose attention now runs on the tensor cores, Gemma's sliding
  window included (#6).
- Less card memory: a word table stored as `Q6_K` and shared with the output layer (most `Q4_K_M`, `Q5_K_M` and
  `Q6_K` files) is read as the file holds it, not expanded beside it. The replies are the same (#7).
- Fixed: a server could say it was up with more sessions than the card had room for, and then fail every request.
  It now opens them first, with as many as fit, and an exact `--sessions` that does not fit is refused at startup.
- Added: `/stats` lists what ran on a slower path than the engine has, and why (`slow_paths`).
- Changed: replies in `Q5_K_M` and `Q8_0`, and from Phi-3.5 and Gemma 3, can differ from 0.1.1's, as these paths
  round differently. Scores on 200 GSM8K questions are level.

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
