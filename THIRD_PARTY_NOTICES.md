# Third-party notices

Mylodon's code is its own. These projects shaped parts of it and are credited here.

## Unsloth

- Source: https://github.com/unslothai/unsloth
- License: Apache-2.0
- The normalisation, rotary-embedding and activation kernels in `crates/mylodon-core` and `crates/mylodon-kernels`
  follow the formulas and argument lists of Unsloth's, rewritten in Rust.

## llama.cpp / ggml

- Source: https://github.com/ggml-org/llama.cpp
- License: MIT, Copyright (c) 2023-2026 The ggml authors
- The GGUF file format and the layouts of its quantised blocks (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`) are theirs. The
  reader and the products on those blocks are Mylodon's own.

The licences of the crates Mylodon depends on are in those crates; `deny.toml` lists the ones allowed.
