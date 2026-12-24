# Security

Report vulnerabilities privately, through GitHub's private vulnerability reporting on this repository. Please do
not open a public issue for something exploitable. We aim to acknowledge a report within 7 days and to agree a fix
window before any public write-up.

## In scope

- **A request or a model file that crashes the server**, reads or writes outside its memory, or makes it use
  memory without bound.
- **Memory safety.** `unsafe` exists only in `crates/mylodon-kernels`, the crate that launches work on the GPU. An
  out-of-bounds device access reachable from the public API is a vulnerability.
- **Supply chain.** `cargo deny check` enforces `deny.toml`: no copyleft licence, no unknown git source, no crate
  that compiles C.
- **Run-time loading.** Only the GPU driver (`libcuda` / `nvcuda.dll`, or the Vulkan loader in a `vulkan` build) is
  loaded dynamically. Any other library
  resolved at run time is a defect.

## What Mylodon does not do

`mylodon serve` has no login and no TLS. It listens on `127.0.0.1` unless `--host` says otherwise; anyone who can
reach the port can use the model. Put an authenticating proxy in front of it before exposing it.

It has not had a security audit yet.
