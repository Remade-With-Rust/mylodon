//! `mylodon serve <model.gguf>`: the model behind `OpenAI`'s chat-completions API.
//!
//! ```text
//! mylodon serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--sessions 4] [--max-seq 4096] [--cache-dir DIR] [--name NAME] [--prefix-chunk 512]
//! ```
//!
//! Without `--sessions`, 4 replies at once, or as many as the card has room for.
//!
//! `--prefix-chunk` (default 512, 0 off): deterministic prefix reuse. A later turn keeps the whole
//! 512-token passes its conversation shares, and every reply is the one its conversation gets cold.

use std::sync::Arc;

#[global_allocator]
static ALLOC: mylodon_alloc::HouseAllocator = mylodon_alloc::house_allocator();

const USAGE: &str = "usage: mylodon serve <model.gguf> [--host 127.0.0.1] [--port 8080] [--sessions 4] [--max-seq 4096] [--cache-dir DIR] [--name NAME] [--prefix-chunk 512]";

fn main() {
    if let Err(e) = run() {
        eprintln!("mylodon: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    if std::env::args().skip(1).any(|a| a == "--help" || a == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    if std::env::args().nth(1).is_some_and(|a| a == "--version" || a == "-V") {
        println!("mylodon {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if args.next().as_deref() != Some("serve") {
        return Err(USAGE.to_owned());
    }
    let gguf = args.next().ok_or(USAGE)?;
    let (mut host, mut port, mut name) = ("127.0.0.1".to_owned(), 8080u16, None);
    let mut options =
        mylodon::Options { sessions: 4, fewer_sessions: true, prefix_chunk: 512, ..mylodon::Options::default() };
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag}: a value is required\n{USAGE}"))?;
        let bad = |e: &dyn std::fmt::Display| format!("{flag} {value}: {e}");
        match flag.as_str() {
            "--host" => host = value,
            "--port" => port = value.parse().map_err(|e| bad(&e))?,
            "--sessions" => {
                options.sessions = value.parse().map_err(|e| bad(&e))?;
                options.fewer_sessions = false;
            }
            "--max-seq" => options.max_seq = value.parse().map_err(|e| bad(&e))?,
            "--cache-dir" => options.cache_dir = Some(value.into()),
            "--name" => name = Some(value),
            "--prefix-chunk" => options.prefix_chunk = value.parse().map_err(|e| bad(&e))?,
            _ => return Err(format!("unknown flag {flag}\n{USAGE}")),
        }
    }
    let path = std::path::Path::new(&gguf);
    let name = name
        .unwrap_or_else(|| path.file_stem().map_or_else(|| "model".to_owned(), |s| s.to_string_lossy().into_owned()));
    mylodon::on_notice(|text| eprintln!("mylodon: {text}"));
    let model = Arc::new(mylodon::Model::open(path, &options)?);
    let listener = std::net::TcpListener::bind((host.as_str(), port)).map_err(|e| format!("{host}:{port}: {e}"))?;
    eprintln!(
        "mylodon: {name} on http://{host}:{port}/v1 ({} at once, {} positions each, prefix reuse {}, {})",
        model.sessions(),
        model.max_seq(),
        mylodon::prefix_chunk().map_or_else(|| "off".to_owned(), |c| format!("in passes of {c}")),
        model.memory().card
    );
    mylodon::serve::serve(&model, &name, &listener)
}
