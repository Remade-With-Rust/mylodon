//! `mylodon` end to end on a GGUF: a streamed reply, a second turn, a tool call, a stop string
//! and a cancelled reply.
//!
//! ```text
//! cargo run --release -p mylodon --features cuda --example chat -- <model.gguf> [cache dir]
//! ```

use std::io::Write as _;
use std::time::Instant;

use mylodon::{Event, Finish, Message, Model, Options, Request};

// The house allocator, declared by the deliverable (never by the library).
#[global_allocator]
static ALLOC: mylodon_alloc::HouseAllocator = mylodon_alloc::house_allocator();

fn user(text: &str) -> Message {
    Message { role: "user".to_owned(), content: text.to_owned() }
}

/// Run one request, printing its text as it streams; the completion.
fn run(
    model: &Model,
    label: &str,
    request: Request,
    cancel_after: Option<usize>,
) -> Result<mylodon::Completion, String> {
    println!("--- {label}");
    let mut pieces = 0usize;
    for event in model.chat(request) {
        match event {
            Event::Text(piece) => {
                print!("{piece}");
                let _ = std::io::stdout().flush();
                pieces += 1;
                if cancel_after == Some(pieces) {
                    model.cancel();
                }
            }
            Event::Done(done) => {
                let steps = u32::try_from(done.completion_tokens.saturating_sub(1)).unwrap_or(u32::MAX);
                println!(
                    "\n[{:?}: prompt {} tokens, {} generated, first token {:.0} ms, {:.1} tok/s, {} tool call(s)]",
                    done.finish,
                    done.prompt_tokens,
                    done.completion_tokens,
                    done.first_token.as_secs_f64() * 1e3,
                    f64::from(steps) / done.decode.as_secs_f64().max(1e-9),
                    done.tool_calls.len()
                );
                return Ok(done);
            }
            Event::Failed(why) => return Err(why),
        }
    }
    Err("the stream closed without a completion".to_owned())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let gguf = std::path::PathBuf::from(args.next().ok_or("usage: chat <model.gguf> [cache dir]")?);
    let options = Options { cache_dir: args.next().map(Into::into), ..Options::default() };
    let started = Instant::now();
    let model = Model::open(&gguf, &options)?;
    println!("opened in {:.1} s", started.elapsed().as_secs_f64());

    // A plain turn, then a second that needs the first (the cache holds the conversation).
    let mut history = vec![user("My name is Ada and my dog is called Biscuit. Say hello in one short sentence.")];
    let mut request =
        Request { temperature: 0.0, thinking: Some(false), max_tokens: 60, ..Request::new(history.clone()) };
    let first = run(&model, "turn 1", request.clone(), None)?;
    history.push(Message { role: "assistant".to_owned(), content: first.text });
    history.push(user("What is my dog called? One short sentence."));
    request.messages = history;
    let second = run(&model, "turn 2", request.clone(), None)?;
    if !second.content.contains("Biscuit") {
        return Err(format!("turn 2 should recall the first turn: {:?}", second.content));
    }

    // A tool offered: the reply is one parsed call.
    let tools = r#"[{"type":"function","function":{"name":"get_weather","description":"Get the current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;
    request.messages = vec![user("What is the weather in Paris right now?")];
    request.tools = Some(tools.to_owned());
    let called = run(&model, "a tool call", request.clone(), None)?;
    match called.tool_calls.as_slice() {
        [call] if call.name == "get_weather" => println!("parsed: {} {}", call.name, call.arguments),
        other => return Err(format!("expected one get_weather call, got {other:?}")),
    }

    // A stop string: the reply ends before it, and none of it is streamed.
    request.tools = None;
    // (The model writes "1,2,3" or "1, 2, 3": both forms of the boundary are given.)
    request.messages = vec![user("Count from 1 to 20, separated by commas.")];
    request.stop = vec![", 7".to_owned(), ",7".to_owned()];
    let stopped = run(&model, "a stop string (\",7\" or \", 7\")", request.clone(), None)?;
    if stopped.finish != Finish::StopString || stopped.text.contains('7') || !stopped.text.ends_with('6') {
        return Err(format!("the stop string was not honoured: {:?} {:?}", stopped.finish, stopped.text));
    }

    // Cancelled from outside after a few pieces.
    request.stop.clear();
    request.max_tokens = 400;
    request.messages = vec![user("Write a long story about a lighthouse keeper.")];
    let cancelled = run(&model, "cancelled after 10 pieces", request.clone(), Some(10))?;
    if cancelled.finish != Finish::Cancelled || cancelled.completion_tokens >= 400 {
        return Err(format!(
            "the cancel was not honoured: {:?}, {} tokens",
            cancelled.finish, cancelled.completion_tokens
        ));
    }

    // The engine still answers after a cancel (the cache was left consistent).
    request.max_tokens = 30;
    request.messages = vec![user("What is the capital of France? One short sentence.")];
    let after = run(&model, "after the cancel", request, None)?;
    if !after.content.contains("Paris") {
        return Err(format!("the reply after a cancel: {:?}", after.content));
    }
    println!("--- MYLODON example: every check passed");
    Ok(())
}
