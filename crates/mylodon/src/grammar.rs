//! Constrained output (M6): a reply that is valid JSON for a schema, or a tool call, by
//! construction. The schema (JSON, as the caller writes it: the public surface stays JSON) is
//! compiled to a small grammar; a byte-level pushdown recognizer follows the reply as it is
//! generated; before each token the vocabulary is walked as a trie of the tokens' bytes, every
//! token the recognizer would refuse is masked out of the logits, and a stop token is allowed only
//! once the value is complete. The masks are kept per recognizer state, and kept on disk between
//! runs in `oxicode` (an internal format: the house's binary wire, never a public one).

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use oxicode::{Decode, Encode};
use serde_json::Value;

/// The most whitespace bytes in a row the recognizer takes (a reply cannot stall in spaces).
const WS_MAX: u8 = 32;
/// Line breaks only among a run's first bytes (a break, or a blank line, then its indentation): held
/// to valid JSON only, a small model filled the run with empty lines between every two tokens.
const BREAKS_MAX: u8 = 2;
/// Tabs only among the first of them, a token each where a run of spaces is one.
const TABS_MAX: u8 = 8;
/// The most digits a number may have (a reply cannot stall in one).
const DIGITS_MAX: u8 = 24;
/// The deepest `$ref` chain followed while compiling (a schema cannot loop the compiler).
const REF_DEPTH: usize = 16;
/// The most nodes a schema compiles to.
const NODES_MAX: usize = 4096;
/// The recognizer's rules' version: a mask file written under other rules is not read.
const RULES: u32 = 4;

/// A compiled grammar's node.
#[derive(Debug, Clone)]
enum Node {
    /// Any JSON value.
    Any,
    /// An object: properties in this order (each its key literal, its value's node, whether it
    /// is required), and `open` for any other keys (any values).
    Object { props: Vec<(u32, u32, bool)>, open: bool },
    /// An array of `items`, `min..=max` of them.
    Array { items: u32, min: u32, max: u32 },
    /// A string of `min..=max` bytes.
    Str { min: u32, max: u32 },
    /// A number (an integer only, with `integer`).
    Number { integer: bool },
    /// One of these literals (an enum, a const, `true` / `false` / `null`).
    Lit(Vec<u32>),
    /// One of these values.
    Union(Vec<u32>),
    /// These values one after another (a tool call's wrapper and its object).
    Seq(Vec<u32>),
}

/// A grammar: its nodes and literals, and the root.
#[derive(Debug)]
pub struct Grammar {
    nodes: Vec<Node>,
    lits: Vec<Vec<u8>>,
    root: u32,
}

const ANY: u32 = 0;
const ANY_OBJ: u32 = 1;
const ANY_ARR: u32 = 2;

impl Grammar {
    fn base() -> Self {
        let mut g = Self {
            nodes: vec![
                Node::Any,
                Node::Object { props: Vec::new(), open: true },
                Node::Array { items: ANY, min: 0, max: u32::MAX },
            ],
            lits: Vec::new(),
            root: ANY,
        };
        let _ = (g.lit(b"true"), g.lit(b"false"), g.lit(b"null"));
        g
    }

    fn lit(&mut self, bytes: &[u8]) -> u32 {
        if let Some(i) = self.lits.iter().position(|l| l == bytes) {
            return u32::try_from(i).unwrap_or(u32::MAX);
        }
        self.lits.push(bytes.to_vec());
        u32::try_from(self.lits.len() - 1).unwrap_or(u32::MAX)
    }

    fn node(&mut self, n: Node) -> Result<u32, String> {
        if self.nodes.len() >= NODES_MAX {
            return Err(format!("the schema is too large (more than {NODES_MAX} parts)"));
        }
        self.nodes.push(n);
        Ok(u32::try_from(self.nodes.len() - 1).unwrap_or(u32::MAX))
    }

    /// Any JSON object (`response_format: json_object`).
    #[must_use]
    pub fn json_object() -> Self {
        let mut g = Self::base();
        g.root = ANY_OBJ;
        g
    }

    /// The JSON `schema` (a JSON Schema subset: `type` object / array / string / number /
    /// integer / boolean / null, `properties`, `required`, `additionalProperties`, `items`,
    /// `minItems` / `maxItems`, `minLength` / `maxLength`, `enum`, `const`, `anyOf` / `oneOf`,
    /// local `$ref`s). Object properties in any order, each at most once, every required one
    /// before the object closes; with `additionalProperties` absent or false no other keys; at
    /// most 64 properties an object.
    ///
    /// # Errors
    /// A schema that does not parse or uses what this subset does not hold, as text.
    pub fn json_schema(schema: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(schema).map_err(|e| format!("the schema is not JSON: {e}"))?;
        let mut g = Self::base();
        g.root = g.compile(&v, &v, 0)?;
        Ok(g)
    }

    /// A tool call in Qwen's form (`<tool_call>\n{"name": …, "arguments": …}\n</tool_call>`) for one
    /// of `tools` (the text of a JSON array of function signatures, `{"type": "function",
    /// "function": {"name", "parameters"}}`), or for `only` among them.
    ///
    /// # Errors
    /// Tools that do not parse, no tool (or no tool named `only`), as text.
    pub fn tool_call(tools: &str, only: Option<&str>) -> Result<Self, String> {
        Self::tool_call_with(tools, only, None)
    }

    /// [`Self::tool_call`] for every tool, a tool whose parameters make no grammar held loosely (its
    /// name, and any JSON object as its arguments) where the strict one refuses the tools: the
    /// grammar, and the tools held to their schemas and those held loosely, each with why.
    ///
    /// # Errors
    /// Tools that do not parse, or name no tool, as text.
    pub fn tool_call_loose(tools: &str) -> Result<(Self, ToolHold), String> {
        let mut hold = ToolHold::default();
        let g = Self::tool_call_with(tools, None, Some(&mut hold))?;
        Ok((g, hold))
    }

    fn tool_call_with(tools: &str, only: Option<&str>, mut loose: Option<&mut ToolHold>) -> Result<Self, String> {
        let v: Value = serde_json::from_str(tools).map_err(|e| format!("the tools are not JSON: {e}"))?;
        let list = v.as_array().ok_or("the tools are not a JSON array")?;
        let mut g = Self::base();
        let mut alts = Vec::new();
        for t in list {
            let f = t.get("function").unwrap_or(t);
            let Some(name) = f.get("name").and_then(Value::as_str) else { continue };
            if only.is_some_and(|o| o != name) {
                continue;
            }
            let params = f.get("parameters").cloned().unwrap_or_else(|| serde_json::json!({"type": "object"}));
            let args = match (g.compile(&params, &params, 0), loose.as_deref_mut()) {
                (Ok(args), hold) => {
                    if let Some(h) = hold {
                        h.held.push(name.to_owned());
                    }
                    args
                }
                (Err(why), Some(h)) => {
                    h.loose.push((name.to_owned(), why));
                    let any = serde_json::json!({"type": "object"});
                    g.compile(&any, &any, 0)?
                }
                (Err(why), None) => return Err(why),
            };
            let name_lit = g.lit(serde_json::to_string(name).map_err(|e| e.to_string())?.as_bytes());
            let name_node = g.node(Node::Lit(vec![name_lit]))?;
            let (kn, ka) = (g.lit(br#""name""#), g.lit(br#""arguments""#));
            alts.push(g.node(Node::Object { props: vec![(kn, name_node, true), (ka, args, true)], open: false })?);
        }
        if alts.is_empty() {
            return Err(match only {
                Some(o) => format!("no tool named {o:?}"),
                None => "no tools to call".to_owned(),
            });
        }
        let (open, close) = (g.lit(b"<tool_call>\n"), g.lit(b"\n</tool_call>"));
        let (o, c) = (g.node(Node::Lit(vec![open]))?, g.node(Node::Lit(vec![close]))?);
        let body = if alts.len() == 1 { alts[0] } else { g.node(Node::Union(alts))? };
        g.root = g.node(Node::Seq(vec![o, body, c]))?;
        Ok(g)
    }

    fn compile(&mut self, v: &Value, root: &Value, depth: usize) -> Result<u32, String> {
        if depth > REF_DEPTH {
            return Err("the schema's $refs go too deep".to_owned());
        }
        let Some(o) = v.as_object() else {
            return match v {
                Value::Bool(true) => Ok(ANY),
                _ => Err("a schema is an object (or true)".to_owned()),
            };
        };
        if let Some(r) = o.get("$ref").and_then(Value::as_str) {
            let path = r.strip_prefix("#/").ok_or_else(|| format!("only local $refs: {r}"))?;
            let mut at = root;
            for part in path.split('/') {
                at = at.get(part).ok_or_else(|| format!("$ref {r} names nothing"))?;
            }
            return self.compile(at, root, depth + 1);
        }
        let literal = |g: &mut Self, x: &Value| -> Result<u32, String> {
            let text = serde_json::to_string(x).map_err(|e| e.to_string())?;
            Ok(g.lit(text.as_bytes()))
        };
        if let Some(c) = o.get("const") {
            let l = literal(self, c)?;
            return self.node(Node::Lit(vec![l]));
        }
        if let Some(e) = o.get("enum").and_then(Value::as_array) {
            let ls = e.iter().map(|x| literal(self, x)).collect::<Result<Vec<_>, _>>()?;
            if ls.is_empty() {
                return Err("an empty enum".to_owned());
            }
            return self.node(Node::Lit(ls));
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(alts) = o.get(key).and_then(Value::as_array) {
                let ns = alts.iter().map(|a| self.compile(a, root, depth + 1)).collect::<Result<Vec<_>, _>>()?;
                return self.node(Node::Union(ns));
            }
        }
        let count = |k: &str, d: u32| -> u32 {
            o.get(k).and_then(Value::as_u64).map_or(d, |n| u32::try_from(n).unwrap_or(u32::MAX))
        };
        let ty = match o.get("type") {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(ts)) => ts.iter().filter_map(Value::as_str).collect(),
            None if o.contains_key("properties") => vec!["object"],
            None if o.contains_key("items") => vec!["array"],
            None => return Ok(ANY),
            Some(_) => return Err("a type is a string or an array of them".to_owned()),
        };
        let mut alts = Vec::new();
        for t in ty {
            let n = match t {
                "object" => {
                    let required: Vec<&str> = o
                        .get("required")
                        .and_then(Value::as_array)
                        .map(|r| r.iter().filter_map(Value::as_str).collect())
                        .unwrap_or_default();
                    let mut props = Vec::new();
                    if let Some(ps) = o.get("properties").and_then(Value::as_object) {
                        for (name, sub) in ps {
                            let key = self.lit(serde_json::to_string(name).map_err(|e| e.to_string())?.as_bytes());
                            let node = self.compile(sub, root, depth + 1)?;
                            props.push((key, node, required.contains(&name.as_str())));
                        }
                    }
                    if props.len() > 64 {
                        return Err("an object of more than 64 properties".to_owned());
                    }
                    let open = matches!(o.get("additionalProperties"), Some(Value::Bool(true) | Value::Object(_)))
                        || (props.is_empty() && !o.contains_key("additionalProperties"));
                    Node::Object { props, open }
                }
                "array" => {
                    let items = match o.get("items") {
                        Some(i) => self.compile(i, root, depth + 1)?,
                        None => ANY,
                    };
                    Node::Array { items, min: count("minItems", 0), max: count("maxItems", u32::MAX) }
                }
                "string" => Node::Str { min: count("minLength", 0), max: count("maxLength", u32::MAX) },
                "integer" => Node::Number { integer: true },
                "number" => Node::Number { integer: false },
                "boolean" => Node::Lit(vec![self.lit(b"true"), self.lit(b"false")]),
                "null" => Node::Lit(vec![self.lit(b"null")]),
                other => return Err(format!("type {other:?} is not one this engine constrains")),
            };
            alts.push(self.node(n)?);
        }
        if alts.len() == 1 { Ok(alts[0]) } else { self.node(Node::Union(alts)) }
    }
}

/// One frame of a parse stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Encode, Decode)]
enum Frame {
    /// A value of `node` expected (after `ws` whitespace bytes).
    Value { node: u32, ws: u8 },
    /// Inside literal `lit`, `pos` bytes matched.
    Lit { lit: u32, pos: u32 },
    /// Inside a string (after its quote): `len` bytes (counted only where bounded), `esc` the
    /// escape's progress (1 after a backslash, 2..=5 the `\u` digits left plus one, 6 after `\uD`:
    /// no surrogate half, which no JSON reader takes alone).
    Str { len: u32, esc: u8, min: u32, max: u32 },
    /// Inside a number: its state and digits.
    Num { st: u8, integer: bool, digits: u8 },
    /// Inside an object: its node, the properties seen (a bit each), the one under way, the state,
    /// whether no member came yet, whitespace.
    Obj { node: u32, seen: u64, cur: u32, st: u8, first: bool, ws: u8 },
    /// Inside an array: its node, the values so far, the state, whitespace.
    Arr { node: u32, count: u32, st: u8, ws: u8 },
    /// A sequence: its node and the item under way.
    Seq { node: u32, idx: u32 },
}

// Object states.
const O_KEY: u8 = 0; // a key (or `}`) expected
const O_IN_KEY: u8 = 1; // the key's string under way
const O_COLON: u8 = 2;
const O_VALUE: u8 = 3; // the value under way
const O_AFTER: u8 = 4; // `,` or `}`
// Array states.
const A_OPEN: u8 = 0;
const A_AFTER: u8 = 1;
const A_COMMA: u8 = 2;

type Stack = Vec<Frame>;

/// A recognizer state: every parse still alive.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Encode, Decode)]
struct State(Vec<Stack>);

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\t' | b'\r')
}

/// Whether whitespace `b` may follow a run of `ws` bytes of it.
fn ws_goes_on(b: u8, ws: u8) -> bool {
    ws < match b {
        b'\n' | b'\r' => BREAKS_MAX,
        b'\t' => TABS_MAX,
        _ => WS_MAX,
    }
}

impl Grammar {
    fn start(&self) -> State {
        State(vec![vec![Frame::Value { node: self.root, ws: 0 }]])
    }

    /// `state` after byte `b` (no parse alive: empty).
    fn feed(&self, state: &State, b: u8) -> State {
        let mut out = Vec::new();
        for s in &state.0 {
            self.step(s.clone(), b, &mut out);
        }
        out.sort();
        out.dedup();
        State(out)
    }

    /// The parses of `stack` after `b`, pushed to `out`.
    #[allow(clippy::too_many_lines, reason = "one recognizer, one match")]
    fn step(&self, mut stack: Stack, b: u8, out: &mut Vec<Stack>) {
        let Some(&top) = stack.last() else { return };
        match top {
            Frame::Value { node, ws } => {
                // Whitespace is padding, or the value's own first byte (a literal that begins
                // with one: a tool call's closing line).
                if is_ws(b) && ws_goes_on(b, ws) {
                    let mut s = stack.clone();
                    s.pop();
                    s.push(Frame::Value { node, ws: ws + 1 });
                    out.push(s);
                }
                stack.pop();
                self.begin(stack, node, b, out);
            }
            Frame::Lit { lit, pos } => {
                let l = &self.lits[lit as usize];
                if l.get(pos as usize) == Some(&b) {
                    stack.pop();
                    if pos as usize + 1 == l.len() {
                        self.done(stack, out);
                    } else {
                        stack.push(Frame::Lit { lit, pos: pos + 1 });
                        out.push(stack);
                    }
                }
            }
            Frame::Str { len, esc, min, max } => {
                let bounded = max != u32::MAX || min > 0;
                let grow = |len: u32| if bounded { len + 1 } else { 0 };
                // A byte is taken only where the string can still end: an escape is begun only with
                // room left for its one byte.
                let room = !bounded || len < max;
                let next = match esc {
                    0 if b == b'"' => {
                        if !bounded || len >= min {
                            stack.pop();
                            self.done(stack, out);
                        }
                        return;
                    }
                    0 if b == b'\\' && room => Some((len, 1)),
                    0 if b == b'\\' || b < 0x20 => None,
                    0 => Some((grow(len), 0)),
                    1 if b"\"\\/bfnrt".contains(&b) => Some((grow(len), 0)),
                    1 if b == b'u' => Some((len, 2)),
                    2 if b == b'd' || b == b'D' => Some((len, 6)),
                    6 if (b'0'..=b'7').contains(&b) => Some((len, 4)),
                    2..=5 if b.is_ascii_hexdigit() => Some(if esc == 5 { (grow(len), 0) } else { (len, esc + 1) }),
                    _ => None,
                };
                if let Some((len, esc)) = next
                    && (!bounded || len <= max)
                {
                    stack.pop();
                    stack.push(Frame::Str { len, esc, min, max });
                    out.push(stack);
                }
            }
            Frame::Num { st, integer, digits } => {
                let digit = b.is_ascii_digit();
                let more = digits < DIGITS_MAX;
                let next = match (st, b) {
                    (0, b'0') => Some(1),
                    (0 | 2, _) if digit && more => Some(2),
                    // A fraction or exponent only with room for its digit.
                    (1 | 2, b'.') if !integer && more => Some(3),
                    (1 | 2 | 4, b'e' | b'E') if !integer && more => Some(5),
                    (3 | 4, _) if digit && more => Some(4),
                    (5, b'+' | b'-') => Some(6),
                    (5..=7, _) if digit && more => Some(7),
                    _ => None,
                };
                stack.pop();
                match next {
                    Some(st) => {
                        stack.push(Frame::Num { st, integer, digits: digits + u8::from(digit) });
                        out.push(stack);
                    }
                    // The number ends at a byte it cannot take (where it may end): the byte is
                    // its parent's.
                    None if matches!(st, 1 | 2 | 4 | 7) => {
                        let mut after = Vec::new();
                        self.done(stack, &mut after);
                        for s in after {
                            if !s.is_empty() {
                                self.step(s, b, out);
                            }
                        }
                    }
                    None => {}
                }
            }
            Frame::Obj { node, seen, cur, st, first, ws } => {
                let Node::Object { props, open } = &self.nodes[node as usize] else { return };
                let set = |stack: &mut Stack, f: Frame| {
                    stack.pop();
                    stack.push(f);
                };
                // Closed: the properties not seen yet may come; every required one seen, `}`.
                let unseen = |j: usize| seen >> j & 1 == 0;
                let candidates: Vec<usize> =
                    if *open { Vec::new() } else { (0..props.len()).filter(|&j| unseen(j)).collect() };
                let may_close = *open || props.iter().enumerate().all(|(j, p)| !p.2 || !unseen(j));
                if is_ws(b) && matches!(st, O_KEY | O_COLON | O_AFTER) {
                    if ws_goes_on(b, ws) {
                        set(&mut stack, Frame::Obj { node, seen, cur, st, first, ws: ws + 1 });
                        out.push(stack);
                    }
                    return;
                }
                match (st, b) {
                    (O_KEY, b'}') if first && may_close => {
                        stack.pop();
                        self.done(stack, out);
                    }
                    (O_KEY, b'"') if *open => {
                        set(&mut stack, Frame::Obj { node, seen, cur, st: O_IN_KEY, first, ws: 0 });
                        stack.push(Frame::Str { len: 0, esc: 0, min: 0, max: u32::MAX });
                        out.push(stack);
                    }
                    (O_KEY, b'"') => {
                        for j in candidates {
                            let mut s = stack.clone();
                            let cur = u32::try_from(j).unwrap_or(u32::MAX);
                            set(&mut s, Frame::Obj { node, seen, cur, st: O_IN_KEY, first, ws: 0 });
                            s.push(Frame::Lit { lit: props[j].0, pos: 1 });
                            out.push(s);
                        }
                    }
                    (O_COLON, b':') => {
                        let value = if *open { ANY } else { props[cur as usize].1 };
                        set(&mut stack, Frame::Obj { node, seen, cur, st: O_VALUE, first, ws: 0 });
                        stack.push(Frame::Value { node: value, ws: 0 });
                        out.push(stack);
                    }
                    (O_AFTER, b',') if *open || !candidates.is_empty() => {
                        set(&mut stack, Frame::Obj { node, seen, cur, st: O_KEY, first: false, ws: 0 });
                        out.push(stack);
                    }
                    (O_AFTER, b'}') if may_close => {
                        stack.pop();
                        self.done(stack, out);
                    }
                    _ => {}
                }
            }
            Frame::Arr { node, count, st, ws } => {
                let Node::Array { items, min, max } = &self.nodes[node as usize] else { return };
                if is_ws(b) {
                    if ws_goes_on(b, ws) {
                        stack.pop();
                        stack.push(Frame::Arr { node, count, st, ws: ws + 1 });
                        out.push(stack);
                    }
                    return;
                }
                match (st, b) {
                    (A_OPEN, b']') if *min == 0 => {
                        stack.pop();
                        self.done(stack, out);
                    }
                    (A_AFTER, b',') if count < *max => {
                        stack.pop();
                        stack.push(Frame::Arr { node, count, st: A_COMMA, ws: 0 });
                        out.push(stack);
                    }
                    (A_AFTER, b']') if count >= *min => {
                        stack.pop();
                        self.done(stack, out);
                    }
                    (A_OPEN, _) if *max > 0 => self.step(Self::push_item(stack, node, count, *items), b, out),
                    (A_COMMA, _) => self.step(Self::push_item(stack, node, count, *items), b, out),
                    _ => {}
                }
            }
            Frame::Seq { .. } => {}
        }
    }

    fn push_item(mut stack: Stack, node: u32, count: u32, items: u32) -> Stack {
        stack.pop();
        stack.push(Frame::Arr { node, count, st: A_AFTER, ws: 0 });
        stack.push(Frame::Value { node: items, ws: 0 });
        stack
    }

    /// A value of `node` begun by byte `b` on `stack`.
    fn begin(&self, mut stack: Stack, node: u32, b: u8, out: &mut Vec<Stack>) {
        match &self.nodes[node as usize] {
            Node::Any => match b {
                b'{' => self.begin(stack, ANY_OBJ, b, out),
                b'[' => self.begin(stack, ANY_ARR, b, out),
                b'"' => {
                    stack.push(Frame::Str { len: 0, esc: 0, min: 0, max: u32::MAX });
                    out.push(stack);
                }
                b'-' | b'0'..=b'9' => self.begin_num(stack, false, b, out),
                b't' | b'f' | b'n' => {
                    for l in [b"true".as_slice(), b"false", b"null"] {
                        if l[0] == b
                            && let Some(i) = self.lits.iter().position(|x| x == l)
                        {
                            let mut s = stack.clone();
                            s.push(Frame::Lit { lit: u32::try_from(i).unwrap_or(0), pos: 1 });
                            out.push(s);
                        }
                    }
                }
                _ => {}
            },
            Node::Object { .. } if b == b'{' => {
                stack.push(Frame::Obj { node, seen: 0, cur: 0, st: O_KEY, first: true, ws: 0 });
                out.push(stack);
            }
            Node::Array { .. } if b == b'[' => {
                stack.push(Frame::Arr { node, count: 0, st: A_OPEN, ws: 0 });
                out.push(stack);
            }
            Node::Str { min, max } if b == b'"' => {
                stack.push(Frame::Str { len: 0, esc: 0, min: *min, max: *max });
                out.push(stack);
            }
            Node::Number { integer } if b == b'-' || b.is_ascii_digit() => self.begin_num(stack, *integer, b, out),
            Node::Lit(ls) => {
                for &l in ls {
                    if self.lits[l as usize].first() == Some(&b) {
                        let mut s = stack.clone();
                        if self.lits[l as usize].len() == 1 {
                            self.done(s, out);
                        } else {
                            s.push(Frame::Lit { lit: l, pos: 1 });
                            out.push(s);
                        }
                    }
                }
            }
            Node::Union(alts) => {
                for &a in alts {
                    self.begin(stack.clone(), a, b, out);
                }
            }
            Node::Seq(items) => {
                if let Some(&first) = items.first() {
                    stack.push(Frame::Seq { node, idx: 0 });
                    self.begin(stack, first, b, out);
                }
            }
            _ => {}
        }
    }

    fn begin_num(&self, mut stack: Stack, integer: bool, b: u8, out: &mut Vec<Stack>) {
        let st = match b {
            b'-' => 0,
            b'0' => 1,
            _ => 2,
        };
        stack.push(Frame::Num { st, integer, digits: u8::from(b.is_ascii_digit()) });
        out.push(stack);
        let _ = self;
    }

    /// The frame on top of `stack` has finished its value: its parent goes on.
    fn done(&self, mut stack: Stack, out: &mut Vec<Stack>) {
        match stack.last().copied() {
            None => out.push(stack),
            Some(Frame::Obj { node, seen, cur, st, first, .. }) => {
                stack.pop();
                let f = if st == O_IN_KEY {
                    Frame::Obj { node, seen, cur, st: O_COLON, first, ws: 0 }
                } else {
                    let open = matches!(&self.nodes[node as usize], Node::Object { open: true, .. });
                    let seen = if open { seen } else { seen | 1 << cur };
                    Frame::Obj { node, seen, cur, st: O_AFTER, first: false, ws: 0 }
                };
                stack.push(f);
                out.push(stack);
            }
            Some(Frame::Arr { node, count, .. }) => {
                stack.pop();
                stack.push(Frame::Arr { node, count: count + 1, st: A_AFTER, ws: 0 });
                out.push(stack);
            }
            Some(Frame::Seq { node, idx }) => {
                stack.pop();
                let Node::Seq(items) = &self.nodes[node as usize] else { return };
                let idx = idx + 1;
                match items.get(idx as usize) {
                    Some(&next) => {
                        stack.push(Frame::Seq { node, idx });
                        stack.push(Frame::Value { node: next, ws: 0 });
                        out.push(stack);
                    }
                    None => self.done(stack, out),
                }
            }
            Some(_) => {}
        }
    }

    /// Whether a parse of `state` can end here (its value complete, a number ending at the end).
    fn can_end(&self, state: &State) -> bool {
        state.0.iter().any(|s| {
            let mut s = s.clone();
            loop {
                match s.last() {
                    None => return true,
                    Some(Frame::Num { st: 1 | 2 | 4 | 7, .. }) => {
                        s.pop();
                        let mut after = Vec::new();
                        self.done(s, &mut after);
                        match after.into_iter().next() {
                            Some(n) => s = n,
                            None => return false,
                        }
                    }
                    Some(_) => return false,
                }
            }
        })
    }

    /// Whether `text` is a whole value of this grammar (an independent check of a reply).
    #[must_use]
    pub fn accepts(&self, text: &[u8]) -> bool {
        let mut s = self.start();
        for &b in text {
            s = self.feed(&s, b);
            if s.0.is_empty() {
                return false;
            }
        }
        self.can_end(&s)
    }
}

/// The vocabulary as a trie of its tokens' bytes.
pub struct Vocab {
    /// Node `i`'s children (byte, node), sorted.
    children: Vec<Vec<(u8, u32)>>,
    /// The tokens ending at node `i`.
    ends: Vec<Vec<u32>>,
    size: usize,
    /// A fingerprint of the tokens' bytes (the masks' cache is per vocabulary).
    print: u64,
    /// The longest token, in bytes.
    longest: u32,
}

impl Vocab {
    /// The trie of `tokens` (each id's bytes; `None`: never emitted by a grammar).
    #[must_use]
    pub fn new(tokens: &[Option<Vec<u8>>]) -> Self {
        let mut children: Vec<Vec<(u8, u32)>> = vec![Vec::new()];
        let mut ends: Vec<Vec<u32>> = vec![Vec::new()];
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let mut longest = 0;
        for (id, t) in tokens.iter().enumerate() {
            let Some(bytes) = t.as_ref().filter(|b| !b.is_empty()) else { continue };
            longest = longest.max(u32::try_from(bytes.len()).unwrap_or(u32::MAX));
            bytes.hash(&mut h);
            id.hash(&mut h);
            let mut at = 0usize;
            for &b in bytes {
                at = match children[at].binary_search_by_key(&b, |c| c.0) {
                    Ok(i) => children[at][i].1 as usize,
                    Err(i) => {
                        let n = children.len();
                        children.push(Vec::new());
                        ends.push(Vec::new());
                        children[at].insert(i, (b, u32::try_from(n).unwrap_or(u32::MAX)));
                        n
                    }
                };
            }
            ends[at].push(u32::try_from(id).unwrap_or(u32::MAX));
        }
        Self { children, ends, size: tokens.len(), print: h.finish(), longest }
    }
}

/// A grammar with its masks: kept per recognizer state, shared by the requests that use it and
/// kept on disk (`oxicode`) between runs.
pub struct Compiled {
    grammar: Grammar,
    masks: Mutex<Masks>,
}

#[derive(Default, Encode, Decode)]
struct MaskFile {
    rules: u32,
    vocab: u64,
    entries: Vec<(State, Vec<u64>)>,
}

#[derive(Default)]
struct Masks {
    by_state: HashMap<State, Arc<Vec<u64>>>,
    path: Option<PathBuf>,
    dirty: bool,
}

impl Compiled {
    /// `grammar`, its masks read from `path` where a run kept them for `vocab`.
    #[must_use]
    pub fn new(grammar: Grammar, vocab: &Vocab, path: Option<PathBuf>) -> Self {
        let mut masks = Masks { path: path.clone(), ..Masks::default() };
        if let Some(bytes) = path.and_then(|p| std::fs::read(p).ok())
            && let Ok(file) = oxicode::decode_value::<MaskFile>(&bytes)
            && file.vocab == vocab.print
            && file.rules == RULES
        {
            masks.by_state = file.entries.into_iter().map(|(s, m)| (s, Arc::new(m))).collect();
        }
        Self { grammar, masks: Mutex::new(masks) }
    }

    /// The grammar.
    #[must_use]
    pub fn grammar(&self) -> &Grammar {
        &self.grammar
    }

    /// The masks computed since the last save, written for `vocab` (`oxicode`).
    pub fn save_for(&self, vocab: &Vocab) {
        let mut m = self.masks.lock().unwrap_or_else(PoisonError::into_inner);
        let (Some(path), true) = (m.path.clone(), m.dirty) else { return };
        let file = MaskFile {
            rules: RULES,
            vocab: vocab.print,
            entries: m.by_state.iter().map(|(s, v)| (s.clone(), v.as_ref().clone())).collect(),
        };
        if let Ok(bytes) = oxicode::encode_to_vec(&file) {
            let tmp = path.with_extension("tmp");
            if std::fs::write(&tmp, bytes).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
                m.dirty = false;
            }
        }
    }

    fn mask(&self, state: &State, vocab: &Vocab) -> Arc<Vec<u64>> {
        let state = &canonical(state, vocab.longest);
        if let Some(m) = self.masks.lock().unwrap_or_else(PoisonError::into_inner).by_state.get(state) {
            return Arc::clone(m);
        }
        let mut bits = vec![0u64; vocab.size.div_ceil(64)];
        self.walk(0, state, vocab, &mut bits);
        let bits = Arc::new(bits);
        let mut m = self.masks.lock().unwrap_or_else(PoisonError::into_inner);
        m.by_state.insert(state.clone(), Arc::clone(&bits));
        m.dirty = true;
        bits
    }

    fn walk(&self, at: usize, state: &State, vocab: &Vocab, bits: &mut [u64]) {
        for &(b, child) in &vocab.children[at] {
            let next = self.grammar.feed(state, b);
            if next.0.is_empty() {
                continue;
            }
            for &id in &vocab.ends[child as usize] {
                bits[id as usize / 64] |= 1 << (id % 64);
            }
            self.walk(child as usize, &next, vocab, bits);
        }
    }
}

/// `state` with each bounded string's length moved to the last one whose mask is the same: a
/// string with at least `longest` bytes of room left (and its minimum met) takes the same tokens
/// whatever its length, so its masks are one cache entry, not one a byte.
fn canonical(state: &State, longest: u32) -> State {
    let mut out = state.clone();
    for stack in &mut out.0 {
        for f in stack.iter_mut() {
            if let Frame::Str { len, min, max, .. } = f
                && *max != u32::MAX
                && *len >= *min
                && max.saturating_sub(*len) > longest
            {
                *len = (*max - longest - 1).max(*min);
            }
        }
    }
    out.0.sort();
    out.0.dedup();
    out
}

/// One reply's constraint: the recognizer's state along it.
pub struct Json {
    compiled: Arc<Compiled>,
    vocab: Arc<Vocab>,
    tokens: Arc<Vec<Option<Vec<u8>>>>,
    state: State,
}

impl Json {
    /// A reply constrained by `compiled`.
    #[must_use]
    pub fn new(compiled: Arc<Compiled>, vocab: Arc<Vocab>, tokens: Arc<Vec<Option<Vec<u8>>>>) -> Self {
        let state = compiled.grammar.start();
        Self { compiled, vocab, tokens, state }
    }
}

impl mylodon_engine::Constraint for Json {
    fn allowed(&mut self, allowed: &mut Vec<bool>) -> bool {
        let mask = self.compiled.mask(&self.state, &self.vocab);
        allowed.clear();
        allowed.extend((0..self.vocab.size).map(|id| mask[id / 64] >> (id % 64) & 1 == 1));
        self.compiled.grammar.can_end(&self.state)
    }

    fn accept(&mut self, token: u32) {
        if let Some(Some(bytes)) = self.tokens.get(token as usize) {
            for &b in bytes {
                self.state = self.compiled.grammar.feed(&self.state, b);
            }
        }
    }
}

/// Which tools a call grammar holds to their parameters' schema, and which only to their name and
/// a JSON object ([`Grammar::tool_call_loose`]), each with the reason its schema made no grammar.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolHold {
    /// The tools held to their schema.
    pub held: Vec<String>,
    /// The tools held to their name and any object as arguments, and why.
    pub loose: Vec<(String, String)>,
}

/// A reply free to write text that, once it opens a tool call, is held to the call grammar
/// ([`Grammar::tool_call`]) until the call closes (`tool_choice` `auto` with tools offered): the
/// call's name one of the tools' and its arguments their parameters' schema, while its text,
/// thinking and choice to call stay the model's. The opening is `<tool_call>` written outside a
/// `<think>` block; from there the grammar holds each byte to `</tool_call>`, and the reply is free
/// again (a second call is held the same way). Free, it imposes nothing
/// ([`mylodon_engine::Constraint::free`]): an unconstrained reply's steps.
pub struct Lazy {
    compiled: Arc<Compiled>,
    vocab: Arc<Vocab>,
    tokens: Arc<Vec<Option<Vec<u8>>>>,
    /// The call grammar's state while a call is open.
    held: Option<State>,
    /// The free text's last bytes (enough to see an opening or a thinking marker).
    tail: Vec<u8>,
    thinking: bool,
}

/// What opens a call ([`Grammar::tool_call`]'s first literal, without its newline).
const CALL_OPEN: &[u8] = b"<tool_call>";

impl Lazy {
    /// A reply free until it opens a call of `compiled` (a [`Grammar::tool_call`]).
    #[must_use]
    pub fn new(compiled: Arc<Compiled>, vocab: Arc<Vocab>, tokens: Arc<Vec<Option<Vec<u8>>>>) -> Self {
        Self { compiled, vocab, tokens, held: None, tail: Vec::new(), thinking: false }
    }

    fn byte(&mut self, b: u8) {
        if let Some(state) = &self.held {
            let next = self.compiled.grammar.feed(state, b);
            // A byte the grammar refuses can only be the opening token's own tail (the mask holds
            // every token after it): the call is let go rather than the reply stopped.
            self.held = if next.0.is_empty() || self.compiled.grammar.can_end(&next) { None } else { Some(next) };
            if self.held.is_none() {
                self.tail.clear();
            }
            return;
        }
        self.tail.push(b);
        if self.tail.len() > 16 {
            self.tail.drain(..self.tail.len() - 16);
        }
        if self.tail.ends_with(b"<think>") {
            self.thinking = true;
        } else if self.tail.ends_with(b"</think>") {
            self.thinking = false;
        } else if !self.thinking && self.tail.ends_with(CALL_OPEN) {
            let mut state = self.compiled.grammar.start();
            for &c in CALL_OPEN {
                state = self.compiled.grammar.feed(&state, c);
            }
            self.held = (!state.0.is_empty()).then_some(state);
        }
    }
}

impl mylodon_engine::Constraint for Lazy {
    fn allowed(&mut self, allowed: &mut Vec<bool>) -> bool {
        let Some(state) = &self.held else {
            allowed.clear();
            allowed.resize(self.vocab.size, true);
            return true;
        };
        let mask = self.compiled.mask(state, &self.vocab);
        allowed.clear();
        allowed.extend((0..self.vocab.size).map(|id| mask[id / 64] >> (id % 64) & 1 == 1));
        self.compiled.grammar.can_end(state)
    }

    fn accept(&mut self, token: u32) {
        let tokens = Arc::clone(&self.tokens);
        if let Some(Some(bytes)) = tokens.get(token as usize) {
            for &b in bytes {
                self.byte(b);
            }
        }
    }

    fn free(&self) -> bool {
        self.held.is_none()
    }
}

impl Drop for Lazy {
    fn drop(&mut self) {
        self.compiled.save_for(&self.vocab);
    }
}

impl Drop for Json {
    fn drop(&mut self) {
        self.compiled.save_for(&self.vocab);
    }
}

