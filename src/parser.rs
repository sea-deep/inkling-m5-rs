use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use uuid::Uuid;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SpecialTokenIds {
    pub eos: i64,
    pub model: i64,
    pub user: i64,
    pub system: i64,
    pub tool: i64,
    pub thinking: i64,
    pub text: i64,
    pub tool_json: i64,
    pub tool_text: i64,
    pub end: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParsedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ParsedToolFunction,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParsedToolFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ParseEvent {
    Reasoning(String),
    Content(String),
    Tool(String, String, String), // id, name, json_args
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Between,
    Header,
    Thinking,
    Text,
    Tool,
    DiscardTool,
}

/// Token-level state machine for Inkling 2's output grammar:
/// - `<|message_model|><|content_thinking|>...<|end_message|>` -> reasoning
/// - `<|message_model|><|content_text|>...<|end_message|>` -> content
/// - `<|message_model|>NAME<|content_invoke_tool_json|>{json}<|end_message|>` -> tool_call
pub struct OutputParser {
    ids: SpecialTokenIds,
    tool_names: HashSet<String>,
    state: State,
    header_buf: String,
    tool_buf: String,
    tool_name: String,
    new_segment: bool,
    seen_reasoning: bool,
    seen_content: bool,
    pub done: bool,
    pub finish_reason: String,
}

impl OutputParser {
    pub fn new(ids: SpecialTokenIds, tool_names: HashSet<String>) -> Self {
        Self {
            ids,
            tool_names,
            state: State::Between,
            header_buf: String::new(),
            tool_buf: String::new(),
            tool_name: String::new(),
            new_segment: false,
            seen_reasoning: false,
            seen_content: false,
            done: false,
            finish_reason: "stop".to_string(),
        }
    }

    fn enter(&mut self, next: State) {
        self.state = next;
        self.new_segment = true;
    }

    fn emit_text(&mut self, piece: &str, out: &mut Vec<ParseEvent>) {
        if piece.is_empty() {
            return;
        }
        let mut s = piece.to_string();
        let is_reasoning = self.state == State::Thinking;
        let seen = if is_reasoning {
            self.seen_reasoning
        } else {
            self.seen_content
        };
        if self.new_segment && seen {
            s = format!("\n\n{s}");
        }
        self.new_segment = false;
        if is_reasoning {
            self.seen_reasoning = true;
            out.push(ParseEvent::Reasoning(s));
        } else {
            self.seen_content = true;
            out.push(ParseEvent::Content(s));
        }
    }

    fn finish_tool(&mut self, out: &mut Vec<ParseEvent>) {
        let Some(val) = repair_tool_json(&self.tool_buf) else {
            return;
        };
        let Some(obj) = val.as_object() else {
            return;
        };
        let mut name = self.tool_name.clone();
        let args_val = if name.is_empty()
            || (obj.contains_key("name")
                && (obj.contains_key("args") || obj.contains_key("arguments")))
        {
            let Some(n) = obj.get("name").and_then(|v| v.as_str()) else {
                return;
            };
            if !name.is_empty() && n != name {
                return;
            }
            name = n.to_string();
            obj.get("args")
                .or_else(|| obj.get("arguments"))
                .cloned()
                .unwrap_or(Value::Null)
        } else {
            obj.get("arguments").cloned().unwrap_or_else(|| val.clone())
        };
        if !self.tool_names.contains(&name) || !args_val.is_object() {
            return;
        }
        let Ok(args_json) = serde_json::to_string(&args_val) else {
            return;
        };
        let call_id = format!("call_{}", &Uuid::new_v4().simple().to_string()[..24]);
        out.push(ParseEvent::Tool(call_id, name, args_json));
        self.done = true;
        self.finish_reason = "tool_calls".to_string();
    }

    pub fn feed(&mut self, tid: i64, piece: &str) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        if self.done {
            return out;
        }
        if tid == self.ids.eos
            || tid == self.ids.user
            || tid == self.ids.system
            || tid == self.ids.tool
        {
            if self.state == State::Tool {
                self.finish_tool(&mut out);
            }
            self.done = true;
            return out;
        }
        if tid == -1 {
            if matches!(self.state, State::Thinking | State::Text) {
                self.emit_text(piece, &mut out);
            } else if self.state == State::Tool {
                self.tool_buf.push_str(piece);
            }
            return out;
        }

        match self.state {
            State::Between => {
                if tid == self.ids.model {
                    self.state = State::Header;
                    self.header_buf.clear();
                } else if tid == self.ids.thinking {
                    self.enter(State::Thinking);
                } else if tid == self.ids.text {
                    self.enter(State::Text);
                } else if tid != self.ids.end {
                    self.enter(State::Text);
                    self.emit_text(piece, &mut out);
                }
            }
            State::Header => {
                if tid == self.ids.thinking {
                    self.enter(State::Thinking);
                } else if tid == self.ids.text {
                    self.enter(State::Text);
                } else if tid == self.ids.tool_json || tid == self.ids.tool_text {
                    self.state = if tid == self.ids.tool_json && !self.tool_names.is_empty() {
                        State::Tool
                    } else {
                        State::DiscardTool
                    };
                    self.tool_buf.clear();
                    self.tool_name = self.header_buf.trim().to_string();
                } else if tid == self.ids.end {
                    self.state = State::Between;
                } else {
                    self.header_buf.push_str(piece);
                    if self.header_buf.len() > 128 {
                        let flush_buf = std::mem::take(&mut self.header_buf);
                        self.enter(State::Text);
                        self.emit_text(&flush_buf, &mut out);
                    }
                }
            }
            State::Thinking | State::Text => {
                if tid == self.ids.end {
                    self.state = State::Between;
                } else if tid == self.ids.model {
                    self.state = State::Header;
                    self.header_buf.clear();
                } else if tid == self.ids.thinking {
                    self.enter(State::Thinking);
                } else if tid == self.ids.text {
                    self.enter(State::Text);
                } else {
                    self.emit_text(piece, &mut out);
                }
            }
            State::Tool | State::DiscardTool => {
                if tid == self.ids.end {
                    if self.state == State::Tool {
                        self.finish_tool(&mut out);
                    }
                    self.state = State::Between;
                } else if tid == self.ids.model {
                    self.state = State::Header;
                    self.header_buf.clear();
                } else if tid == self.ids.thinking {
                    self.enter(State::Thinking);
                } else if tid == self.ids.text {
                    self.enter(State::Text);
                } else if self.state == State::Tool {
                    self.tool_buf.push_str(piece);
                }
            }
        }
        out
    }
}

/// Strip markdown fences, trailing commas, and balance truncated JSON braces emitted by small models.
pub fn repair_tool_json(raw: &str) -> Option<Value> {
    let mut s = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return Some(v);
    }
    if let Some(after_open) = s.strip_prefix("```") {
        let body = after_open
            .find('\n')
            .map(|n| &after_open[n + 1..])
            .unwrap_or(after_open);
        s = body.strip_suffix("```").unwrap_or(body).trim();
        if let Ok(v) = serde_json::from_str::<Value>(s) {
            return Some(v);
        }
    }
    let bytes = s.as_bytes();
    let mut cleaned = String::with_capacity(s.len() + 8);
    let mut in_str = false;
    let mut escape = false;
    let mut stack: Vec<char> = Vec::new();
    let mut idx = 0usize;
    while idx < bytes.len() {
        let ch = s[idx..].chars().next()?;
        let ch_len = ch.len_utf8();
        if in_str {
            cleaned.push(ch);
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            idx += ch_len;
            continue;
        }
        match ch {
            '"' => {
                in_str = true;
                cleaned.push(ch);
            }
            '{' => {
                stack.push('}');
                cleaned.push(ch);
            }
            '[' => {
                stack.push(']');
                cleaned.push(ch);
            }
            '}' | ']' => {
                if stack.last() == Some(&ch) {
                    stack.pop();
                }
                cleaned.push(ch);
            }
            ',' => {
                let rest = s[idx + ch_len..].trim_start();
                if !rest.is_empty() && !rest.starts_with('}') && !rest.starts_with(']') {
                    cleaned.push(ch);
                }
            }
            _ => cleaned.push(ch),
        }
        idx += ch_len;
    }
    if in_str {
        return None;
    }
    while let Some(close) = stack.pop() {
        cleaned.push(close);
    }
    serde_json::from_str::<Value>(cleaned.trim()).ok()
}

/// Rolling tail detector for consecutive identical multi-character repetition loops during decoding.
pub struct RepeatLoopGuard {
    tail: String,
    pub tripped: bool,
}

impl RepeatLoopGuard {
    const MAX_TAIL_BYTES: usize = 900;
    const MIN_UNIT_BYTES: usize = 24;
    const MAX_UNIT_BYTES: usize = 128;
    const MIN_REPS: usize = 6;

    pub fn new() -> Self {
        Self {
            tail: String::new(),
            tripped: false,
        }
    }

    pub fn push(&mut self, piece: &str) -> bool {
        if self.tripped || piece.is_empty() {
            return self.tripped;
        }
        self.tail.push_str(piece);
        if self.tail.len() > Self::MAX_TAIL_BYTES {
            let mut drop_n = self.tail.len() - Self::MAX_TAIL_BYTES;
            while drop_n < self.tail.len() && !self.tail.is_char_boundary(drop_n) {
                drop_n += 1;
            }
            self.tail.drain(..drop_n);
        }
        let len = self.tail.len();
        let max_p = (len / Self::MIN_REPS).min(Self::MAX_UNIT_BYTES);
        for p in Self::MIN_UNIT_BYTES..=max_p {
            let start = len - p;
            if !self.tail.is_char_boundary(start) {
                continue;
            }
            let unit = &self.tail[start..];
            if unit.trim().len() < 12 {
                continue;
            }
            let mut all_match = true;
            for k in 1..Self::MIN_REPS {
                let s_idx = len - (k + 1) * p;
                let e_idx = len - k * p;
                if !self.tail.is_char_boundary(s_idx) || &self.tail[s_idx..e_idx] != unit {
                    all_match = false;
                    break;
                }
            }
            if all_match {
                self.tripped = true;
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_ids() -> SpecialTokenIds {
        SpecialTokenIds {
            eos: 200006,
            model: 200001,
            user: 200002,
            system: 200003,
            tool: 200005,
            thinking: 200008,
            text: 200004,
            tool_json: 200009,
            tool_text: 200011,
            end: 200010,
        }
    }

    #[test]
    fn parses_thinking_content_and_tool_call() {
        let ids = test_ids();
        let mut names = HashSet::new();
        names.insert("read_file".to_string());
        let mut p = OutputParser::new(ids.clone(), names);
        assert!(p.feed(ids.model, "").is_empty());
        assert!(p.feed(ids.thinking, "").is_empty());
        assert_eq!(
            p.feed(10, "step 1"),
            vec![ParseEvent::Reasoning("step 1".to_string())]
        );
        assert!(p.feed(ids.end, "").is_empty());
        assert!(p.feed(ids.model, "").is_empty());
        assert!(p.feed(ids.text, "").is_empty());
        assert_eq!(
            p.feed(11, "answer"),
            vec![ParseEvent::Content("answer".to_string())]
        );
        assert!(p.feed(ids.end, "").is_empty());
        assert!(p.feed(ids.model, "").is_empty());
        assert!(p.feed(12, "read_file").is_empty());
        assert!(p.feed(ids.tool_json, "").is_empty());
        assert!(p.feed(13, r#"{"path":"foo.rs"}"#).is_empty());
        let evs = p.feed(ids.end, "");
        assert_eq!(evs.len(), 1);
        match &evs[0] {
            ParseEvent::Tool(_, name, args) => {
                assert_eq!(name, "read_file");
                assert_eq!(args, r#"{"path":"foo.rs"}"#);
            }
            _ => panic!("expected tool event"),
        }
        assert_eq!(p.finish_reason, "tool_calls");
    }

    #[test]
    fn repairs_trailing_commas_and_unclosed_tool_json() {
        let ids = test_ids();
        let mut names = HashSet::new();
        names.insert("edit".to_string());
        let mut p = OutputParser::new(ids.clone(), names);
        p.feed(ids.model, "");
        p.feed(12, "edit");
        p.feed(ids.tool_json, "");
        p.feed(13, "```json\n{\"path\":\"src/lib.rs\",\"line\":42,\n```");
        let evs = p.feed(ids.end, "");
        assert_eq!(evs.len(), 1);
        match &evs[0] {
            ParseEvent::Tool(_, name, args) => {
                assert_eq!(name, "edit");
                assert_eq!(args, r#"{"line":42,"path":"src/lib.rs"}"#);
            }
            _ => panic!("expected repaired tool call"),
        }
        assert!(repair_tool_json(r#"{"nested":{"a":1,"b":[2,3,]"#).is_some());
    }

    #[test]
    fn repeat_loop_guard_trips_on_degenerate_repetition() {
        let mut guard = RepeatLoopGuard::new();
        assert!(!guard.push("Normal sentence one. Normal sentence two. "));
        let phrase = "Let me check that line again. ";
        for _ in 0..5 {
            assert!(!guard.push(phrase));
        }
        assert!(guard.push(phrase));
        assert!(guard.tripped);
    }
}
