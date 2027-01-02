#![forbid(unsafe_code)]

//! Lightweight OpenAI-compatible HTTP/1.1 API server (`aether serve`).
//!
//! Zero external web-framework dependencies: built directly on `std::net::TcpListener` with:
//!   - `GET  /health`
//!   - `GET  /v1/models`
//!   - `POST /v1/chat/completions` (streaming SSE & non-streaming, reasoning/content split, tool calls)
//!   - `POST /v1/completions`      (streaming SSE & non-streaming)
//!   - Persistent RadixAttention prefix caching shared across requests
//!   - Security defaults: `127.0.0.1` bind, strict header/body caps, socket read timeouts,
//!     optional constant-time Bearer API key authentication, and immediate GPU abort on client disconnect.

use crate::glimmer_runner::{
    build_latin_draft_vocab_ids, generate_stream, make_radix_cache, DecodeOpts,
};
use aether_rt::{
    kv_cache::KvPrecision,
    models::{dflash2::DFlash2Drafter, muse_glimmer::MuseGlimmerModel},
    radix_cache::RadixPrefixCache,
    spec_tree::SamplingParams,
    MetalContext,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

const MAX_HEADER_BYTES: usize = 64 * 1024; // 64 KiB
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024; // 32 MiB (handles ~256K-token JSON prompts)
const READ_TIMEOUT_SECS: u64 = 30;
const WRITE_TIMEOUT_SECS: u64 = 300;

pub struct ServeConfig {
    pub host: String,
    pub port: u16,
    pub model_dir: String,
    pub draft_dir: Option<String>,
    pub model_name: Option<String>,
    pub max_seq: usize,
    pub kv_precision: KvPrecision,
    pub opts: DecodeOpts,
    pub api_key: Option<String>,
    pub prefix_cache: bool,
    pub prefix_cache_dir: Option<PathBuf>,
    pub prefix_ram_mb: usize,
    pub prefix_disk_mb: usize,
}

struct EngineState {
    model: MuseGlimmerModel,
    drafter: Option<DFlash2Drafter>,
    radix: Option<RadixPrefixCache>,
    tokenizer: Tokenizer,
}

struct SharedServer {
    ctx: MetalContext,
    model_id: String,
    created_ts: u64,
    max_seq: usize,
    kv_precision: KvPrecision,
    opts: DecodeOpts,
    api_key: Option<String>,
    radix_enabled: bool,
    req_counter: AtomicU64,
    engine: Mutex<EngineState>,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Constant-time byte comparison to prevent API-key timing side channels.
fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ============================================================================
// Minimal, Strict HTTP/1.1 Request Parser & Response Writers
// ============================================================================

struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

#[derive(Debug)]
enum HttpParseError {
    Empty,
    BadRequest(String),
    PayloadTooLarge(String),
    Io,
}

fn read_http_request<R: Read>(stream: R) -> Result<HttpRequest, HttpParseError> {
    let mut reader = BufReader::with_capacity(16 * 1024, stream);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|_| HttpParseError::Io)?;
    if n == 0 {
        return Err(HttpParseError::Empty);
    }
    if req_line.len() > MAX_HEADER_BYTES {
        return Err(HttpParseError::PayloadTooLarge("request line too large".into()));
    }
    let mut parts = req_line.trim_end_matches(['\r', '\n']).split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpParseError::BadRequest("missing HTTP method".into()))?
        .to_string();
    let raw_target = parts
        .next()
        .ok_or_else(|| HttpParseError::BadRequest("missing HTTP path".into()))?;
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_string();
    let _version = parts
        .next()
        .ok_or_else(|| HttpParseError::BadRequest("missing HTTP version".into()))?;

    let mut headers = HashMap::new();
    let mut total_hdr = req_line.len();
    loop {
        let mut line = String::new();
        let bytes = reader.read_line(&mut line).map_err(|_| HttpParseError::Io)?;
        if bytes == 0 {
            return Err(HttpParseError::BadRequest("unexpected EOF in headers".into()));
        }
        total_hdr += bytes;
        if total_hdr > MAX_HEADER_BYTES {
            return Err(HttpParseError::PayloadTooLarge("headers exceed 64 KiB cap".into()));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        } else {
            return Err(HttpParseError::BadRequest("malformed HTTP header".into()));
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let body = if is_chunked {
        let mut out = Vec::new();
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line).map_err(|_| HttpParseError::Io)? == 0 {
                return Err(HttpParseError::BadRequest("unexpected EOF in chunked body".into()));
            }
            let hex_part = sz_line.trim().split(';').next().unwrap_or("").trim();
            let chunk_len = usize::from_str_radix(hex_part, 16)
                .map_err(|_| HttpParseError::BadRequest("invalid chunk size".into()))?;
            if chunk_len == 0 {
                // Consume trailing CRLF / optional trailers
                let mut trailer = String::new();
                while reader.read_line(&mut trailer).map_err(|_| HttpParseError::Io)? > 0 {
                    if trailer.trim_end_matches(['\r', '\n']).is_empty() {
                        break;
                    }
                    trailer.clear();
                }
                break;
            }
            if out.len().saturating_add(chunk_len) > MAX_BODY_BYTES {
                return Err(HttpParseError::PayloadTooLarge("body exceeds 32 MiB cap".into()));
            }
            let start = out.len();
            out.resize(start + chunk_len, 0);
            reader.read_exact(&mut out[start..]).map_err(|_| HttpParseError::Io)?;
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf).map_err(|_| HttpParseError::Io)?;
        }
        out
    } else if let Some(cl_str) = headers.get("content-length") {
        let cl: usize = cl_str
            .parse()
            .map_err(|_| HttpParseError::BadRequest("invalid Content-Length".into()))?;
        if cl > MAX_BODY_BYTES {
            return Err(HttpParseError::PayloadTooLarge("body exceeds 32 MiB cap".into()));
        }
        let mut buf = vec![0u8; cl];
        reader.read_exact(&mut buf).map_err(|_| HttpParseError::Io)?;
        buf
    } else {
        Vec::new()
    };

    Ok(HttpRequest { method, path, headers, body })
}

fn status_reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

fn write_json_response(stream: &mut TcpStream, status: u16, body: &Value) -> std::io::Result<()> {
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let hdr = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Authorization, Content-Type\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        status,
        status_reason(status),
        payload.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()
}

fn write_error(stream: &mut TcpStream, status: u16, err_type: &str, msg: &str) {
    let body = json!({
        "error": {
            "message": msg,
            "type": err_type,
            "code": status
        }
    });
    let _ = write_json_response(stream, status, &body);
}

fn write_cors_preflight(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 204 No Content\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: Authorization, Content-Type\r\n\
               Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
               Access-Control-Max-Age: 86400\r\n\
               Content-Length: 0\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn begin_sse_response(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream; charset=utf-8\r\n\
               Cache-Control: no-cache\r\n\
               X-Accel-Buffering: no\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: Authorization, Content-Type\r\n\
               Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_sse_json(stream: &mut TcpStream, payload: &Value) -> std::io::Result<()> {
    let s = serde_json::to_string(payload).unwrap_or_else(|_| "{}".into());
    stream.write_all(b"data: ")?;
    stream.write_all(s.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn write_sse_done(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}

// ============================================================================
// OpenAI Request Schemas & Official Muse-Glimmer Chat Template Renderer
// ============================================================================

#[derive(Deserialize)]
struct ChatCompletionReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<StopParam>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) if !s.is_empty() => vec![s],
            Self::Single(_) => Vec::new(),
            Self::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Option<Value>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
}

#[derive(Deserialize)]
struct CompletionReq {
    #[serde(default)]
    model: Option<String>,
    prompt: Value,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    stop: Option<StopParam>,
}

fn esc_text(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(s: &str) -> String {
    esc_text(s).replace(['\r', '\n'], " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn render_content(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => esc_text(s),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                let ptype = p.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match ptype {
                    "text" | "input_text" | "output_text" => {
                        if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                            out.push_str(&esc_text(t));
                        }
                    }
                    "image" | "input_image" | "image_url" => out.push_str("<|patch|>"),
                    "video" | "input_video" | "video_url" => out.push_str("<|video|>"),
                    _ => {}
                }
            }
            out
        }
        Some(other) => esc_text(&other.to_string()),
    }
}

fn render_atem_call(tc: &Value) -> String {
    let func = tc.get("function").unwrap_or(tc);
    let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
    let args_val = match func.get("arguments") {
        Some(Value::String(s)) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({})),
        Some(v @ Value::Object(_)) => v.clone(),
        _ => json!({}),
    };
    let mut out = format!(
        "<atem:function_calls>\n<atem:invoke name=\"{}\">\n",
        esc_attr(name)
    );
    if let Value::Object(map) = args_val {
        for (k, v) in map {
            out.push_str(&format!("<atem:parameter name=\"{}\">", esc_attr(&k)));
            match v {
                Value::Bool(b) => out.push_str(if b { "true" } else { "false" }),
                Value::Null => out.push_str("null"),
                Value::String(s) => out.push_str(&esc_text(&s)),
                other => out.push_str(&esc_text(&other.to_string())),
            }
            out.push_str("</atem:parameter>\n");
        }
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    out
}

fn render_tool_defs(tools: &[Value]) -> String {
    let mut out = String::from(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
         You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
         <atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n\
         <atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n\
         ...\n</atem:invoke>\n</atem:function_calls>\n\n\
         String and scalar parameters should be specified as is, while lists and objects should use JSON format. \
         Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n\
         Here are the functions available in JSONSchema format:\n\
         // Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas",
    );
    for t in tools {
        let fn_obj = t.get("function").unwrap_or(t);
        let name = fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let desc = fn_obj.get("description").and_then(|v| v.as_str()).unwrap_or("");
        let mut params = fn_obj.get("parameters").cloned().unwrap_or_else(|| json!({}));
        if let Value::Object(ref mut m) = params {
            if m.is_empty() {
                m.insert("type".into(), json!("object"));
                m.insert("properties".into(), json!({}));
                m.insert("additionalProperties".into(), json!(false));
            } else if !m.contains_key("additionalProperties") {
                m.insert("additionalProperties".into(), json!(false));
            }
        }
        let line = json!({
            "name": name,
            "description": desc,
            "parameters": params,
        });
        out.push('\n');
        out.push_str(&esc_text(&line.to_string()));
    }
    out.push_str(
        "\n\nTool Use Constraints:\n\
         You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    );
    out
}

/// Render OpenAI `messages` + optional `tools` + `reasoning_effort` + `response_format`
/// into the official Muse-Glimmer-1.5 chat template format.
fn render_muse_chat_prompt(
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    response_format: Option<&Value>,
    reasoning_effort: Option<&str>,
) -> Result<String, String> {
    let effort_str = reasoning_effort.unwrap_or("medium");
    let strength: u32 = match effort_str {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        "xhigh" => 512,
        other => {
            return Err(format!(
                "unsupported reasoning_effort '{other}': expected low, medium, high, or xhigh"
            ))
        }
    };

    let (sys_instr, rest) = if let Some(first) = messages.first() {
        if first.role == "system" || first.role == "developer" {
            let s = render_content(first.content.as_ref())
                .replace("Reasoning effort", "Reasoning strength")
                .replace("Reasoning Effort", "Reasoning Strength")
                .replace("reasoning effort", "reasoning strength")
                .replace("REASONING EFFORT", "REASONING STRENGTH");
            (Some(s), &messages[1..])
        } else {
            (None, messages)
        }
    } else {
        (None, messages)
    };

    let mut sys_parts: Vec<String> = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".into(),
        "Knowledge cutoff: 2026-02-28.".into(),
    ];
    if let Some(ref instr) = sys_instr {
        if !instr.is_empty() {
            sys_parts.push(instr.clone());
        }
    }
    let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);
    if let Some(ts) = tools {
        if !ts.is_empty() {
            sys_parts.push(render_tool_defs(ts));
        }
    }
    if let Some(rf) = response_format {
        if rf.get("type").and_then(|v| v.as_str()) == Some("json_schema") {
            if let Some(schema) = rf.get("json_schema").and_then(|v| v.get("schema")) {
                sys_parts.push(format!(
                    "In your final response to the user's latest message the output must adhere to the following json schema: {}",
                    esc_text(&schema.to_string())
                ));
            }
        }
    }
    let instr_has_strength = sys_instr
        .as_ref()
        .map(|s| s.to_ascii_lowercase().contains("reasoning strength:"))
        .unwrap_or(false);
    if !instr_has_strength {
        sys_parts.push(format!("Reasoning strength: {strength}."));
    }

    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut rec_doc = String::from(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    if has_tools {
        if let Some(first_fn) = tools.and_then(|ts| ts.first()) {
            let fname = first_fn
                .get("function")
                .unwrap_or(first_fn)
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("func");
            recipients.push(format!("\"[func_name] (e.g., {})\"", esc_header(fname)));
        }
        rec_doc.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".to_string());
    rec_doc.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
         # Valid recipients: ",
    );
    rec_doc.push_str(&recipients.join(", "));
    rec_doc.push('.');
    sys_parts.push(rec_doc);

    let mut out = String::with_capacity(4096);
    out.push_str("<|begin_of_text|><|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (idx, msg) in rest.iter().enumerate() {
        let same_next = rest.get(idx + 1).map(|m| m.role == msg.role).unwrap_or(false);
        let end_tok = if same_next { "<|eom|>" } else { "<|eot|>" };
        match msg.role.as_str() {
            "system" | "developer" => {
                out.push_str("<|start|>");
                out.push_str(&msg.role);
                out.push_str("<|message|>");
                out.push_str(&render_content(msg.content.as_ref()));
                out.push_str("<|eot|>");
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&render_content(msg.content.as_ref()));
                out.push_str("<|eot|>");
            }
            "tool" => {
                let mut tname = msg.name.clone().unwrap_or_default();
                if tname.is_empty() {
                    if let Some(ref tcid) = msg.tool_call_id {
                        for prev in messages {
                            if let Some(ref tcs) = prev.tool_calls {
                                for tc in tcs {
                                    if tc.get("id").and_then(|v| v.as_str()) == Some(tcid.as_str()) {
                                        if let Some(n) = tc
                                            .get("function")
                                            .and_then(|f| f.get("name"))
                                            .and_then(|v| v.as_str())
                                        {
                                            tname = n.to_string();
                                        }
                                    }
                                }
                            }
                        }
                        if tname.is_empty() {
                            tname = tcid.clone();
                        }
                    }
                }
                if tname.is_empty() {
                    tname = "tool".into();
                }
                out.push_str("<|start|>tool ");
                out.push_str(&esc_header(&tname));
                out.push_str("<|message|><tool_output name=\"");
                out.push_str(&esc_attr(&tname));
                out.push_str("\">\n");
                out.push_str(&render_content(msg.content.as_ref()));
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                let reasoning = msg.reasoning_content.as_deref().or(msg.reasoning.as_deref());
                if let Some(r) = reasoning {
                    if !r.is_empty() {
                        out.push_str("<|start|>assistant to=self<|message|>");
                        out.push_str(&esc_text(r));
                        out.push_str("<|eom|>");
                    }
                }
                let body = render_content(msg.content.as_ref());
                if let Some(ref tcs) = msg.tool_calls {
                    if !tcs.is_empty() {
                        if !body.is_empty() {
                            out.push_str("<|start|>assistant to=commentary<|message|>");
                            out.push_str(&body);
                            out.push_str("<|eom|>");
                        }
                        for (ti, tc) in tcs.iter().enumerate() {
                            let fname = tc
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("tool");
                            out.push_str("<|start|>assistant to=");
                            out.push_str(&esc_header(fname));
                            out.push_str("<|message|>");
                            out.push_str(&render_atem_call(tc));
                            out.push_str(if ti + 1 == tcs.len() { end_tok } else { "<|eom|>" });
                        }
                        continue;
                    }
                }
                if !body.is_empty() || reasoning.is_none() {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&body);
                    out.push_str("<|eot|>");
                }
            }
            other => {
                return Err(format!("unsupported message role '{other}'"));
            }
        }
    }

    out.push_str("<|start|>assistant");
    Ok(out)
}

// ============================================================================
// Real-Time Incremental Muse-Glimmer Channel Parser (Reasoning / Content / Tools)
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum Channel {
    Header,
    Reasoning,
    Content,
    Tool(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall { name: String, arguments: String },
}

/// Parses Muse-Glimmer's structured assistant messages (` to=self<|message|>...<|eom|>
/// <|start|>assistant to=user<|message|>...<|eot|>`) incrementally without ever leaking
/// control tags to OpenAI clients.
pub struct MuseStreamParser {
    channel: Channel,
    buf: String,
    tool_buf: String,
}

impl MuseStreamParser {
    pub fn new() -> Self {
        Self {
            channel: Channel::Header,
            buf: String::new(),
            tool_buf: String::new(),
        }
    }

    pub fn push(&mut self, piece: &str) -> Vec<StreamDelta> {
        self.buf.push_str(piece);
        self.drain(false)
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        self.drain(true)
    }

    fn drain(&mut self, eof: bool) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        loop {
            match self.channel.clone() {
                Channel::Header => {
                    if let Some(pos) = self.buf.find("<|message|>") {
                        let hdr = self.buf[..pos].trim().to_string();
                        self.buf.drain(..pos + "<|message|>".len());
                        self.channel = parse_recipient_channel(&hdr);
                        continue;
                    }
                    // If model outputs plain text without a `to=...<|message|>` header, fall back cleanly!
                    let looks_like_hdr = {
                        let t = self.buf.trim_start();
                        t.is_empty()
                            || "to=".starts_with(t)
                            || t.starts_with("to=")
                            || "<|start|>assistant".starts_with(t)
                            || t.starts_with("<|start|>")
                            || "<|message|>".starts_with(t)
                    };
                    if eof || (!looks_like_hdr && self.buf.len() >= 12) {
                        self.channel = Channel::Content;
                        continue;
                    }
                    break;
                }
                Channel::Reasoning | Channel::Content | Channel::Tool(_) => {
                    // Check for earliest control boundary `<|eom|>`, `<|eot|>`, `<|start|>`
                    let boundary = find_control_tag(&self.buf);
                    if let Some((pos, tag_len)) = boundary {
                        let chunk = self.buf[..pos].to_string();
                        self.buf.drain(..pos + tag_len);
                        self.emit_body(&chunk, &mut out);
                        if let Channel::Tool(ref tname) = self.channel {
                            if let Some(tc) = parse_atem_tool_call(tname, &self.tool_buf) {
                                out.push(tc);
                            }
                            self.tool_buf.clear();
                        }
                        self.channel = Channel::Header;
                        continue;
                    }
                    if eof {
                        let rem = std::mem::take(&mut self.buf);
                        self.emit_body(&rem, &mut out);
                        if let Channel::Tool(ref tname) = self.channel {
                            if let Some(tc) = parse_atem_tool_call(tname, &self.tool_buf) {
                                out.push(tc);
                            }
                            self.tool_buf.clear();
                        }
                        break;
                    }
                    // Hold back any trailing partial `<|...` prefix so tags never leak across token chunks
                    let safe_len = safe_emit_prefix(&self.buf);
                    if safe_len > 0 {
                        let chunk = self.buf[..safe_len].to_string();
                        self.buf.drain(..safe_len);
                        self.emit_body(&chunk, &mut out);
                    }
                    break;
                }
            }
        }
        out
    }

    fn emit_body(&mut self, chunk: &str, out: &mut Vec<StreamDelta>) {
        if chunk.is_empty() {
            return;
        }
        match &self.channel {
            Channel::Reasoning => out.push(StreamDelta::Reasoning(chunk.to_string())),
            Channel::Content => out.push(StreamDelta::Content(chunk.to_string())),
            Channel::Tool(_) => self.tool_buf.push_str(chunk),
            Channel::Header => {}
        }
    }
}

fn parse_recipient_channel(hdr: &str) -> Channel {
    let rec = if let Some(idx) = hdr.rfind("to=") {
        hdr[idx + 3..].trim()
    } else {
        "user"
    };
    match rec {
        "self" => Channel::Reasoning,
        "user" | "commentary" | "" => Channel::Content,
        tool_name => Channel::Tool(tool_name.to_string()),
    }
}

fn find_control_tag(s: &str) -> Option<(usize, usize)> {
    const TAGS: [&str; 4] = ["<|eom|>", "<|eot|>", "<|start|>", "<|end|>"];
    let mut best: Option<(usize, usize)> = None;
    for tag in TAGS {
        if let Some(pos) = s.find(tag) {
            if best.is_none_or(|(bp, _)| pos < bp) {
                best = Some((pos, tag.len()));
            }
        }
    }
    best
}

fn safe_emit_prefix(s: &str) -> usize {
    // Keep up to the last `<` if it might begin `<|eom|>`, `<|eot|>`, `<|start|>`, `<|end|>`
    let mut tail_check = s.len().saturating_sub(10);
    while tail_check < s.len() && !s.is_char_boundary(tail_check) {
        tail_check += 1;
    }
    if let Some(rel) = s[tail_check..].rfind('<') {
        let pos = tail_check + rel;
        let rem = &s[pos..];
        const TAGS: [&str; 4] = ["<|eom|>", "<|eot|>", "<|start|>", "<|end|>"];
        if TAGS.iter().any(|t| t.starts_with(rem)) {
            return pos;
        }
    }
    s.len()
}

fn parse_atem_tool_call(default_name: &str, body: &str) -> Option<StreamDelta> {
    let name = if let Some(i) = body.find("<atem:invoke name=\"") {
        let rest = &body[i + "<atem:invoke name=\"".len()..];
        rest.find('"').map(|e| &rest[..e]).unwrap_or(default_name)
    } else {
        default_name
    };
    let mut args = serde_json::Map::new();
    let mut cursor = body;
    while let Some(i) = cursor.find("<atem:parameter name=\"") {
        cursor = &cursor[i + "<atem:parameter name=\"".len()..];
        let Some(q) = cursor.find('"') else { break };
        let pname = &cursor[..q];
        let Some(gt) = cursor[q..].find('>') else { break };
        cursor = &cursor[q + gt + 1..];
        let Some(end) = cursor.find("</atem:parameter>") else { break };
        let raw_val = &cursor[..end];
        cursor = &cursor[end + "</atem:parameter>".len()..];
        let parsed = serde_json::from_str::<Value>(raw_val)
            .unwrap_or_else(|_| Value::String(raw_val.to_string()));
        args.insert(pname.to_string(), parsed);
    }
    let arguments = Value::Object(args).to_string();
    Some(StreamDelta::ToolCall {
        name: name.to_string(),
        arguments,
    })
}

/// Apply optional OpenAI `stop` sequences to an accumulated string, returning `(trimmed, hit_stop)`.
fn apply_stop_sequences(text: &str, stops: &[String]) -> (String, bool) {
    let mut earliest: Option<usize> = None;
    for st in stops {
        if !st.is_empty() {
            if let Some(pos) = text.find(st.as_str()) {
                if earliest.is_none_or(|e| pos < e) {
                    earliest = Some(pos);
                }
            }
        }
    }
    if let Some(pos) = earliest {
        (text[..pos].to_string(), true)
    } else {
        (text.to_string(), false)
    }
}

// ============================================================================
// Endpoint Handlers
// ============================================================================

#[derive(Serialize)]
struct OpenAiToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiToolCallFn,
}

#[derive(Serialize)]
struct OpenAiToolCallFn {
    name: String,
    arguments: String,
}

fn check_auth(shared: &SharedServer, req: &HttpRequest) -> bool {
    let Some(ref expected) = shared.api_key else {
        return true;
    };
    let Some(auth) = req.headers.get("authorization") else {
        return false;
    };
    let token = auth
        .strip_prefix("Bearer ")
        .or_else(|| auth.strip_prefix("bearer "))
        .unwrap_or("");
    ct_eq(token.as_bytes(), expected.as_bytes())
}

fn handle_health(shared: &SharedServer, stream: &mut TcpStream) {
    let mem = shared.ctx.mem_stats();
    let body = json!({
        "status": "ok",
        "model": shared.model_id,
        "max_seq": shared.max_seq,
        "kv_cache": shared.kv_precision.as_str(),
        "radix_cache": shared.radix_enabled,
        "active_gpu_gb": (mem.active_bytes as f64 / 1e9 * 100.0).round() / 100.0,
        "peak_gpu_gb": (mem.peak_bytes as f64 / 1e9 * 100.0).round() / 100.0,
    });
    let _ = write_json_response(stream, 200, &body);
}

fn handle_models(shared: &SharedServer, stream: &mut TcpStream) {
    let body = json!({
        "object": "list",
        "data": [
            {
                "id": shared.model_id,
                "object": "model",
                "created": shared.created_ts,
                "owned_by": "aether",
                "max_model_len": shared.max_seq
            }
        ]
    });
    let _ = write_json_response(stream, 200, &body);
}

fn build_sampling(
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    seed: Option<u64>,
) -> Result<SamplingParams, String> {
    let t = temperature.unwrap_or(0.0);
    let tp = top_p.unwrap_or(0.95);
    let tk = top_k.unwrap_or(0);
    let mp = min_p.unwrap_or(0.0);
    if !t.is_finite() || t < 0.0 {
        return Err(format!("invalid temperature {t}: must be finite and >= 0"));
    }
    if !tp.is_finite() || tp <= 0.0 || tp > 1.0 {
        return Err(format!("invalid top_p {tp}: must be in (0, 1]"));
    }
    if !mp.is_finite() || !(0.0..=1.0).contains(&mp) {
        return Err(format!("invalid min_p {mp}: must be in [0, 1]"));
    }
    Ok(SamplingParams {
        temperature: t,
        top_p: tp,
        top_k: tk.max(0),
        min_p: mp,
        seed: seed.unwrap_or_else(unix_now),
    })
}

fn handle_chat_completions(shared: &SharedServer, req: &HttpRequest, stream: &mut TcpStream) {
    let parsed: ChatCompletionReq = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &format!("invalid JSON body: {e}"));
            return;
        }
    };
    if parsed.messages.is_empty() {
        write_error(stream, 400, "invalid_request_error", "messages array must not be empty");
        return;
    }

    let effort = parsed.reasoning_effort.as_deref().or_else(|| {
        parsed
            .chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("reasoning_effort"))
            .and_then(|v| v.as_str())
    });

    let prompt_str = match render_muse_chat_prompt(
        &parsed.messages,
        parsed.tools.as_deref(),
        parsed.response_format.as_ref(),
        effort,
    ) {
        Ok(p) => p,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };

    let sp = match build_sampling(
        parsed.temperature,
        parsed.top_p,
        parsed.top_k,
        parsed.min_p,
        parsed.seed,
    ) {
        Ok(s) => s,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };

    let max_tokens = parsed
        .max_completion_tokens
        .or(parsed.max_tokens)
        .unwrap_or(1024);
    let do_stream = parsed.stream.unwrap_or(false);
    let include_usage = parsed
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);
    let stops = parsed.stop.map(StopParam::into_vec).unwrap_or_default();
    let resp_model = parsed.model.unwrap_or_else(|| shared.model_id.clone());
    let req_id = shared.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let cmpl_id = format!("chatcmpl-aether-{req_id}");
    let created = unix_now();

    let mut guard = match shared.engine.lock() {
        Ok(g) => g,
        Err(_) => {
            write_error(stream, 500, "server_error", "engine lock poisoned");
            return;
        }
    };

    let enc = match guard.tokenizer.encode(prompt_str, false) {
        Ok(e) => e,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &format!("tokenize failed: {e}"));
            return;
        }
    };
    let prompt_ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
    if prompt_ids.is_empty() || prompt_ids.len() > guard.model.max_seq() {
        write_error(
            stream,
            400,
            "invalid_request_error",
            &format!(
                "prompt length {} out of range (1..={})",
                prompt_ids.len(),
                guard.model.max_seq()
            ),
        );
        return;
    }

    let mut parser = MuseStreamParser::new();
    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut tool_calls: Vec<OpenAiToolCall> = Vec::new();
    let mut hit_stop = false;
    let mut client_broken = false;

    if do_stream {
        if begin_sse_response(stream).is_err() {
            return;
        }
        // Emit initial role chunk per OpenAI SSE convention
        let init_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": resp_model,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": null
            }]
        });
        if write_sse_json(stream, &init_chunk).is_err() {
            return;
        }
    }

    let EngineState {
        model,
        drafter,
        radix,
        tokenizer,
    } = &mut *guard;

    let metrics = match generate_stream(
        model,
        drafter,
        radix,
        tokenizer,
        &prompt_ids,
        max_tokens,
        &sp,
        shared.opts,
        |_tok, piece| {
            let deltas = parser.push(piece);
            for d in deltas {
                match d {
                    StreamDelta::Reasoning(r) => {
                        reasoning_acc.push_str(&r);
                        if do_stream {
                            let chunk = json!({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": resp_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"reasoning_content": r},
                                    "finish_reason": null
                                }]
                            });
                            if write_sse_json(stream, &chunk).is_err() {
                                client_broken = true;
                                return false;
                            }
                        }
                    }
                    StreamDelta::Content(c) => {
                        let prev_len = content_acc.len();
                        content_acc.push_str(&c);
                        let emit_slice = if !stops.is_empty() {
                            let (trimmed, stopped) = apply_stop_sequences(&content_acc, &stops);
                            if stopped {
                                hit_stop = true;
                                let extra = if trimmed.len() > prev_len {
                                    trimmed[prev_len..].to_string()
                                } else {
                                    String::new()
                                };
                                content_acc = trimmed;
                                extra
                            } else {
                                c
                            }
                        } else {
                            c
                        };
                        if do_stream && !emit_slice.is_empty() {
                            let chunk = json!({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": resp_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {"content": emit_slice},
                                    "finish_reason": null
                                }]
                            });
                            if write_sse_json(stream, &chunk).is_err() {
                                client_broken = true;
                                return false;
                            }
                        }
                        if hit_stop {
                            return false;
                        }
                    }
                    StreamDelta::ToolCall { name, arguments } => {
                        let idx = tool_calls.len();
                        let call_id = format!("call_aether_{req_id}_{idx}");
                        if do_stream {
                            let chunk = json!({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": resp_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": idx,
                                            "id": call_id,
                                            "type": "function",
                                            "function": {
                                                "name": name,
                                                "arguments": arguments
                                            }
                                        }]
                                    },
                                    "finish_reason": null
                                }]
                            });
                            if write_sse_json(stream, &chunk).is_err() {
                                client_broken = true;
                                return false;
                            }
                        }
                        tool_calls.push(OpenAiToolCall {
                            id: call_id,
                            kind: "function",
                            function: OpenAiToolCallFn { name, arguments },
                        });
                    }
                }
            }
            true
        },
    ) {
        Ok(m) => m,
        Err(e) => {
            if !do_stream {
                write_error(stream, 500, "server_error", &e.to_string());
            }
            return;
        }
    };

    if !client_broken && !hit_stop {
        for d in parser.finish() {
            match d {
                StreamDelta::Reasoning(r) => {
                    reasoning_acc.push_str(&r);
                    if do_stream {
                        let chunk = json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": null}]
                        });
                        let _ = write_sse_json(stream, &chunk);
                    }
                }
                StreamDelta::Content(c) => {
                    content_acc.push_str(&c);
                    if do_stream {
                        let chunk = json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [{"index": 0, "delta": {"content": c}, "finish_reason": null}]
                        });
                        let _ = write_sse_json(stream, &chunk);
                    }
                }
                StreamDelta::ToolCall { name, arguments } => {
                    let idx = tool_calls.len();
                    let call_id = format!("call_aether_{req_id}_{idx}");
                    if do_stream {
                        let chunk = json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": idx,
                                        "id": call_id,
                                        "type": "function",
                                        "function": {"name": name, "arguments": arguments}
                                    }]
                                },
                                "finish_reason": null
                            }]
                        });
                        let _ = write_sse_json(stream, &chunk);
                    }
                    tool_calls.push(OpenAiToolCall {
                        id: call_id,
                        kind: "function",
                        function: OpenAiToolCallFn { name, arguments },
                    });
                }
            }
        }
    }

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if metrics.hit_eos || hit_stop {
        "stop"
    } else {
        "length"
    };

    let dec_toks = metrics.generated_tokens.saturating_sub(1);
    let pf_tps = (metrics.prompt_tokens as f64) / metrics.prefill_sec.max(1e-6);
    let dec_tps = (dec_toks as f64) / metrics.decode_sec.max(1e-6);
    let tau = (dec_toks as f64) / (metrics.cycles.max(1) as f64);

    eprintln!(
        "[serve] #{req_id} POST /v1/chat/completions | prompt={} (cached={}) | gen={} | pf={:.1} t/s ({:.2}s) | dec={:.2} t/s (tau={:.2}) | finish={}",
        metrics.prompt_tokens,
        metrics.cached_tokens,
        metrics.generated_tokens,
        pf_tps,
        metrics.prefill_sec,
        dec_tps,
        tau,
        finish_reason
    );

    if client_broken {
        return;
    }

    let usage = json!({
        "prompt_tokens": metrics.prompt_tokens,
        "completion_tokens": metrics.generated_tokens,
        "total_tokens": metrics.prompt_tokens + metrics.generated_tokens,
        "prompt_tokens_details": {
            "cached_tokens": metrics.cached_tokens
        }
    });
    let timings = json!({
        "prompt_per_second": (pf_tps * 10.0).round() / 10.0,
        "predicted_per_second": (dec_tps * 100.0).round() / 100.0,
        "ttft_ms": (metrics.prefill_sec * 1000.0 * 10.0).round() / 10.0,
        "tokens_per_cycle": (tau * 100.0).round() / 100.0
    });

    if do_stream {
        let stop_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": resp_model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }]
        });
        let _ = write_sse_json(stream, &stop_chunk);
        if include_usage {
            let usage_chunk = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": resp_model,
                "choices": [],
                "usage": usage,
                "timings": timings
            });
            let _ = write_sse_json(stream, &usage_chunk);
        }
        let _ = write_sse_done(stream);
    } else {
        let mut msg_obj = serde_json::Map::new();
        msg_obj.insert("role".into(), json!("assistant"));
        if content_acc.is_empty() && !tool_calls.is_empty() {
            msg_obj.insert("content".into(), Value::Null);
        } else {
            msg_obj.insert("content".into(), json!(content_acc));
        }
        if !reasoning_acc.is_empty() {
            msg_obj.insert("reasoning_content".into(), json!(reasoning_acc));
        }
        if !tool_calls.is_empty() {
            msg_obj.insert("tool_calls".into(), serde_json::to_value(&tool_calls).unwrap_or(json!([])));
        }
        let body = json!({
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": resp_model,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg_obj),
                "finish_reason": finish_reason
            }],
            "usage": usage,
            "timings": timings
        });
        let _ = write_json_response(stream, 200, &body);
    }
}

fn handle_completions(shared: &SharedServer, req: &HttpRequest, stream: &mut TcpStream) {
    let parsed: CompletionReq = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &format!("invalid JSON body: {e}"));
            return;
        }
    };
    let prompt_str = match parsed.prompt {
        Value::String(s) => s,
        Value::Array(arr) if arr.len() == 1 => match arr.into_iter().next() {
            Some(Value::String(s)) => s,
            _ => {
                write_error(stream, 400, "invalid_request_error", "prompt must be a string");
                return;
            }
        },
        _ => {
            write_error(stream, 400, "invalid_request_error", "prompt must be a string");
            return;
        }
    };
    let sp = match build_sampling(
        parsed.temperature,
        parsed.top_p,
        parsed.top_k,
        parsed.min_p,
        parsed.seed,
    ) {
        Ok(s) => s,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &e);
            return;
        }
    };
    let max_tokens = parsed.max_tokens.unwrap_or(256);
    let do_stream = parsed.stream.unwrap_or(false);
    let include_usage = parsed
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);
    let stops = parsed.stop.map(StopParam::into_vec).unwrap_or_default();
    let resp_model = parsed.model.unwrap_or_else(|| shared.model_id.clone());
    let req_id = shared.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let cmpl_id = format!("cmpl-aether-{req_id}");
    let created = unix_now();

    let mut guard = match shared.engine.lock() {
        Ok(g) => g,
        Err(_) => {
            write_error(stream, 500, "server_error", "engine lock poisoned");
            return;
        }
    };

    let enc = match guard.tokenizer.encode(prompt_str, false) {
        Ok(e) => e,
        Err(e) => {
            write_error(stream, 400, "invalid_request_error", &format!("tokenize failed: {e}"));
            return;
        }
    };
    let prompt_ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
    if prompt_ids.is_empty() || prompt_ids.len() > guard.model.max_seq() {
        write_error(
            stream,
            400,
            "invalid_request_error",
            &format!(
                "prompt length {} out of range (1..={})",
                prompt_ids.len(),
                guard.model.max_seq()
            ),
        );
        return;
    }

    if do_stream && begin_sse_response(stream).is_err() {
        return;
    }

    let mut text_acc = String::new();
    let mut hit_stop = false;
    let mut client_broken = false;

    let EngineState {
        model,
        drafter,
        radix,
        tokenizer,
    } = &mut *guard;

    let metrics = match generate_stream(
        model,
        drafter,
        radix,
        tokenizer,
        &prompt_ids,
        max_tokens,
        &sp,
        shared.opts,
        |_tok, piece| {
            let prev_len = text_acc.len();
            text_acc.push_str(piece);
            let emit = if !stops.is_empty() {
                let (trimmed, stopped) = apply_stop_sequences(&text_acc, &stops);
                if stopped {
                    hit_stop = true;
                    let extra = if trimmed.len() > prev_len {
                        trimmed[prev_len..].to_string()
                    } else {
                        String::new()
                    };
                    text_acc = trimmed;
                    extra
                } else {
                    piece.to_string()
                }
            } else {
                piece.to_string()
            };
            if do_stream && !emit.is_empty() {
                let chunk = json!({
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": resp_model,
                    "choices": [{
                        "index": 0,
                        "text": emit,
                        "finish_reason": null
                    }]
                });
                if write_sse_json(stream, &chunk).is_err() {
                    client_broken = true;
                    return false;
                }
            }
            !hit_stop
        },
    ) {
        Ok(m) => m,
        Err(e) => {
            if !do_stream {
                write_error(stream, 500, "server_error", &e.to_string());
            }
            return;
        }
    };

    if client_broken {
        return;
    }

    let finish_reason = if metrics.hit_eos || hit_stop { "stop" } else { "length" };
    let dec_toks = metrics.generated_tokens.saturating_sub(1);
    let pf_tps = (metrics.prompt_tokens as f64) / metrics.prefill_sec.max(1e-6);
    let dec_tps = (dec_toks as f64) / metrics.decode_sec.max(1e-6);

    eprintln!(
        "[serve] #{req_id} POST /v1/completions | prompt={} (cached={}) | gen={} | pf={:.1} t/s | dec={:.2} t/s | finish={}",
        metrics.prompt_tokens,
        metrics.cached_tokens,
        metrics.generated_tokens,
        pf_tps,
        dec_tps,
        finish_reason
    );

    let usage = json!({
        "prompt_tokens": metrics.prompt_tokens,
        "completion_tokens": metrics.generated_tokens,
        "total_tokens": metrics.prompt_tokens + metrics.generated_tokens,
        "prompt_tokens_details": {"cached_tokens": metrics.cached_tokens}
    });
    let timings = json!({
        "prompt_per_second": (pf_tps * 10.0).round() / 10.0,
        "predicted_per_second": (dec_tps * 100.0).round() / 100.0,
        "ttft_ms": (metrics.prefill_sec * 1000.0 * 10.0).round() / 10.0
    });

    if do_stream {
        let stop_chunk = json!({
            "id": cmpl_id,
            "object": "text_completion",
            "created": created,
            "model": resp_model,
            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}]
        });
        let _ = write_sse_json(stream, &stop_chunk);
        if include_usage {
            let usage_chunk = json!({
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": resp_model,
                "choices": [],
                "usage": usage,
                "timings": timings
            });
            let _ = write_sse_json(stream, &usage_chunk);
        }
        let _ = write_sse_done(stream);
    } else {
        let body = json!({
            "id": cmpl_id,
            "object": "text_completion",
            "created": created,
            "model": resp_model,
            "choices": [{
                "index": 0,
                "text": text_acc,
                "finish_reason": finish_reason
            }],
            "usage": usage,
            "timings": timings
        });
        let _ = write_json_response(stream, 200, &body);
    }
}

fn handle_connection(shared: Arc<SharedServer>, mut stream: TcpStream) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(READ_TIMEOUT_SECS)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(WRITE_TIMEOUT_SECS)));
    let _ = stream.set_nodelay(true);

    let req = match read_http_request(&stream) {
        Ok(r) => r,
        Err(HttpParseError::Empty) => return,
        Err(HttpParseError::BadRequest(msg)) => {
            write_error(&mut stream, 400, "invalid_request_error", &msg);
            return;
        }
        Err(HttpParseError::PayloadTooLarge(msg)) => {
            write_error(&mut stream, 413, "invalid_request_error", &msg);
            return;
        }
        Err(HttpParseError::Io) => return,
    };

    if req.method == "OPTIONS" {
        let _ = write_cors_preflight(&mut stream);
        return;
    }

    // `/health` is unauthenticated for local probes; all `/v1/*` routes enforce optional API key.
    if req.path == "/health" {
        if req.method != "GET" {
            write_error(&mut stream, 405, "invalid_request_error", "method not allowed");
            return;
        }
        handle_health(&shared, &mut stream);
        return;
    }

    if !check_auth(&shared, &req) {
        write_error(&mut stream, 401, "authentication_error", "invalid or missing API key");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/v1/models") => handle_models(&shared, &mut stream),
        ("POST", "/v1/chat/completions") => handle_chat_completions(&shared, &req, &mut stream),
        ("POST", "/v1/completions") => handle_completions(&shared, &req, &mut stream),
        (_, "/v1/models" | "/v1/chat/completions" | "/v1/completions") => {
            write_error(&mut stream, 405, "invalid_request_error", "method not allowed");
        }
        _ => write_error(
            &mut stream,
            404,
            "invalid_request_error",
            &format!("unknown endpoint: {}", req.path),
        ),
    }
}

pub fn run_serve(cfg: ServeConfig) -> Result<(), Box<dyn std::error::Error>> {
    let tok_path = Path::new(&cfg.model_dir).join("tokenizer.json");
    let tokenizer = Tokenizer::from_file(&tok_path)
        .map_err(|e| format!("failed to load tokenizer {}: {e}", tok_path.display()))?;

    let model_id = cfg.model_name.clone().unwrap_or_else(|| {
        Path::new(&cfg.model_dir)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("aether-model")
            .to_string()
    });

    let ctx = MetalContext::new(0)?;
    let t_load = Instant::now();
    let drafter = if let Some(ref ddir) = cfg.draft_dir {
        let mut d = DFlash2Drafter::load(ctx.clone(), ddir)?;
        let dv_ids = build_latin_draft_vocab_ids(&tokenizer, d.cfg.vocab_size);
        d.attach_draft_vocab(&cfg.model_dir, &dv_ids)?;
        Some(d)
    } else {
        None
    };
    let cap_layers = drafter
        .as_ref()
        .map(|d| d.cfg.dflash_config.target_layer_ids.clone())
        .unwrap_or_default();
    let model = MuseGlimmerModel::load(ctx.clone(), &cfg.model_dir, cfg.max_seq, cap_layers, cfg.kv_precision)?;
    let radix = if cfg.prefix_cache || cfg.prefix_cache_dir.is_some() {
        Some(make_radix_cache(
            &model,
            &drafter,
            cfg.prefix_ram_mb,
            cfg.prefix_cache_dir.clone(),
            cfg.prefix_disk_mb,
        )?)
    } else {
        None
    };

    let mem = ctx.mem_stats();
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)?;

    let radix_desc = match &radix {
        Some(r) => format!("ON (ram={}MB, disk_blocks={})", cfg.prefix_ram_mb, r.stats.disk_blocks),
        None => "OFF".to_string(),
    };
    eprintln!(
        "[aether] Server ready on http://{bind_addr} in {:.2}s",
        t_load.elapsed().as_secs_f64()
    );
    eprintln!(
        "[aether] Model={} | kv={} | draft={} | max_seq={} | radix={} | auth={} | active={:.2} GB peak={:.2} GB",
        model_id,
        cfg.kv_precision.as_str(),
        if drafter.is_some() { "DFlash-2" } else { "off" },
        cfg.max_seq,
        radix_desc,
        if cfg.api_key.is_some() { "Bearer" } else { "none" },
        mem.active_bytes as f64 / 1e9,
        mem.peak_bytes as f64 / 1e9,
    );
    eprintln!(
        "[aether] Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/completions"
    );

    let shared = Arc::new(SharedServer {
        ctx,
        model_id,
        created_ts: unix_now(),
        max_seq: cfg.max_seq,
        kv_precision: cfg.kv_precision,
        opts: cfg.opts,
        api_key: cfg.api_key,
        radix_enabled: radix.is_some(),
        req_counter: AtomicU64::new(0),
        engine: Mutex::new(EngineState {
            model,
            drafter,
            radix,
            tokenizer,
        }),
    });

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let s = Arc::clone(&shared);
                std::thread::spawn(move || handle_connection(s, stream));
            }
            Err(e) => {
                eprintln!("[serve] accept error: {e}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_muse_stream_parser_byte_by_byte_reasoning_content_and_tool() {
        let raw = " to=self<|message|>Plan — step 1 🚀.<|eom|><|start|>assistant to=user<|message|>Final answer — café!<|eot|>";
        let mut p = MuseStreamParser::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in raw.chars() {
            let mut s = [0u8; 4];
            let piece = ch.encode_utf8(&mut s);
            for d in p.push(piece) {
                match d {
                    StreamDelta::Reasoning(r) => reasoning.push_str(&r),
                    StreamDelta::Content(c) => content.push_str(&c),
                    StreamDelta::ToolCall { .. } => panic!("unexpected tool call"),
                }
            }
        }
        for d in p.finish() {
            match d {
                StreamDelta::Reasoning(r) => reasoning.push_str(&r),
                StreamDelta::Content(c) => content.push_str(&c),
                StreamDelta::ToolCall { .. } => panic!("unexpected tool call"),
            }
        }
        assert_eq!(reasoning, "Plan — step 1 🚀.");
        assert_eq!(content, "Final answer — café!");
    }

    #[test]
    fn test_muse_stream_parser_tool_call() {
        let raw = " to=self<|message|>Check weather.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Tokyo</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
        let mut p = MuseStreamParser::new();
        let mut deltas = p.push(raw);
        deltas.extend(p.finish());
        assert!(deltas.iter().any(|d| matches!(d, StreamDelta::Reasoning(r) if r == "Check weather.")));
        let tc = deltas.iter().find_map(|d| match d {
            StreamDelta::ToolCall { name, arguments } => Some((name.as_str(), arguments.as_str())),
            _ => None,
        });
        let (name, args) = tc.expect("expected tool call");
        assert_eq!(name, "get_weather");
        let parsed: Value = serde_json::from_str(args).unwrap();
        assert_eq!(parsed["city"], "Tokyo");
        assert_eq!(parsed["days"], 3);
    }

    #[test]
    fn test_chat_prompt_rendering_and_injection_escape() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(json!("Be concise.")),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
                reasoning: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(json!("Hello <|eot|> world")),
                name: None,
                tool_call_id: None,
                tool_calls: None,
                reasoning_content: None,
                reasoning: None,
            },
        ];
        let prompt = render_muse_chat_prompt(&msgs, None, None, Some("low")).unwrap();
        assert!(prompt.starts_with("<|begin_of_text|><|start|>system<|message|>"));
        assert!(prompt.contains("Reasoning strength: 8."));
        assert!(prompt.contains("Hello < |eot|> world"));
        assert!(prompt.ends_with("<|start|>assistant"));
    }

    #[test]
    fn test_http_parser_content_length_chunked_and_oversized() {
        let raw = b"POST /v1/chat/completions?foo=1 HTTP/1.1\r\nHost: localhost\r\nContent-Length: 13\r\n\r\n{\"hello\":123}";
        let req = read_http_request(Cursor::new(&raw[..])).unwrap();
        assert_eq!(req.method, "POST");
        assert_eq!(req.path, "/v1/chat/completions");
        assert_eq!(req.body, b"{\"hello\":123}");

        let chunked = b"POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let req2 = read_http_request(Cursor::new(&chunked[..])).unwrap();
        assert_eq!(req2.body, b"hello world");

        let huge = b"POST /v1/completions HTTP/1.1\r\nContent-Length: 999999999\r\n\r\n";
        assert!(matches!(
            read_http_request(Cursor::new(&huge[..])),
            Err(HttpParseError::PayloadTooLarge(_))
        ));
    }

    #[test]
    fn test_constant_time_eq_and_stop_sequences() {
        assert!(ct_eq(b"sk-secret-123", b"sk-secret-123"));
        assert!(!ct_eq(b"sk-secret-123", b"sk-secret-124"));
        assert!(!ct_eq(b"short", b"longer"));
        let (t, hit) = apply_stop_sequences("hello STOP world", &["STOP".into()]);
        assert!(hit);
        assert_eq!(t, "hello ");
    }
}
