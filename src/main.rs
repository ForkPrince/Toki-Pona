#![forbid(unsafe_code)]

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use toki_pona::gpt2::Gpt2;
use toki_pona::gpt2_tokenizer::Gpt2Tokenizer;
use toki_pona::http::{serve, Request, Response};
use toki_pona::m2m100::M2m100;
use toki_pona::m2m_tokenizer::M2mTokenizer;

struct V1 {
    tokenizer: M2mTokenizer,
    model: M2m100,
}

struct V2 {
    tokenizer: Gpt2Tokenizer,
    model: Gpt2,
}

struct State {
    model_dir: PathBuf,
    v1: Mutex<Option<V1>>,
    v2: Mutex<Option<V2>>,
}

fn main() {
    let model_dir = std::env::var_os("TOKI_PONA_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models"));
    let state = Arc::new(State {
        model_dir,
        v1: Mutex::new(None),
        v2: Mutex::new(None),
    });
    if let Err(error) = serve("0.0.0.0:8080", move |request| handle(&state, request)) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

fn handle(state: &State, request: Request) -> Response {
    match request.path.as_str() {
        "/" => match request.method.as_str() {
            "GET" | "HEAD" => Response::json(
                200,
                serde_json::json!({
                    "v1": "M2M100 - multi-language (with toki pona support)",
                    "v2": "GPT-2 - Toki Pona <-> English"
                }),
            ),
            "OPTIONS" => Response::empty(200).with_header("Allow", "GET, HEAD, OPTIONS"),
            _ => Response::html_error(405).with_header("Allow", "GET, HEAD, OPTIONS"),
        },
        "/v1" => match request.method.as_str() {
            "POST" => v1(state, &request),
            "OPTIONS" => Response::empty(200).with_header("Allow", "POST, OPTIONS"),
            _ => Response::html_error(405).with_header("Allow", "POST, OPTIONS"),
        },
        "/v2" => match request.method.as_str() {
            "POST" => v2(state, &request),
            "OPTIONS" => Response::empty(200).with_header("Allow", "POST, OPTIONS"),
            _ => Response::html_error(405).with_header("Allow", "POST, OPTIONS"),
        },
        _ => Response::html_error(404),
    }
}

fn json_fields(request: &Request, fields: &[&str]) -> Result<Value, Response> {
    let content_type = request.header("content-type").unwrap_or("");
    let mime = content_type.split(';').next().unwrap_or("").trim();
    if mime != "application/json" && !mime.ends_with("+json") {
        return Err(Response::error_json(400, "Request body must be JSON"));
    }
    let data: Value = match serde_json::from_slice(&request.body) {
        Ok(data) => data,
        Err(_) => return Err(Response::error_json(400, "Request body must be JSON")),
    };
    if !truthy(&data) {
        return Err(Response::error_json(400, "Request body must be JSON"));
    }
    if !data.is_object() {
        return Err(Response::html_error(500));
    }
    if fields
        .iter()
        .any(|field| !truthy(data.get(*field).unwrap_or(&Value::Null)))
    {
        return Err(Response::error_json(
            400,
            &format!("Missing required fields: {}", fields.join(", ")),
        ));
    }
    Ok(data)
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64().map(|value| value != 0.0).unwrap_or(false),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(items) => !items.is_empty(),
    }
}

fn candidates(data: &Value) -> Result<usize, Response> {
    let value = match data.get("candidates") {
        None => return Ok(3),
        Some(value) => value,
    };
    let parsed = match value {
        Value::Bool(flag) => Some(if *flag { 1 } else { 0 }),
        Value::Number(number) => number.as_f64().map(|value| value as i64),
        Value::String(text) => text.trim().parse::<i64>().ok(),
        _ => None,
    };
    match parsed {
        Some(value) if (1..=10).contains(&value) => Ok(value as usize),
        Some(_) => Err(Response::error_json(
            400,
            "candidates must be between 1 and 10",
        )),
        None => Err(Response::html_error(500)),
    }
}

fn v1(state: &State, request: &Request) -> Response {
    let data = match json_fields(request, &["text", "src", "target"]) {
        Ok(data) => data,
        Err(response) => return response,
    };
    let candidates = match candidates(&data) {
        Ok(candidates) => candidates,
        Err(response) => return response,
    };
    let (Some(text), Some(src), Some(target)) = (
        data["text"].as_str(),
        data["src"].as_str(),
        data["target"].as_str(),
    ) else {
        return Response::html_error(500);
    };
    let mut guard = state.v1.lock().unwrap_or_else(|error| error.into_inner());
    if guard.is_none() {
        match load_v1(&state.model_dir) {
            Ok(loaded) => *guard = Some(loaded),
            Err(error) => {
                eprintln!("{error}");
                return Response::html_error(500);
            }
        }
    }
    let resources = guard.as_ref().unwrap();
    let Some(forced_bos) = resources.tokenizer.lang_id(target) else {
        return Response::html_error(500);
    };
    let Some(input_ids) = resources.tokenizer.encode(text, src) else {
        return Response::html_error(500);
    };
    if input_ids.len() > 1022 {
        return Response::error_json(400, "text is too long");
    }
    match resources.model.generate(&input_ids, forced_bos, candidates) {
        Ok(sequences) => {
            let translations: Vec<String> = sequences
                .iter()
                .map(|sequence| resources.tokenizer.decode(sequence))
                .collect();
            Response::json(200, serde_json::json!({ "translation": translations }))
        }
        Err(error) => {
            eprintln!("{error}");
            Response::html_error(500)
        }
    }
}

fn load_v1(model_dir: &Path) -> Result<V1, Box<dyn std::error::Error + Send + Sync>> {
    Ok(V1 {
        tokenizer: M2mTokenizer::load(model_dir)?,
        model: M2m100::load(model_dir)?,
    })
}

fn v2(state: &State, request: &Request) -> Response {
    let data = match json_fields(request, &["text", "direction"]) {
        Ok(data) => data,
        Err(response) => return response,
    };
    let direction = data["direction"].as_str().unwrap_or("");
    if direction != "to_english" && direction != "to_toki_pona" {
        return Response::error_json(400, "Invalid direction");
    }
    let Some(text) = data["text"].as_str() else {
        return Response::html_error(500);
    };
    let task = if direction == "to_english" {
        "Toki Pona text into English"
    } else {
        "English text into Toki Pona"
    };
    let prompt = format!(
        "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\nTranslate the following {task}:\n{text}\n\n"
    );
    let mut guard = state.v2.lock().unwrap_or_else(|error| error.into_inner());
    if guard.is_none() {
        match load_v2(&state.model_dir) {
            Ok(loaded) => *guard = Some(loaded),
            Err(error) => {
                eprintln!("{error}");
                return Response::html_error(500);
            }
        }
    }
    let resources = guard.as_ref().unwrap();
    let prompt_ids = resources.tokenizer.encode(&prompt);
    if prompt_ids.len() + 50 > 1024 {
        return Response::error_json(400, "text is too long");
    }
    match resources.model.generate(&prompt_ids, 50) {
        Ok(generated) => {
            let prompt_kept: Vec<u32> = prompt_ids
                .iter()
                .copied()
                .filter(|id| *id != 50256)
                .collect();
            let prompt_text =
                clean_up_tokenization_spaces(&resources.tokenizer.decode(&prompt_kept));
            let mut full_ids = prompt_kept;
            full_ids.extend(generated.into_iter().filter(|id| *id != 50256));
            let full_text = clean_up_tokenization_spaces(&resources.tokenizer.decode(&full_ids));
            let translation: String = full_text
                .chars()
                .skip(prompt_text.chars().count())
                .collect();
            let translation = translation
                .split("Below is an instruction")
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            Response::json(200, serde_json::json!({ "translation": translation }))
        }
        Err(error) => {
            eprintln!("{error}");
            Response::html_error(500)
        }
    }
}

fn load_v2(model_dir: &Path) -> Result<V2, Box<dyn std::error::Error + Send + Sync>> {
    Ok(V2 {
        tokenizer: Gpt2Tokenizer::load(model_dir)?,
        model: Gpt2::load(model_dir)?,
    })
}

fn clean_up_tokenization_spaces(text: &str) -> String {
    let mut cleaned = text.to_string();
    for (from, to) in [
        (" .", "."),
        (" ?", "?"),
        (" !", "!"),
        (" ,", ","),
        (" ' ", "'"),
        (" n't", "n't"),
        (" 'm", "'m"),
        (" 's", "'s"),
        (" 've", "'ve"),
        (" 're", "'re"),
    ] {
        cleaned = cleaned.replace(from, to);
    }
    cleaned
}
