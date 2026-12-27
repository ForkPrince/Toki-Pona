use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

pub const MAX_BODY: usize = 262_144;
const MAX_HEAD: usize = 16_384;
const MAX_CONNECTIONS: usize = 32;

pub struct Request {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }
}

pub struct Response {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
    pub extra_headers: Vec<(String, String)>,
    pub head_only: bool,
}

impl Response {
    pub fn json(status: u16, value: serde_json::Value) -> Self {
        let mut body = serde_json::to_vec(&value).unwrap_or_else(|_| b"{}".to_vec());
        body.push(b'\n');
        Self {
            status,
            content_type: "application/json".to_string(),
            body,
            extra_headers: Vec::new(),
            head_only: false,
        }
    }

    pub fn error_json(status: u16, message: &str) -> Self {
        Self::json(status, serde_json::json!({ "error": message }))
    }

    pub fn html_error(status: u16) -> Self {
        let (title, text) = match status {
            400 => (
                "400 Bad Request",
                "The browser (or proxy) sent a request that this server could not understand.",
            ),
            404 => (
                "404 Not Found",
                "The requested URL was not found on the server. If you entered the URL manually please check your spelling and try again.",
            ),
            405 => (
                "405 Method Not Allowed",
                "The method is not allowed for the requested URL.",
            ),
            413 => (
                "413 Request Entity Too Large",
                "The data value transmitted exceeds the capacity limit.",
            ),
            _ => (
                "500 Internal Server Error",
                "The server encountered an internal error and was unable to complete your request. Either the server is overloaded or there is an error in the application.",
            ),
        };
        let heading = title.split_once(' ').map(|(_, rest)| rest).unwrap_or(title);
        let body = format!(
            "<!doctype html>\n<html lang=en>\n<title>{title}</title>\n<h1>{heading}</h1>\n<p>{text}</p>\n"
        );
        Self {
            status,
            content_type: "text/html; charset=utf-8".to_string(),
            body: body.into_bytes(),
            extra_headers: Vec::new(),
            head_only: false,
        }
    }

    pub fn empty(status: u16) -> Self {
        Self {
            status,
            content_type: "text/html; charset=utf-8".to_string(),
            body: Vec::new(),
            extra_headers: Vec::new(),
            head_only: false,
        }
    }

    pub fn with_header(mut self, name: &str, value: &str) -> Self {
        self.extra_headers
            .push((name.to_string(), value.to_string()));
        self
    }
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Request Entity Too Large",
        _ => "Internal Server Error",
    }
}

struct Gate {
    state: Mutex<usize>,
    freed: Condvar,
}

struct Permit(Arc<Gate>);

impl Drop for Permit {
    fn drop(&mut self) {
        let mut count = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        *count = count.saturating_sub(1);
        self.0.freed.notify_one();
    }
}

fn acquire(gate: &Arc<Gate>) -> Permit {
    let mut count = gate.state.lock().unwrap_or_else(|e| e.into_inner());
    while *count >= MAX_CONNECTIONS {
        count = gate.freed.wait(count).unwrap_or_else(|e| e.into_inner());
    }
    *count += 1;
    Permit(Arc::clone(gate))
}

pub fn serve<F>(addr: &str, handler: F) -> std::io::Result<()>
where
    F: Fn(Request) -> Response + Send + Sync + 'static,
{
    let listener = TcpListener::bind(addr)?;
    let handler = Arc::new(handler);
    let gate = Arc::new(Gate {
        state: Mutex::new(0),
        freed: Condvar::new(),
    });
    for stream in listener.incoming() {
        let stream = match stream {
            Ok(stream) => stream,
            Err(_) => continue,
        };
        let permit = acquire(&gate);
        let handler = Arc::clone(&handler);
        std::thread::spawn(move || {
            let _permit = permit;
            handle(stream, &*handler);
        });
    }
    Ok(())
}

fn handle<F>(mut stream: TcpStream, handler: &F)
where
    F: Fn(Request) -> Response,
{
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
    let response = match read_request(&mut stream) {
        Ok(request) => {
            let head_only = request.method == "HEAD";
            let mut response =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handler(request)))
                    .unwrap_or_else(|_| Response::html_error(500));
            response.head_only = head_only;
            response
        }
        Err(status) => Response::html_error(status),
    };
    let _ = write_response(&mut stream, &response);
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

fn write_response(stream: &mut TcpStream, response: &Response) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE, OPTIONS, HEAD\r\nAccess-Control-Allow-Headers: *\r\n",
        response.status,
        reason(response.status),
        response.content_type,
        response.body.len()
    );
    for (name, value) in &response.extra_headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("Connection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    if !response.head_only {
        stream.write_all(&response.body)?;
    }
    stream.flush()
}

fn read_request(stream: &mut TcpStream) -> Result<Request, u16> {
    let mut buffer = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let head_end = loop {
        if let Some(pos) = find(&buffer, b"\r\n\r\n") {
            break pos + 4;
        }
        if buffer.len() > MAX_HEAD {
            return Err(400);
        }
        let read = stream.read(&mut chunk).map_err(|_| 400u16)?;
        if read == 0 {
            return Err(400);
        }
        buffer.extend_from_slice(&chunk[..read]);
    };
    let head = std::str::from_utf8(&buffer[..head_end]).map_err(|_| 400u16)?;
    let mut lines = head.split("\r\n");
    let request_line = lines.next().ok_or(400u16)?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next().ok_or(400u16)?.to_string();
    let target = parts.next().ok_or(400u16)?.to_string();
    let version = parts.next().ok_or(400u16)?;
    if !version.starts_with("HTTP/") || parts.next().is_some() {
        return Err(400);
    }
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let (name, value) = line.split_once(':').ok_or(400u16)?;
        headers.push((name.trim().to_string(), value.trim().to_string()));
    }
    let path = target.split('?').next().unwrap_or("/").to_string();
    let mut request = Request {
        method,
        path: percent_decode(&path),
        headers,
        body: buffer[head_end..].to_vec(),
    };
    if request
        .header("expect")
        .map(|value| value.eq_ignore_ascii_case("100-continue"))
        .unwrap_or(false)
    {
        stream
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .map_err(|_| 400u16)?;
    }
    let chunked = request
        .header("transfer-encoding")
        .map(|value| value.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    if chunked {
        request.body = read_chunked(stream, request.body)?;
    } else if let Some(length) = request.header("content-length") {
        let length: usize = length.trim().parse().map_err(|_| 400u16)?;
        if length > MAX_BODY {
            return Err(413);
        }
        while request.body.len() < length {
            let read = stream.read(&mut chunk).map_err(|_| 400u16)?;
            if read == 0 {
                return Err(400);
            }
            request.body.extend_from_slice(&chunk[..read]);
        }
        request.body.truncate(length);
    } else {
        request.body.clear();
    }
    Ok(request)
}

fn read_chunked(stream: &mut TcpStream, initial: Vec<u8>) -> Result<Vec<u8>, u16> {
    let mut buffer = initial;
    let mut body = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let line_end = loop {
            if let Some(pos) = find(&buffer, b"\r\n") {
                break pos;
            }
            if buffer.len() > MAX_HEAD {
                return Err(400);
            }
            let read = stream.read(&mut chunk).map_err(|_| 400u16)?;
            if read == 0 {
                return Err(400);
            }
            buffer.extend_from_slice(&chunk[..read]);
        };
        let line = std::str::from_utf8(&buffer[..line_end]).map_err(|_| 400u16)?;
        let size_text = line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16).map_err(|_| 400u16)?;
        buffer.drain(..line_end + 2);
        if size == 0 {
            return Ok(body);
        }
        if body.len() + size > MAX_BODY {
            return Err(413);
        }
        while buffer.len() < size + 2 {
            let read = stream.read(&mut chunk).map_err(|_| 400u16)?;
            if read == 0 {
                return Err(400);
            }
            buffer.extend_from_slice(&chunk[..read]);
        }
        body.extend_from_slice(&buffer[..size]);
        buffer.drain(..size + 2);
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn percent_decode(path: &str) -> String {
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' && index + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).unwrap_or("");
            if let Ok(value) = u8::from_str_radix(hex, 16) {
                out.push(value);
                index += 3;
                continue;
            }
        }
        out.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_decoding() {
        assert_eq!(percent_decode("/v%31"), "/v1");
        assert_eq!(percent_decode("/v1"), "/v1");
        assert_eq!(percent_decode("/%zz"), "/%zz");
    }

    #[test]
    fn json_body_has_trailing_newline() {
        let response = Response::json(200, serde_json::json!({ "a": 1 }));
        assert_eq!(response.body, b"{\"a\":1}\n".to_vec());
    }
}
