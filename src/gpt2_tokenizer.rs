use std::collections::HashMap;
use std::path::Path;

pub struct Gpt2Tokenizer {
    encoder: HashMap<String, u32>,
    decoder: HashMap<u32, String>,
    ranks: HashMap<(String, String), usize>,
    byte_encoder: HashMap<u8, char>,
    byte_decoder: HashMap<char, u8>,
}

fn bytes_to_unicode() -> HashMap<u8, char> {
    let mut bytes: Vec<u8> = (b'!'..=b'~').collect();
    bytes.extend(0xa1u8..=0xacu8);
    bytes.extend(0xaeu8..=0xffu8);
    let mut chars: Vec<char> = bytes.iter().map(|byte| *byte as char).collect();
    let mut extra = 0u32;
    for byte in 0..=255u8 {
        if !bytes.contains(&byte) {
            bytes.push(byte);
            chars.push(char::from_u32(256 + extra).unwrap_or('\u{fffd}'));
            extra += 1;
        }
    }
    bytes.into_iter().zip(chars).collect()
}

impl Gpt2Tokenizer {
    pub fn load(dir: &Path) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let vocab_text = std::fs::read_to_string(dir.join("gpt2-vocab.json"))?;
        let vocab: HashMap<String, u32> = serde_json::from_str(&vocab_text)?;
        let merges_text = std::fs::read_to_string(dir.join("gpt2-merges.txt"))?;
        let mut ranks = HashMap::new();
        for (index, line) in merges_text.lines().skip(1).enumerate() {
            let mut parts = line.split_whitespace();
            if let (Some(first), Some(second)) = (parts.next(), parts.next()) {
                ranks.insert((first.to_string(), second.to_string()), index);
            }
        }
        let decoder = vocab
            .iter()
            .map(|(piece, id)| (*id, piece.clone()))
            .collect();
        let byte_encoder = bytes_to_unicode();
        let byte_decoder = byte_encoder.iter().map(|(byte, ch)| (*ch, *byte)).collect();
        Ok(Self {
            encoder: vocab,
            decoder,
            ranks,
            byte_encoder,
            byte_decoder,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let special = "<|endoftext|>";
        let mut rest = text;
        loop {
            match rest.find(special) {
                Some(pos) => {
                    self.encode_plain(&rest[..pos], &mut ids);
                    if let Some(id) = self.encoder.get(special) {
                        ids.push(*id);
                    }
                    rest = &rest[pos + special.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut ids);
                    break;
                }
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) {
        for token in pretokenize(text) {
            let mapped: String = token.bytes().map(|byte| self.byte_encoder[&byte]).collect();
            for piece in self.bpe(&mapped) {
                if let Some(id) = self.encoder.get(&piece) {
                    ids.push(*id);
                }
            }
        }
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let mut parts: Vec<String> = word.chars().map(|ch| ch.to_string()).collect();
        if parts.len() <= 1 {
            return parts;
        }
        loop {
            let mut best: Option<(usize, usize)> = None;
            for index in 0..parts.len() - 1 {
                if let Some(rank) = self
                    .ranks
                    .get(&(parts[index].clone(), parts[index + 1].clone()))
                {
                    if best.map(|(best_rank, _)| *rank < best_rank).unwrap_or(true) {
                        best = Some((*rank, index));
                    }
                }
            }
            let Some((_, index)) = best else {
                break;
            };
            let merged = format!("{}{}", parts[index], parts[index + 1]);
            parts.splice(index..index + 2, [merged]);
            if parts.len() == 1 {
                break;
            }
        }
        parts
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            if let Some(piece) = self.decoder.get(id) {
                for ch in piece.chars() {
                    if let Some(byte) = self.byte_decoder.get(&ch) {
                        bytes.push(*byte);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn pretokenize(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut tokens = Vec::new();
    let mut index = 0usize;
    while index < chars.len() {
        let start = chars[index].0;
        let rest = &text[start..];
        let mut matched: Option<usize> = None;
        for contraction in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            if rest.starts_with(contraction) {
                matched = Some(contraction.chars().count());
                break;
            }
        }
        if matched.is_none() {
            let first = chars[index].1;
            let space_prefix =
                first == ' ' && index + 1 < chars.len() && !chars[index + 1].1.is_whitespace();
            let class_start = if space_prefix { index + 1 } else { index };
            let class_char = chars[class_start].1;
            if class_char.is_alphabetic() || class_char.is_numeric() {
                let letter = class_char.is_alphabetic();
                let mut end = class_start + 1;
                while end < chars.len()
                    && if letter {
                        chars[end].1.is_alphabetic()
                    } else {
                        chars[end].1.is_numeric()
                    }
                {
                    end += 1;
                }
                matched = Some(end - index);
            } else if !class_char.is_whitespace() {
                let mut end = class_start + 1;
                while end < chars.len()
                    && !chars[end].1.is_whitespace()
                    && !chars[end].1.is_alphabetic()
                    && !chars[end].1.is_numeric()
                {
                    end += 1;
                }
                matched = Some(end - index);
            } else {
                let mut run_end = index;
                while run_end < chars.len() && chars[run_end].1.is_whitespace() {
                    run_end += 1;
                }
                let run_len = run_end - index;
                if run_end == chars.len() {
                    matched = Some(run_len);
                } else if run_len >= 2 {
                    matched = Some(run_len - 1);
                } else {
                    matched = Some(1);
                }
            }
        }
        let count = matched.unwrap_or(1).max(1);
        let end_byte = if index + count < chars.len() {
            chars[index + count].0
        } else {
            text.len()
        };
        tokens.push(&text[start..end_byte]);
        index += count;
    }
    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pretokenize_cases() {
        assert_eq!(pretokenize("Hello world"), vec!["Hello", " world"]);
        assert_eq!(pretokenize("don't"), vec!["don", "'t"]);
        assert_eq!(pretokenize("Hello  world"), vec!["Hello", " ", " world"]);
        assert_eq!(pretokenize("Hello world "), vec!["Hello", " world", " "]);
        assert_eq!(
            pretokenize("Translate the following:\nmi wile\n\n"),
            vec![
                "Translate",
                " the",
                " following",
                ":",
                "\n",
                "mi",
                " wile",
                "\n\n"
            ]
        );
        assert_eq!(pretokenize("abc123"), vec!["abc", "123"]);
        assert_eq!(pretokenize("a...b"), vec!["a", "...", "b"]);
    }

    #[test]
    fn byte_mapping_round_trip() {
        let map = bytes_to_unicode();
        assert_eq!(map.len(), 256);
        assert_eq!(map[&b' '], 'Ġ');
        assert_eq!(map[&b'\n'], 'Ċ');
    }
}
