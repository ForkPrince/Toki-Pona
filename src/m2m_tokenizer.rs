use std::collections::HashMap;
use std::path::Path;

pub const LANG_CODES: [&str; 100] = [
    "af", "am", "ar", "ast", "az", "ba", "be", "bg", "bn", "br", "bs", "ca", "ceb", "cs", "cy",
    "da", "de", "el", "en", "es", "et", "fa", "ff", "fi", "fr", "fy", "ga", "gd", "gl", "gu", "ha",
    "he", "hi", "hr", "ht", "hu", "hy", "id", "ig", "ilo", "is", "it", "ja", "jv", "ka", "kk",
    "km", "kn", "ko", "lb", "lg", "ln", "lo", "lt", "lv", "mg", "mk", "ml", "mn", "mr", "ms", "my",
    "ne", "nl", "no", "ns", "oc", "or", "pa", "pl", "ps", "pt", "ro", "ru", "sd", "si", "sk", "sl",
    "so", "sq", "sr", "ss", "su", "sv", "sw", "ta", "th", "tl", "tn", "tr", "uk", "ur", "uz", "vi",
    "wo", "xh", "yi", "yo", "zh", "zu",
];

pub struct M2mTokenizer {
    encoder: HashMap<String, u32>,
    decoder: HashMap<u32, String>,
    pieces: HashMap<String, f32>,
    trie: Vec<u32>,
    normalized_table: Vec<u8>,
}

type BoxError = Box<dyn std::error::Error + Send + Sync>;

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u64, BoxError> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *data.get(*pos).ok_or("truncated protobuf")?;
        *pos += 1;
        result |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift > 63 {
            return Err("invalid protobuf varint".into());
        }
    }
}

enum Field<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
    Fixed64,
}

fn next_field<'a>(data: &'a [u8], pos: &mut usize) -> Result<Option<(u64, Field<'a>)>, BoxError> {
    if *pos >= data.len() {
        return Ok(None);
    }
    let tag = read_varint(data, pos)?;
    let number = tag >> 3;
    let wire = tag & 7;
    let field = match wire {
        0 => Field::Varint(read_varint(data, pos)?),
        2 => {
            let len = read_varint(data, pos)? as usize;
            let end = pos.checked_add(len).ok_or("invalid protobuf length")?;
            let bytes = data.get(*pos..end).ok_or("truncated protobuf")?;
            *pos = end;
            Field::Bytes(bytes)
        }
        5 => {
            let bytes = data.get(*pos..*pos + 4).ok_or("truncated protobuf")?;
            let mut fixed = [0u8; 4];
            fixed.copy_from_slice(bytes);
            *pos += 4;
            Field::Fixed32(fixed)
        }
        1 => {
            if *pos + 8 > data.len() {
                return Err("truncated protobuf".into());
            }
            *pos += 8;
            Field::Fixed64
        }
        _ => return Err("invalid protobuf wire type".into()),
    };
    Ok(Some((number, field)))
}

impl M2mTokenizer {
    pub fn load(dir: &Path) -> Result<Self, BoxError> {
        let vocab_text = std::fs::read_to_string(dir.join("m2m100-vocab.json"))?;
        let encoder: HashMap<String, u32> = serde_json::from_str(&vocab_text)?;
        let decoder = encoder
            .iter()
            .map(|(piece, id)| (*id, piece.clone()))
            .collect();
        let model = std::fs::read(dir.join("sentencepiece.bpe.model"))?;
        let mut pieces = HashMap::new();
        let mut charsmap: Vec<u8> = Vec::new();
        let mut pos = 0usize;
        while let Some((number, field)) = next_field(&model, &mut pos)? {
            match (number, field) {
                (1, Field::Bytes(piece_proto)) => {
                    let mut piece = String::new();
                    let mut score = 0f32;
                    let mut kind = 1u64;
                    let mut inner = 0usize;
                    while let Some((inner_number, inner_field)) =
                        next_field(piece_proto, &mut inner)?
                    {
                        match (inner_number, inner_field) {
                            (1, Field::Bytes(bytes)) => {
                                piece = String::from_utf8(bytes.to_vec())?;
                            }
                            (2, Field::Fixed32(bytes)) => {
                                score = f32::from_le_bytes(bytes);
                            }
                            (3, Field::Varint(value)) => kind = value,
                            _ => {}
                        }
                    }
                    if kind == 1 {
                        pieces.insert(piece, score);
                    }
                }
                (3, Field::Bytes(normalizer_proto)) => {
                    let mut inner = 0usize;
                    while let Some((inner_number, inner_field)) =
                        next_field(normalizer_proto, &mut inner)?
                    {
                        if let (2, Field::Bytes(bytes)) = (inner_number, inner_field) {
                            charsmap = bytes.to_vec();
                        }
                    }
                }
                _ => {}
            }
        }
        if charsmap.len() < 4 {
            return Err("missing precompiled charsmap".into());
        }
        let trie_size =
            u32::from_le_bytes([charsmap[0], charsmap[1], charsmap[2], charsmap[3]]) as usize;
        let trie_end = 4usize.checked_add(trie_size).ok_or("invalid charsmap")?;
        if trie_end > charsmap.len() || !trie_size.is_multiple_of(4) {
            return Err("invalid charsmap".into());
        }
        let trie = charsmap[4..trie_end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| u32::from_le_bytes(*bytes))
            .collect();
        let normalized_table = charsmap[trie_end..].to_vec();
        Ok(Self {
            encoder,
            decoder,
            pieces,
            trie,
            normalized_table,
        })
    }

    pub fn lang_id(&self, code: &str) -> Option<u32> {
        LANG_CODES
            .iter()
            .position(|candidate| *candidate == code)
            .map(|index| self.encoder.len() as u32 + index as u32)
    }

    pub fn encode(&self, text: &str, src_lang: &str) -> Option<Vec<u32>> {
        let lang_id = self.lang_id(src_lang)?;
        let mut ids = vec![lang_id];
        for piece in self.encode_pieces(text) {
            ids.push(self.encoder.get(&piece).copied().unwrap_or(3));
        }
        ids.push(2);
        Some(ids)
    }

    pub fn encode_pieces(&self, text: &str) -> Vec<String> {
        let normalized = self.normalize(text);
        if normalized.is_empty() {
            return Vec::new();
        }
        let mut symbols: Vec<(usize, usize)> = Vec::new();
        for (start, ch) in normalized.char_indices() {
            symbols.push((start, start + ch.len_utf8()));
        }
        loop {
            let mut best: Option<(f32, usize)> = None;
            for index in 0..symbols.len().saturating_sub(1) {
                let merged = &normalized[symbols[index].0..symbols[index + 1].1];
                if let Some(score) = self.pieces.get(merged) {
                    if best
                        .map(|(best_score, _)| *score > best_score)
                        .unwrap_or(true)
                    {
                        best = Some((*score, index));
                    }
                }
            }
            let Some((_, index)) = best else {
                break;
            };
            symbols[index].1 = symbols[index + 1].1;
            symbols.remove(index + 1);
        }
        symbols
            .into_iter()
            .map(|(start, end)| normalized[start..end].to_string())
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut output = String::new();
        for id in ids {
            if *id <= 3 || *id as usize >= self.encoder.len() {
                continue;
            }
            if let Some(piece) = self.decoder.get(id) {
                let surface = if self.pieces.contains_key(piece) {
                    piece.replace('\u{2581}', " ")
                } else {
                    piece.clone()
                };
                if output.is_empty() {
                    output.push_str(surface.trim_start_matches(' '));
                } else {
                    output.push_str(&surface);
                }
            }
        }
        output
    }

    pub fn normalize(&self, input: &str) -> String {
        if input.is_empty() {
            return String::new();
        }
        let mut rest = input;
        loop {
            let (replacement, consumed) = self.normalize_prefix(rest);
            if replacement != " " {
                break;
            }
            rest = &rest[consumed..];
            if rest.is_empty() {
                return String::new();
            }
        }
        let mut normalized = String::from("\u{2581}");
        let mut is_prev_space = true;
        while !rest.is_empty() {
            let (replacement, consumed) = self.normalize_prefix(rest);
            let mut piece = replacement.as_str();
            if is_prev_space {
                piece = piece.trim_start_matches(' ');
            }
            if !piece.is_empty() {
                for ch in piece.chars() {
                    if ch == ' ' {
                        normalized.push('\u{2581}');
                    } else {
                        normalized.push(ch);
                    }
                }
                is_prev_space = piece.ends_with(' ');
            }
            rest = &rest[consumed..];
        }
        while normalized.ends_with('\u{2581}') {
            normalized.truncate(normalized.len() - '\u{2581}'.len_utf8());
        }
        normalized
    }

    fn normalize_prefix(&self, input: &str) -> (String, usize) {
        let mut node_pos = 0usize;
        let mut longest: Option<(usize, usize)> = None;
        if let Some(unit) = self.trie.get(node_pos) {
            node_pos ^= offset(*unit);
            for (index, byte) in input.bytes().enumerate() {
                if byte == 0 {
                    break;
                }
                node_pos ^= byte as usize;
                let Some(unit) = self.trie.get(node_pos) else {
                    break;
                };
                if label(*unit) != byte as u32 {
                    break;
                }
                node_pos ^= offset(*unit);
                if has_leaf(*unit) {
                    if let Some(leaf) = self.trie.get(node_pos) {
                        longest = Some((value(*leaf) as usize, index + 1));
                    }
                }
            }
        }
        match longest {
            Some((table_offset, consumed)) => {
                let tail = &self.normalized_table[table_offset.min(self.normalized_table.len())..];
                let end = tail
                    .iter()
                    .position(|byte| *byte == 0)
                    .unwrap_or(tail.len());
                (String::from_utf8_lossy(&tail[..end]).into_owned(), consumed)
            }
            None => {
                let ch = input.chars().next().unwrap_or('\u{fffd}');
                (ch.to_string(), ch.len_utf8())
            }
        }
    }
}

fn has_leaf(unit: u32) -> bool {
    (unit >> 8) & 1 == 1
}

fn value(unit: u32) -> u32 {
    unit & 0x7fff_ffff
}

fn label(unit: u32) -> u32 {
    unit & 0x8000_00ff
}

fn offset(unit: u32) -> usize {
    ((unit >> 10) << ((unit & (1 << 9)) >> 6)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lang_ids() {
        assert_eq!(LANG_CODES.len(), 100);
        assert_eq!(LANG_CODES.iter().position(|code| *code == "en"), Some(18));
        assert_eq!(LANG_CODES.iter().position(|code| *code == "tl"), Some(87));
    }
}
