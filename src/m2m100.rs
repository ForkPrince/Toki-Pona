use crate::nn::{
    embedding, get, layer_norm, linear, load_tensors, log_softmax_last_dim, softmax_last_dim,
    var_builder, BoxError,
};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use std::path::Path;

const D_MODEL: usize = 1024;
const N_LAYER: usize = 12;
const N_HEAD: usize = 16;
const HEAD_DIM: usize = D_MODEL / N_HEAD;
const EOS: u32 = 2;
const DECODER_START: u32 = 2;
const MAX_LENGTH: usize = 200;

struct Attention {
    k_w: Tensor,
    k_b: Tensor,
    q_w: Tensor,
    q_b: Tensor,
    v_w: Tensor,
    v_b: Tensor,
    out_w: Tensor,
    out_b: Tensor,
}

struct EncoderLayer {
    self_attn: Attention,
    self_attn_norm_w: Tensor,
    self_attn_norm_b: Tensor,
    fc1_w: Tensor,
    fc1_b: Tensor,
    fc2_w: Tensor,
    fc2_b: Tensor,
    final_norm_w: Tensor,
    final_norm_b: Tensor,
}

struct DecoderLayer {
    self_attn: Attention,
    self_attn_norm_w: Tensor,
    self_attn_norm_b: Tensor,
    encoder_attn: Attention,
    encoder_attn_norm_w: Tensor,
    encoder_attn_norm_b: Tensor,
    fc1_w: Tensor,
    fc1_b: Tensor,
    fc2_w: Tensor,
    fc2_b: Tensor,
    final_norm_w: Tensor,
    final_norm_b: Tensor,
}

pub struct M2m100 {
    shared: Tensor,
    encoder_positions: Tensor,
    encoder_layers: Vec<EncoderLayer>,
    encoder_norm_w: Tensor,
    encoder_norm_b: Tensor,
    decoder_positions: Tensor,
    decoder_layers: Vec<DecoderLayer>,
    decoder_norm_w: Tensor,
    decoder_norm_b: Tensor,
    final_logits_bias: Option<Tensor>,
}

fn load_attention(vb: &VarBuilder) -> Result<Attention, BoxError> {
    Ok(Attention {
        k_w: get(vb, "k_proj.weight")?,
        k_b: get(vb, "k_proj.bias")?,
        q_w: get(vb, "q_proj.weight")?,
        q_b: get(vb, "q_proj.bias")?,
        v_w: get(vb, "v_proj.weight")?,
        v_b: get(vb, "v_proj.bias")?,
        out_w: get(vb, "out_proj.weight")?,
        out_b: get(vb, "out_proj.bias")?,
    })
}

impl M2m100 {
    pub fn load(dir: &Path) -> Result<Self, BoxError> {
        let tensors = load_tensors(&dir.join("m2m100.safetensors"))?;
        let has_final_logits_bias = tensors.contains_key("final_logits_bias");
        let vb = var_builder(tensors);
        let model = vb.pp("model");
        let encoder = model.pp("encoder");
        let decoder = model.pp("decoder");
        let mut encoder_layers = Vec::with_capacity(N_LAYER);
        for index in 0..N_LAYER {
            let layer = encoder.pp(format!("layers.{index}"));
            encoder_layers.push(EncoderLayer {
                self_attn: load_attention(&layer.pp("self_attn"))?,
                self_attn_norm_w: get(&layer, "self_attn_layer_norm.weight")?,
                self_attn_norm_b: get(&layer, "self_attn_layer_norm.bias")?,
                fc1_w: get(&layer, "fc1.weight")?,
                fc1_b: get(&layer, "fc1.bias")?,
                fc2_w: get(&layer, "fc2.weight")?,
                fc2_b: get(&layer, "fc2.bias")?,
                final_norm_w: get(&layer, "final_layer_norm.weight")?,
                final_norm_b: get(&layer, "final_layer_norm.bias")?,
            });
        }
        let mut decoder_layers = Vec::with_capacity(N_LAYER);
        for index in 0..N_LAYER {
            let layer = decoder.pp(format!("layers.{index}"));
            decoder_layers.push(DecoderLayer {
                self_attn: load_attention(&layer.pp("self_attn"))?,
                self_attn_norm_w: get(&layer, "self_attn_layer_norm.weight")?,
                self_attn_norm_b: get(&layer, "self_attn_layer_norm.bias")?,
                encoder_attn: load_attention(&layer.pp("encoder_attn"))?,
                encoder_attn_norm_w: get(&layer, "encoder_attn_layer_norm.weight")?,
                encoder_attn_norm_b: get(&layer, "encoder_attn_layer_norm.bias")?,
                fc1_w: get(&layer, "fc1.weight")?,
                fc1_b: get(&layer, "fc1.bias")?,
                fc2_w: get(&layer, "fc2.weight")?,
                fc2_b: get(&layer, "fc2.bias")?,
                final_norm_w: get(&layer, "final_layer_norm.weight")?,
                final_norm_b: get(&layer, "final_layer_norm.bias")?,
            });
        }
        Ok(Self {
            shared: get(&model, "shared.weight")?,
            encoder_positions: get(&encoder, "embed_positions.weights")?,
            encoder_layers,
            encoder_norm_w: get(&encoder, "layer_norm.weight")?,
            encoder_norm_b: get(&encoder, "layer_norm.bias")?,
            decoder_positions: get(&decoder, "embed_positions.weights")?,
            decoder_layers,
            decoder_norm_w: get(&decoder, "layer_norm.weight")?,
            decoder_norm_b: get(&decoder, "layer_norm.bias")?,
            final_logits_bias: if has_final_logits_bias {
                Some(get(&vb, "final_logits_bias")?)
            } else {
                None
            },
        })
    }

    fn encode(&self, ids: &[u32]) -> Result<Tensor, BoxError> {
        let seq = ids.len();
        let positions: Vec<u32> = (2..2 + seq as u32).collect();
        let embedded = (embedding(&self.shared, ids)? * (D_MODEL as f64).sqrt())?;
        let mut hidden = (embedded + embedding(&self.encoder_positions, &positions)?)?
            .reshape((1, seq, D_MODEL))?;
        for layer in &self.encoder_layers {
            let normed = layer_norm(
                &hidden,
                &layer.self_attn_norm_w,
                &layer.self_attn_norm_b,
                1e-5,
            )?;
            let attended = attention(&layer.self_attn, &normed, &normed, None, None)?;
            hidden = (hidden + attended)?;
            let normed = layer_norm(&hidden, &layer.final_norm_w, &layer.final_norm_b, 1e-5)?;
            let feed = linear(&normed, &layer.fc1_w, Some(&layer.fc1_b))?.relu()?;
            let feed = linear(&feed, &layer.fc2_w, Some(&layer.fc2_b))?;
            hidden = (hidden + feed)?;
        }
        layer_norm(&hidden, &self.encoder_norm_w, &self.encoder_norm_b, 1e-5)
    }

    pub fn generate(
        &self,
        input_ids: &[u32],
        forced_bos: u32,
        candidates: usize,
    ) -> Result<Vec<Vec<u32>>, BoxError> {
        if candidates == 0 {
            return Err("candidates must be positive".into());
        }
        let encoder_hidden = self.encode(input_ids)?;
        let mut cross_cache: Vec<(Tensor, Tensor)> = Vec::with_capacity(N_LAYER);
        for layer in &self.decoder_layers {
            let key = split_heads(
                &linear(
                    &encoder_hidden,
                    &layer.encoder_attn.k_w,
                    Some(&layer.encoder_attn.k_b),
                )?,
                1,
            )?;
            let value = split_heads(
                &linear(
                    &encoder_hidden,
                    &layer.encoder_attn.v_w,
                    Some(&layer.encoder_attn.v_b),
                )?,
                1,
            )?;
            cross_cache.push((
                repeat_batch(&key, candidates)?,
                repeat_batch(&value, candidates)?,
            ));
        }
        if candidates == 1 {
            let mut sequence = vec![DECODER_START];
            let mut self_cache: Vec<Option<(Tensor, Tensor)>> =
                (0..N_LAYER).map(|_| None).collect();
            loop {
                let step = sequence.len() - 1;
                let current = [*sequence.last().unwrap_or(&EOS)];
                let logits = self.decoder_step(&current, step, &cross_cache, &mut self_cache)?;
                let next = if step == 0 {
                    forced_bos
                } else {
                    crate::gpt2::argmax(&logits.reshape((logits.dim(1)?,))?)?
                };
                sequence.push(next);
                if next == EOS || sequence.len() >= MAX_LENGTH {
                    break;
                }
            }
            return Ok(vec![sequence]);
        }
        let mut beams: Vec<Vec<u32>> = vec![vec![DECODER_START]; candidates];
        let mut beam_scores: Vec<f32> = vec![0.0; candidates];
        for score in beam_scores.iter_mut().skip(1) {
            *score = -1e9;
        }
        let mut self_cache: Vec<Option<(Tensor, Tensor)>> = (0..N_LAYER).map(|_| None).collect();
        let mut finished: Vec<(f32, Vec<u32>)> = Vec::new();
        loop {
            let cur_len = beams[0].len();
            let step = cur_len - 1;
            let current: Vec<u32> = beams
                .iter()
                .map(|beam| *beam.last().unwrap_or(&EOS))
                .collect();
            let logits = self.decoder_step(&current, step, &cross_cache, &mut self_cache)?;
            let log_probs = log_softmax_last_dim(&logits)?.to_vec2::<f32>()?;
            let mut expansions: Vec<(f32, usize, u32)> = Vec::new();
            for (beam_index, row) in log_probs.iter().enumerate() {
                if step == 0 {
                    expansions.push((beam_scores[beam_index], beam_index, forced_bos));
                } else {
                    for (token, log_prob) in row.iter().enumerate() {
                        expansions.push((
                            beam_scores[beam_index] + log_prob,
                            beam_index,
                            token as u32,
                        ));
                    }
                }
            }
            expansions.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            expansions.truncate(2 * candidates);
            let stopping: Vec<bool> = expansions
                .iter()
                .map(|(_, _, token)| *token == EOS || cur_len + 1 >= MAX_LENGTH)
                .collect();
            for (rank, (score, beam_index, token)) in expansions.iter().enumerate() {
                if rank < candidates && stopping[rank] {
                    let mut hypothesis = beams[*beam_index].clone();
                    hypothesis.push(*token);
                    finished.push((score / cur_len as f32, hypothesis));
                }
            }
            finished.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            finished.truncate(candidates);
            if finished.len() >= candidates || stopping.iter().all(|flag| *flag) {
                break;
            }
            let mut ranked: Vec<usize> = (0..expansions.len()).collect();
            ranked.sort_by(|a, b| {
                let score_a = expansions[*a].0 - if stopping[*a] { 1e9 } else { 0.0 };
                let score_b = expansions[*b].0 - if stopping[*b] { 1e9 } else { 0.0 };
                score_b
                    .partial_cmp(&score_a)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(b))
            });
            let mut next_beams = Vec::with_capacity(candidates);
            let mut next_scores = Vec::with_capacity(candidates);
            let mut next_indices = Vec::with_capacity(candidates);
            for rank in ranked.into_iter().take(candidates) {
                let (score, beam_index, token) = expansions[rank];
                let mut beam = beams[beam_index].clone();
                beam.push(token);
                next_beams.push(beam);
                next_scores.push(score - if stopping[rank] { 1e9 } else { 0.0 });
                next_indices.push(beam_index);
            }
            reorder_cache(&mut self_cache, &next_indices)?;
            beams = next_beams;
            beam_scores = next_scores;
        }
        Ok(finished.into_iter().map(|(_, beam)| beam).collect())
    }

    fn decoder_step(
        &self,
        current: &[u32],
        step: usize,
        cross_cache: &[(Tensor, Tensor)],
        self_cache: &mut [Option<(Tensor, Tensor)>],
    ) -> Result<Tensor, BoxError> {
        let batch = current.len();
        let positions = vec![(step + 2) as u32; batch];
        let embedded = (embedding(&self.shared, current)? * (D_MODEL as f64).sqrt())?;
        let mut hidden = (embedded + embedding(&self.decoder_positions, &positions)?)?
            .reshape((batch, 1, D_MODEL))?;
        for (index, layer) in self.decoder_layers.iter().enumerate() {
            let normed = layer_norm(
                &hidden,
                &layer.self_attn_norm_w,
                &layer.self_attn_norm_b,
                1e-5,
            )?;
            let attended = attention(
                &layer.self_attn,
                &normed,
                &normed,
                Some(&mut self_cache[index]),
                None,
            )?;
            hidden = (hidden + attended)?;
            let normed = layer_norm(
                &hidden,
                &layer.encoder_attn_norm_w,
                &layer.encoder_attn_norm_b,
                1e-5,
            )?;
            let (cross_key, cross_value) = &cross_cache[index];
            let attended = attention(
                &layer.encoder_attn,
                &normed,
                &normed,
                None,
                Some((cross_key, cross_value)),
            )?;
            hidden = (hidden + attended)?;
            let normed = layer_norm(&hidden, &layer.final_norm_w, &layer.final_norm_b, 1e-5)?;
            let feed = linear(&normed, &layer.fc1_w, Some(&layer.fc1_b))?.relu()?;
            let feed = linear(&feed, &layer.fc2_w, Some(&layer.fc2_b))?;
            hidden = (hidden + feed)?;
        }
        let hidden = layer_norm(&hidden, &self.decoder_norm_w, &self.decoder_norm_b, 1e-5)?;
        let hidden = hidden.reshape((batch, D_MODEL))?;
        let mut logits = self.shared.matmul(&hidden.t()?)?.t()?.contiguous()?;
        if let Some(bias) = &self.final_logits_bias {
            logits = logits.broadcast_add(&bias.reshape((bias.elem_count(),))?)?;
        }
        Ok(logits)
    }
}

fn split_heads(x: &Tensor, batch: usize) -> Result<Tensor, BoxError> {
    let seq = x.dim(1)?;
    Ok(x.reshape((batch, seq, N_HEAD, HEAD_DIM))?
        .transpose(1, 2)?
        .contiguous()?)
}

fn repeat_batch(x: &Tensor, batch: usize) -> Result<Tensor, BoxError> {
    if batch == 1 {
        return Ok(x.clone());
    }
    let parts: Vec<Tensor> = (0..batch).map(|_| x.clone()).collect();
    Ok(Tensor::cat(&parts, 0)?)
}

fn reorder_cache(
    cache: &mut [Option<(Tensor, Tensor)>],
    indices: &[usize],
) -> Result<(), BoxError> {
    let index = Tensor::new(
        indices
            .iter()
            .map(|value| *value as u32)
            .collect::<Vec<_>>(),
        &Device::Cpu,
    )?;
    for (key, value) in cache.iter_mut().flatten() {
        *key = key.index_select(&index, 0)?.contiguous()?;
        *value = value.index_select(&index, 0)?.contiguous()?;
    }
    Ok(())
}

fn attention(
    attn: &Attention,
    query_input: &Tensor,
    kv_input: &Tensor,
    cache: Option<&mut Option<(Tensor, Tensor)>>,
    precomputed_kv: Option<(&Tensor, &Tensor)>,
) -> Result<Tensor, BoxError> {
    let batch = query_input.dim(0)?;
    let seq = query_input.dim(1)?;
    let query = linear(query_input, &attn.q_w, Some(&attn.q_b))?;
    let query = (query * (HEAD_DIM as f64).powf(-0.5))?;
    let query = split_heads(&query, batch)?;
    let (key, value) = if let Some((key, value)) = precomputed_kv {
        (key.clone(), value.clone())
    } else {
        let mut key = split_heads(&linear(kv_input, &attn.k_w, Some(&attn.k_b))?, batch)?;
        let mut value = split_heads(&linear(kv_input, &attn.v_w, Some(&attn.v_b))?, batch)?;
        if let Some(cache) = cache {
            if let Some((past_key, past_value)) = &*cache {
                key = Tensor::cat(&[past_key, &key], 2)?;
                value = Tensor::cat(&[past_value, &value], 2)?;
            }
            *cache = Some((key.clone(), value.clone()));
        }
        (key, value)
    };
    let scores = query.matmul(&key.t()?)?;
    let weights = softmax_last_dim(&scores)?;
    let attended = weights.matmul(&value)?;
    let attended = attended.transpose(1, 2)?.reshape((batch, seq, D_MODEL))?;
    linear(&attended, &attn.out_w, Some(&attn.out_b))
}
