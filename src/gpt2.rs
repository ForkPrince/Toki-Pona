use crate::nn::{
    conv1d, embedding, get, layer_norm, load_tensors, softmax_last_dim, var_builder, BoxError,
};
use candle_core::{Device, Tensor};
use std::path::Path;

const N_LAYER: usize = 12;
const N_EMBD: usize = 768;
const N_HEAD: usize = 12;
const HEAD_DIM: usize = N_EMBD / N_HEAD;
const EOS: u32 = 50256;

struct Block {
    ln1_w: Tensor,
    ln1_b: Tensor,
    c_attn_w: Tensor,
    c_attn_b: Tensor,
    c_proj_w: Tensor,
    c_proj_b: Tensor,
    ln2_w: Tensor,
    ln2_b: Tensor,
    c_fc_w: Tensor,
    c_fc_b: Tensor,
    mlp_proj_w: Tensor,
    mlp_proj_b: Tensor,
}

pub struct Gpt2 {
    wte: Tensor,
    wpe: Tensor,
    blocks: Vec<Block>,
    ln_f_w: Tensor,
    ln_f_b: Tensor,
}

type Cache = Vec<Option<(Tensor, Tensor)>>;

impl Gpt2 {
    pub fn load(dir: &Path) -> Result<Self, BoxError> {
        let tensors = load_tensors(&dir.join("gpt2.safetensors"))?;
        let vb = var_builder(tensors);
        let root = vb.pp("transformer");
        let mut blocks = Vec::with_capacity(N_LAYER);
        for index in 0..N_LAYER {
            let block = root.pp(format!("h.{index}"));
            blocks.push(Block {
                ln1_w: get(&block, "ln_1.weight")?,
                ln1_b: get(&block, "ln_1.bias")?,
                c_attn_w: get(&block, "attn.c_attn.weight")?,
                c_attn_b: get(&block, "attn.c_attn.bias")?,
                c_proj_w: get(&block, "attn.c_proj.weight")?,
                c_proj_b: get(&block, "attn.c_proj.bias")?,
                ln2_w: get(&block, "ln_2.weight")?,
                ln2_b: get(&block, "ln_2.bias")?,
                c_fc_w: get(&block, "mlp.c_fc.weight")?,
                c_fc_b: get(&block, "mlp.c_fc.bias")?,
                mlp_proj_w: get(&block, "mlp.c_proj.weight")?,
                mlp_proj_b: get(&block, "mlp.c_proj.bias")?,
            });
        }
        Ok(Self {
            wte: get(&root, "wte.weight")?,
            wpe: get(&root, "wpe.weight")?,
            blocks,
            ln_f_w: get(&root, "ln_f.weight")?,
            ln_f_b: get(&root, "ln_f.bias")?,
        })
    }

    fn forward(
        &self,
        ids: &[u32],
        start_pos: usize,
        cache: &mut Cache,
    ) -> Result<Tensor, BoxError> {
        let seq = ids.len();
        let positions: Vec<u32> = (start_pos as u32..(start_pos + seq) as u32).collect();
        let mut hidden = (embedding(&self.wte, ids)? + embedding(&self.wpe, &positions)?)?
            .reshape((1, seq, N_EMBD))?;
        for (index, block) in self.blocks.iter().enumerate() {
            let normed = layer_norm(&hidden, &block.ln1_w, &block.ln1_b, 1e-5)?;
            let qkv = conv1d(&normed, &block.c_attn_w, &block.c_attn_b)?;
            let query = qkv.narrow(2, 0, N_EMBD)?;
            let key = qkv.narrow(2, N_EMBD, N_EMBD)?;
            let value = qkv.narrow(2, 2 * N_EMBD, N_EMBD)?;
            let query = split_heads(&query, seq)?;
            let mut key = split_heads(&key, seq)?;
            let mut value = split_heads(&value, seq)?;
            if let Some((past_key, past_value)) = &cache[index] {
                key = Tensor::cat(&[past_key, &key], 2)?;
                value = Tensor::cat(&[past_value, &value], 2)?;
            }
            cache[index] = Some((key.clone(), value.clone()));
            let total = key.dim(2)?;
            let mut scores = (query.matmul(&key.t()?)? / (HEAD_DIM as f64).sqrt())?;
            if seq > 1 {
                let mask = causal_mask(seq, total, start_pos)?;
                scores = scores.broadcast_add(&mask)?;
            }
            let weights = softmax_last_dim(&scores)?;
            let attended = weights.matmul(&value)?;
            let attended = attended.transpose(1, 2)?.reshape((1, seq, N_EMBD))?;
            let projected = conv1d(&attended, &block.c_proj_w, &block.c_proj_b)?;
            hidden = (hidden + projected)?;
            let normed = layer_norm(&hidden, &block.ln2_w, &block.ln2_b, 1e-5)?;
            let feed = conv1d(&normed, &block.c_fc_w, &block.c_fc_b)?.gelu()?;
            let feed = conv1d(&feed, &block.mlp_proj_w, &block.mlp_proj_b)?;
            hidden = (hidden + feed)?;
        }
        let hidden = layer_norm(&hidden, &self.ln_f_w, &self.ln_f_b, 1e-5)?;
        let last = hidden.narrow(1, seq - 1, 1)?.reshape((N_EMBD,))?;
        let logits = self.wte.matmul(&last.reshape((N_EMBD, 1))?)?;
        Ok(logits.reshape((logits.dim(0)?,))?)
    }

    pub fn generate(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
    ) -> Result<Vec<u32>, BoxError> {
        if prompt_ids.is_empty() || prompt_ids.len() + max_new_tokens > 1024 {
            return Err("prompt too long".into());
        }
        let mut cache: Cache = (0..N_LAYER).map(|_| None).collect();
        let mut logits = self.forward(prompt_ids, 0, &mut cache)?;
        let mut generated = Vec::new();
        for step in 0..max_new_tokens {
            let next = argmax(&logits)?;
            generated.push(next);
            if next == EOS || step + 1 == max_new_tokens {
                break;
            }
            logits = self.forward(&[next], prompt_ids.len() + step, &mut cache)?;
        }
        Ok(generated)
    }
}

fn split_heads(x: &Tensor, seq: usize) -> Result<Tensor, BoxError> {
    Ok(x.reshape((1, seq, N_HEAD, HEAD_DIM))?
        .transpose(1, 2)?
        .contiguous()?)
}

fn causal_mask(seq: usize, total: usize, start_pos: usize) -> Result<Tensor, BoxError> {
    let mut values = vec![0f32; seq * total];
    for row in 0..seq {
        for col in 0..total {
            if col > start_pos + row {
                values[row * total + col] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Tensor::from_vec(values, (1, 1, seq, total), &Device::Cpu)?)
}

pub fn argmax(logits: &Tensor) -> Result<u32, BoxError> {
    let values = logits.to_vec1::<f32>()?;
    let mut best = 0usize;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    Ok(best as u32)
}
