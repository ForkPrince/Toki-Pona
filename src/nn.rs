use candle_core::{DType, Device, Tensor};
use candle_nn::{LayerNorm, Module, VarBuilder};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

pub fn load_tensors(path: &Path) -> Result<HashMap<String, Tensor>, BoxError> {
    let mut file = std::fs::File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut header_len_bytes = [0u8; 8];
    file.read_exact(&mut header_len_bytes)?;
    let header_len = u64::from_le_bytes(header_len_bytes);
    if header_len > 100_000_000 || 8 + header_len > file_len {
        return Err("invalid safetensors header".into());
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let header: serde_json::Value = serde_json::from_slice(&header_bytes)?;
    let entries = header.as_object().ok_or("invalid safetensors header")?;
    let data_start = 8 + header_len;
    let mut tensors = HashMap::new();
    for (name, entry) in entries {
        if name == "__metadata__" {
            continue;
        }
        if entry.get("dtype").and_then(|value| value.as_str()) != Some("F32") {
            continue;
        }
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(|value| value.as_array())
            .ok_or("invalid safetensors shape")?
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .map(|value| value as usize)
                    .ok_or("invalid safetensors shape")
            })
            .collect::<Result<_, _>>()?;
        let offsets = entry
            .get("data_offsets")
            .and_then(|value| value.as_array())
            .ok_or("invalid safetensors offsets")?;
        if offsets.len() != 2 {
            return Err("invalid safetensors offsets".into());
        }
        let start = offsets[0].as_u64().ok_or("invalid safetensors offsets")?;
        let end = offsets[1].as_u64().ok_or("invalid safetensors offsets")?;
        let count: usize = shape.iter().product();
        if end < start || end - start != (count as u64) * 4 || data_start + end > file_len {
            return Err("invalid safetensors offsets".into());
        }
        file.seek(SeekFrom::Start(data_start + start))?;
        let mut bytes = vec![0u8; (end - start) as usize];
        file.read_exact(&mut bytes)?;
        let values: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        let tensor = if shape.is_empty() {
            Tensor::new(values[0], &Device::Cpu)?
        } else {
            Tensor::from_vec(values, shape, &Device::Cpu)?
        };
        tensors.insert(name.clone(), tensor);
    }
    Ok(tensors)
}

pub fn var_builder(tensors: HashMap<String, Tensor>) -> VarBuilder<'static> {
    VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu)
}

pub fn get(vb: &VarBuilder, name: &str) -> Result<Tensor, BoxError> {
    Ok(vb.get_unchecked(name)?)
}

fn apply_matrix(x: &Tensor, weight: &Tensor, transpose: bool) -> Result<Tensor, BoxError> {
    let dims = x.dims().to_vec();
    let last = *dims.last().ok_or("tensor has no dimensions")?;
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let flat = x.reshape((rows, last))?;
    let out = if transpose {
        weight.matmul(&flat.t()?)?.t()?.contiguous()?
    } else {
        flat.matmul(weight)?
    };
    let out_dim = out.dim(1)?;
    let mut shape = dims[..dims.len() - 1].to_vec();
    shape.push(out_dim);
    Ok(out.reshape(shape)?)
}

pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor, BoxError> {
    let mut y = apply_matrix(x, weight, true)?;
    if let Some(bias) = bias {
        y = y.broadcast_add(bias)?;
    }
    Ok(y)
}

pub fn conv1d(x: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor, BoxError> {
    Ok(apply_matrix(x, weight, false)?.broadcast_add(bias)?)
}

pub fn layer_norm(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    eps: f64,
) -> Result<Tensor, BoxError> {
    let norm = LayerNorm::new(weight.clone(), bias.clone(), eps);
    Ok(norm.forward(&x.contiguous()?)?)
}

pub fn embedding(weight: &Tensor, ids: &[u32]) -> Result<Tensor, BoxError> {
    let index = Tensor::new(ids, &Device::Cpu)?;
    Ok(weight.index_select(&index, 0)?)
}

pub fn log_softmax_last_dim(x: &Tensor) -> Result<Tensor, BoxError> {
    Ok(candle_nn::ops::log_softmax(x, candle_core::D::Minus1)?)
}

pub fn softmax_last_dim(x: &Tensor) -> Result<Tensor, BoxError> {
    Ok(candle_nn::ops::softmax_last_dim(x)?)
}
