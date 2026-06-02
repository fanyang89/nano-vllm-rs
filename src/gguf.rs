use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, ensure};
pub use ggus::GGmlType as GgmlType;
use ggus::{GGuf, GGufMetaMapExt};

pub struct GgufFile {
    path: PathBuf,
    _data: &'static [u8],
    file: GGuf<'static>,
    tensors: HashMap<String, TensorInfo>,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub kind: GgmlType,
    pub offset: usize,
    pub byte_len: usize,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read GGUF file {}", path.display()))?;
        let data: &'static [u8] = Box::leak(bytes.into_boxed_slice());
        let file = GGuf::new(data).map_err(|err| anyhow!("failed to parse GGUF: {err:?}"))?;

        let mut tensors = HashMap::with_capacity(file.tensors.len());
        for (name, meta) in &file.tensors {
            let info = meta.to_info();
            let shape = logical_shape(info.shape())?;
            let tensor_info = TensorInfo {
                name: (*name).to_string(),
                shape,
                kind: info.ty(),
                offset: info.offset(),
                byte_len: info.nbytes(),
            };
            tensors.insert((*name).to_string(), tensor_info);
        }

        Ok(Self {
            path: path.to_path_buf(),
            _data: data,
            file,
            tensors,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn tensors(&self) -> &HashMap<String, TensorInfo> {
        &self.tensors
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing GGUF tensor key: {name}"))
    }

    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let info = self.tensor_info(name)?;
        let start = info.offset;
        let end = start
            .checked_add(info.byte_len)
            .ok_or_else(|| anyhow!("GGUF tensor {name} byte range overflows"))?;
        ensure!(
            end <= self.file.data.len(),
            "GGUF tensor {name} extends past data"
        );
        Ok(&self.file.data[start..end])
    }

    pub fn metadata_contains(&self, key: &str) -> bool {
        self.file.meta_kvs.contains_key(key)
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.file.get_str(key).ok()
    }

    pub fn metadata_usize_any(&self, keys: &[&str]) -> Option<usize> {
        keys.iter().find_map(|key| self.file.get_usize(key).ok())
    }

    pub fn metadata_u32(&self, key: &str) -> Option<u32> {
        self.file.get_u32(key).ok()
    }

    pub fn metadata_f64(&self, key: &str) -> Option<f64> {
        self.file.get_f32(key).ok().map(f64::from)
    }

    pub fn metadata_str_array_len(&self, key: &str) -> Option<usize> {
        self.file.get_str_arr(key).ok().map(|values| values.len())
    }
}

fn logical_shape(ggml_shape: &[u64]) -> Result<Vec<usize>> {
    ggml_shape
        .iter()
        .rev()
        .map(|dim| usize::try_from(*dim).context("GGUF tensor dimension does not fit usize"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GGUF_MAGIC: u32 = 0x4655_4747;

    #[test]
    fn parses_minimal_f32_gguf() {
        let mut bytes = Vec::new();
        push_u32(&mut bytes, GGUF_MAGIC);
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 1);
        push_u64(&mut bytes, 2);

        push_string(&mut bytes, "general.architecture");
        push_u32(&mut bytes, 8);
        push_string(&mut bytes, "qwen3");

        push_string(&mut bytes, "general.alignment");
        push_u32(&mut bytes, 4);
        push_u32(&mut bytes, 32);

        push_string(&mut bytes, "weight");
        push_u32(&mut bytes, 2);
        push_u64(&mut bytes, 2);
        push_u64(&mut bytes, 3);
        push_u32(&mut bytes, GgmlType::F32 as u32);
        push_u64(&mut bytes, 0);

        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        for value in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            bytes.extend(value.to_le_bytes());
        }

        let path =
            std::env::temp_dir().join(format!("nano-vllm-rs-test-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();

        let file = GgufFile::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert_eq!(file.metadata_str("general.architecture"), Some("qwen3"));
        let info = file.tensor_info("weight").unwrap();
        assert_eq!(info.shape, vec![3, 2]);
        assert_eq!(info.kind, GgmlType::F32);
        assert_eq!(file.tensor_data("weight").unwrap().len(), 24);
    }

    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend(value.to_le_bytes());
    }

    fn push_u64(bytes: &mut Vec<u8>, value: u64) {
        bytes.extend(value.to_le_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        push_u64(bytes, value.len() as u64);
        bytes.extend(value.as_bytes());
    }
}
