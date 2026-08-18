use std::collections::HashMap;
use std::fs::File;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
pub use ggus::GGmlType as GgmlType;
use ggus::{GGuf, GGufMetaDataValueType, GGufMetaMap, GGufMetaMapExt, GGufReader};
use memmap2::{Mmap, MmapOptions};

pub struct GgufFile {
    path: PathBuf,
    data: Arc<Mmap>,
    data_offset: usize,
    metadata: HashMap<String, MetadataInfo>,
    tensors: HashMap<String, TensorInfo>,
}

#[derive(Debug, Clone)]
struct MetadataInfo {
    kind: GGufMetaDataValueType,
    offset: usize,
    byte_len: usize,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub kind: GgmlType,
    pub offset: usize,
    pub byte_len: usize,
}

#[derive(Clone)]
pub struct GgufTensorBytes {
    data: Arc<Mmap>,
    range: Range<usize>,
}

impl GgufTensorBytes {
    pub fn as_slice(&self) -> &[u8] {
        &self.data[self.range.clone()]
    }

    pub fn len(&self) -> usize {
        self.range.len()
    }

    pub fn is_empty(&self) -> bool {
        self.range.is_empty()
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path)
            .with_context(|| format!("failed to open GGUF file {}", path.display()))?;
        // The mapping is read-only and remains owned by GgufFile for every stored byte range.
        let data = Arc::new(
            unsafe { MmapOptions::new().map(&file) }
                .with_context(|| format!("failed to mmap GGUF file {}", path.display()))?,
        );

        let (data_offset, metadata, tensors) = {
            let parsed =
                GGuf::new(&data).map_err(|err| anyhow!("failed to parse GGUF: {err:?}"))?;
            let base = data.as_ptr() as usize;
            let data_offset = parsed.data.as_ptr() as usize - base;

            let mut metadata = HashMap::with_capacity(parsed.meta_kvs.len());
            for (name, value) in &parsed.meta_kvs {
                let bytes = value.value_bytes();
                let offset = bytes.as_ptr() as usize - base;
                metadata.insert(
                    (*name).to_string(),
                    MetadataInfo {
                        kind: value.ty(),
                        offset,
                        byte_len: bytes.len(),
                    },
                );
            }

            let mut tensors = HashMap::with_capacity(parsed.tensors.len());
            for (name, meta) in &parsed.tensors {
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
            (data_offset, metadata, tensors)
        };

        Ok(Self {
            path: path.to_path_buf(),
            data,
            data_offset,
            metadata,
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
        let range = self.tensor_range(name)?;
        Ok(&self.data[range])
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<GgufTensorBytes> {
        Ok(GgufTensorBytes {
            data: self.data.clone(),
            range: self.tensor_range(name)?,
        })
    }

    fn tensor_range(&self, name: &str) -> Result<Range<usize>> {
        let info = self.tensor_info(name)?;
        let start = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| anyhow!("GGUF tensor {name} byte offset overflows"))?;
        let end = start
            .checked_add(info.byte_len)
            .ok_or_else(|| anyhow!("GGUF tensor {name} byte range overflows"))?;
        ensure!(
            end <= self.data.len(),
            "GGUF tensor {name} extends past data"
        );
        Ok(start..end)
    }

    pub fn metadata_contains(&self, key: &str) -> bool {
        self.metadata.contains_key(key)
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.get_str(key).ok()
    }

    pub fn metadata_usize_any(&self, keys: &[&str]) -> Option<usize> {
        keys.iter().find_map(|key| self.get_usize(key).ok())
    }

    pub fn metadata_u32(&self, key: &str) -> Option<u32> {
        self.get_u32(key).ok()
    }

    pub fn metadata_f64(&self, key: &str) -> Option<f64> {
        let (kind, bytes) = self.get(key)?;
        let mut reader = GGufReader::new(bytes);
        match kind {
            GGufMetaDataValueType::F32 => reader.read::<f32>().ok().map(f64::from),
            GGufMetaDataValueType::F64 => reader.read::<f64>().ok(),
            _ => None,
        }
    }

    pub fn metadata_bool(&self, key: &str) -> Option<bool> {
        self.get_bool(key).ok()
    }

    pub fn metadata_str_array_len(&self, key: &str) -> Option<usize> {
        self.get_str_arr(key).ok().map(|values| values.len())
    }

    pub fn metadata_usize_array(&self, key: &str) -> Option<Vec<usize>> {
        let (kind, bytes) = self.get(key)?;
        if kind != GGufMetaDataValueType::Array {
            return None;
        }
        let mut reader = GGufReader::new(bytes);
        let (element_kind, len) = reader.read_arr_header().ok()?;
        let mut values = Vec::with_capacity(len);
        for _ in 0..len {
            let value = match element_kind {
                GGufMetaDataValueType::U8 => usize::from(reader.read::<u8>().ok()?),
                GGufMetaDataValueType::U16 => usize::from(reader.read::<u16>().ok()?),
                GGufMetaDataValueType::U32 => usize::try_from(reader.read::<u32>().ok()?).ok()?,
                GGufMetaDataValueType::U64 => usize::try_from(reader.read::<u64>().ok()?).ok()?,
                GGufMetaDataValueType::I8 => usize::try_from(reader.read::<i8>().ok()?).ok()?,
                GGufMetaDataValueType::I16 => usize::try_from(reader.read::<i16>().ok()?).ok()?,
                GGufMetaDataValueType::I32 => usize::try_from(reader.read::<i32>().ok()?).ok()?,
                GGufMetaDataValueType::I64 => usize::try_from(reader.read::<i64>().ok()?).ok()?,
                GGufMetaDataValueType::Bool => usize::from(reader.read_bool().ok()?),
                _ => return None,
            };
            values.push(value);
        }
        Some(values)
    }
}

impl GGufMetaMap for GgufFile {
    fn get(&self, key: &str) -> Option<(GGufMetaDataValueType, &[u8])> {
        let info = self.metadata.get(key)?;
        let end = info.offset.checked_add(info.byte_len)?;
        self.data
            .get(info.offset..end)
            .map(|bytes| (info.kind, bytes))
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
        let tensor_bytes = file.tensor_bytes("weight").unwrap();
        drop(file);
        assert_eq!(tensor_bytes.len(), 24);
        assert_eq!(&tensor_bytes.as_slice()[..4], &1.0f32.to_le_bytes());
    }

    #[test]
    fn parses_rank_three_tensor_and_integer_array() {
        let mut bytes = Vec::new();
        push_u32(&mut bytes, GGUF_MAGIC);
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 1);
        push_u64(&mut bytes, 2);

        push_string(&mut bytes, "general.alignment");
        push_u32(&mut bytes, GGufMetaDataValueType::U32 as u32);
        push_u32(&mut bytes, 32);

        push_string(&mut bytes, "qwen35moe.attention.recurrent_layers");
        push_u32(&mut bytes, GGufMetaDataValueType::Array as u32);
        push_u32(&mut bytes, GGufMetaDataValueType::U32 as u32);
        push_u64(&mut bytes, 3);
        for value in [1, 1, 0] {
            push_u32(&mut bytes, value);
        }

        push_string(&mut bytes, "blk.0.ffn_gate_exps.weight");
        push_u32(&mut bytes, 3);
        push_u64(&mut bytes, 2);
        push_u64(&mut bytes, 3);
        push_u64(&mut bytes, 4);
        push_u32(&mut bytes, GgmlType::F32 as u32);
        push_u64(&mut bytes, 0);

        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        bytes.resize(bytes.len() + 2 * 3 * 4 * size_of::<f32>(), 0);

        let path =
            std::env::temp_dir().join(format!("nano-vllm-rs-rank3-{}.gguf", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let file = GgufFile::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert_eq!(
            file.metadata_usize_array("qwen35moe.attention.recurrent_layers"),
            Some(vec![1, 1, 0])
        );
        assert_eq!(
            file.tensor_info("blk.0.ffn_gate_exps.weight")
                .unwrap()
                .shape,
            vec![4, 3, 2]
        );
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
