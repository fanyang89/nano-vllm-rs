use anyhow::{Result, bail, ensure};

use crate::gguf::GgmlType;

#[cfg(any(feature = "cpu", feature = "cuda"))]
pub mod cube;
pub mod host;

pub const Q4_K_BLOCK_VALUES: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 2 + 2 + 12 + 128;
pub const Q5_K_BLOCK_VALUES: usize = 256;
pub const Q5_K_BLOCK_BYTES: usize = 2 + 2 + 12 + 32 + 128;
pub const Q8_0_BLOCK_VALUES: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 2 + 32;
pub const Q6_K_BLOCK_VALUES: usize = 256;
pub const Q6_K_BLOCK_BYTES: usize = 128 + 64 + 16 + 2;

pub fn dequantize(kind: GgmlType, data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    match kind {
        GgmlType::Q4K => dequantize_q4_k(data, element_count),
        GgmlType::Q5K => dequantize_q5_k(data, element_count),
        GgmlType::Q8_0 => dequantize_q8_0(data, element_count),
        GgmlType::Q6K => dequantize_q6_k(data, element_count),
        _ => bail!("unsupported packed quantization type: {kind:?}"),
    }
}

pub fn dequantize_q5_k(data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    validate_blocks(
        data,
        element_count,
        Q5_K_BLOCK_VALUES,
        Q5_K_BLOCK_BYTES,
        "Q5_K",
    )?;
    let mut output = Vec::with_capacity(element_count);
    for block in data.chunks_exact(Q5_K_BLOCK_BYTES) {
        let delta = read_f16(&block[0..2]);
        let delta_min = read_f16(&block[2..4]);
        let scales = &block[4..16];
        let high_bits = &block[16..48];
        let quants = &block[48..];
        for group in 0..4 {
            for half in 0..2 {
                let scale_index = group * 2 + half;
                let (scale, min) = scale_min(scale_index, scales);
                let high_mask = 1u8 << scale_index;
                for index in 0..32 {
                    let packed = quants[group * 32 + index];
                    let low = if half == 0 {
                        packed & 0x0f
                    } else {
                        packed >> 4
                    };
                    let high = if high_bits[index] & high_mask != 0 {
                        16
                    } else {
                        0
                    };
                    output
                        .push(delta * scale as f32 * (low + high) as f32 - delta_min * min as f32);
                }
            }
        }
    }
    Ok(output)
}

pub fn dequantize_q6_k(data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    validate_blocks(
        data,
        element_count,
        Q6_K_BLOCK_VALUES,
        Q6_K_BLOCK_BYTES,
        "Q6_K",
    )?;
    let mut output = Vec::with_capacity(element_count);
    for block in data.chunks_exact(Q6_K_BLOCK_BYTES) {
        let delta = read_f16(&block[208..210]);
        for half_block in 0..2 {
            let ql_base = half_block * 64;
            let qh_base = 128 + half_block * 32;
            let scale_base = 192 + half_block * 8;
            for quarter in 0..4 {
                for index in 0..32 {
                    let ql_index = ql_base + index + (quarter % 2) * 32;
                    let low = if quarter < 2 {
                        block[ql_index] & 0x0f
                    } else {
                        block[ql_index] >> 4
                    };
                    let high = (block[qh_base + index] >> (quarter * 2)) & 0x03;
                    let quant = (low | (high << 4)) as i8 - 32;
                    let scale = block[scale_base + quarter * 2 + index / 16] as i8;
                    output.push(delta * scale as f32 * quant as f32);
                }
            }
        }
    }
    Ok(output)
}

pub fn dequantize_q4_k(data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    validate_blocks(
        data,
        element_count,
        Q4_K_BLOCK_VALUES,
        Q4_K_BLOCK_BYTES,
        "Q4_K",
    )?;
    let mut output = Vec::with_capacity(element_count);
    for block in data.chunks_exact(Q4_K_BLOCK_BYTES) {
        dequantize_q4_k_block(block, &mut output);
    }
    Ok(output)
}

pub fn dequantize_q8_0(data: &[u8], element_count: usize) -> Result<Vec<f32>> {
    validate_blocks(
        data,
        element_count,
        Q8_0_BLOCK_VALUES,
        Q8_0_BLOCK_BYTES,
        "Q8_0",
    )?;
    let mut output = Vec::with_capacity(element_count);
    for block in data.chunks_exact(Q8_0_BLOCK_BYTES) {
        let delta = read_f16(&block[0..2]);
        output.extend(block[2..].iter().map(|value| *value as i8 as f32 * delta));
    }
    Ok(output)
}

pub fn matvec(
    kind: GgmlType,
    data: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>> {
    ensure!(input.len() == cols, "matvec input width mismatch");
    let row_bytes = row_bytes(kind, cols)?;
    ensure!(
        data.len() == rows * row_bytes,
        "quantized matrix byte size mismatch"
    );

    let mut output = Vec::with_capacity(rows);
    for row in data.chunks_exact(row_bytes) {
        output.push(dot_row(kind, row, input)?);
    }
    Ok(output)
}

pub fn expert_matvec(
    kind: GgmlType,
    data: &[u8],
    shape: [usize; 3],
    expert: usize,
    input: &[f32],
) -> Result<Vec<f32>> {
    let [experts, rows, cols] = shape;
    ensure!(expert < experts, "expert index out of range");
    let row_bytes = row_bytes(kind, cols)?;
    let expert_bytes = rows
        .checked_mul(row_bytes)
        .ok_or_else(|| anyhow::anyhow!("expert tensor byte size overflows"))?;
    ensure!(
        data.len() == experts * expert_bytes,
        "quantized expert tensor byte size mismatch"
    );
    let start = expert * expert_bytes;
    matvec(kind, &data[start..start + expert_bytes], rows, cols, input)
}

fn dot_row(kind: GgmlType, data: &[u8], input: &[f32]) -> Result<f32> {
    match kind {
        GgmlType::Q4K => {
            validate_blocks(
                data,
                input.len(),
                Q4_K_BLOCK_VALUES,
                Q4_K_BLOCK_BYTES,
                "Q4_K row",
            )?;
            let mut sum = 0.0;
            for (block, values) in data
                .chunks_exact(Q4_K_BLOCK_BYTES)
                .zip(input.chunks_exact(Q4_K_BLOCK_VALUES))
            {
                sum += dot_q4_k_block(block, values);
            }
            Ok(sum)
        }
        GgmlType::Q5K => {
            validate_blocks(
                data,
                input.len(),
                Q5_K_BLOCK_VALUES,
                Q5_K_BLOCK_BYTES,
                "Q5_K row",
            )?;
            let dequantized = dequantize_q5_k(data, input.len())?;
            Ok(dequantized
                .iter()
                .zip(input)
                .map(|(weight, value)| weight * value)
                .sum())
        }
        GgmlType::Q8_0 => {
            validate_blocks(
                data,
                input.len(),
                Q8_0_BLOCK_VALUES,
                Q8_0_BLOCK_BYTES,
                "Q8_0 row",
            )?;
            let mut sum = 0.0;
            for (block, values) in data
                .chunks_exact(Q8_0_BLOCK_BYTES)
                .zip(input.chunks_exact(Q8_0_BLOCK_VALUES))
            {
                let delta = read_f16(&block[0..2]);
                for (quant, value) in block[2..].iter().zip(values) {
                    sum += *quant as i8 as f32 * delta * value;
                }
            }
            Ok(sum)
        }
        GgmlType::Q6K => {
            validate_blocks(
                data,
                input.len(),
                Q6_K_BLOCK_VALUES,
                Q6_K_BLOCK_BYTES,
                "Q6_K row",
            )?;
            let dequantized = dequantize_q6_k(data, input.len())?;
            Ok(dequantized
                .iter()
                .zip(input)
                .map(|(weight, value)| weight * value)
                .sum())
        }
        _ => bail!("unsupported packed matvec type: {kind:?}"),
    }
}

fn dot_q4_k_block(block: &[u8], input: &[f32]) -> f32 {
    let delta = read_f16(&block[0..2]);
    let delta_min = read_f16(&block[2..4]);
    let scales = &block[4..16];
    let quants = &block[16..];
    let mut sum = 0.0;

    for group in 0..4 {
        let (scale_low, min_low) = scale_min(group * 2, scales);
        let (scale_high, min_high) = scale_min(group * 2 + 1, scales);
        let quant_base = group * 32;
        let input_base = group * 64;
        let d_low = delta * scale_low as f32;
        let m_low = delta_min * min_low as f32;
        let d_high = delta * scale_high as f32;
        let m_high = delta_min * min_high as f32;

        for index in 0..32 {
            let packed = quants[quant_base + index];
            sum += (d_low * (packed & 0x0f) as f32 - m_low) * input[input_base + index];
            sum += (d_high * (packed >> 4) as f32 - m_high) * input[input_base + 32 + index];
        }
    }
    sum
}

fn dequantize_q4_k_block(block: &[u8], output: &mut Vec<f32>) {
    let delta = read_f16(&block[0..2]);
    let delta_min = read_f16(&block[2..4]);
    let scales = &block[4..16];
    let quants = &block[16..];

    for group in 0..4 {
        let (scale_low, min_low) = scale_min(group * 2, scales);
        let (scale_high, min_high) = scale_min(group * 2 + 1, scales);
        let quant_base = group * 32;
        let d_low = delta * scale_low as f32;
        let m_low = delta_min * min_low as f32;
        let d_high = delta * scale_high as f32;
        let m_high = delta_min * min_high as f32;

        output.extend(
            quants[quant_base..quant_base + 32]
                .iter()
                .map(|value| d_low * (value & 0x0f) as f32 - m_low),
        );
        output.extend(
            quants[quant_base..quant_base + 32]
                .iter()
                .map(|value| d_high * (value >> 4) as f32 - m_high),
        );
    }
}

fn scale_min(index: usize, scales: &[u8]) -> (u8, u8) {
    if index < 4 {
        (scales[index] & 0x3f, scales[index + 4] & 0x3f)
    } else {
        (
            (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4),
            (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4),
        )
    }
}

fn row_bytes(kind: GgmlType, cols: usize) -> Result<usize> {
    let (block_values, block_bytes) = match kind {
        GgmlType::Q4K => (Q4_K_BLOCK_VALUES, Q4_K_BLOCK_BYTES),
        GgmlType::Q5K => (Q5_K_BLOCK_VALUES, Q5_K_BLOCK_BYTES),
        GgmlType::Q8_0 => (Q8_0_BLOCK_VALUES, Q8_0_BLOCK_BYTES),
        GgmlType::Q6K => (Q6_K_BLOCK_VALUES, Q6_K_BLOCK_BYTES),
        _ => bail!("unsupported packed matrix type: {kind:?}"),
    };
    ensure!(
        cols.is_multiple_of(block_values),
        "matrix width must be divisible by {block_values} for {kind:?}"
    );
    Ok(cols / block_values * block_bytes)
}

fn validate_blocks(
    data: &[u8],
    element_count: usize,
    block_values: usize,
    block_bytes: usize,
    name: &str,
) -> Result<()> {
    ensure!(
        element_count.is_multiple_of(block_values),
        "{name} element count must be divisible by {block_values}"
    );
    ensure!(
        data.len() == element_count / block_values * block_bytes,
        "{name} byte size mismatch"
    );
    Ok(())
}

fn read_f16(bytes: &[u8]) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dequantizes_q8_0_and_computes_matvec() {
        let mut block = Vec::with_capacity(Q8_0_BLOCK_BYTES);
        block.extend(half::f16::from_f32(0.5).to_bits().to_le_bytes());
        block.extend((0..32).map(|value| (value as i8 - 16) as u8));

        let values = dequantize_q8_0(&block, 32).unwrap();
        assert_eq!(values[0], -8.0);
        assert_eq!(values[31], 7.5);

        let input = vec![1.0; 32];
        let output = matvec(GgmlType::Q8_0, &block, 1, 32, &input).unwrap();
        assert_eq!(output, vec![-8.0]);
    }

    #[test]
    fn dequantizes_q4_k_and_computes_matvec() {
        let mut block = vec![0; Q4_K_BLOCK_BYTES];
        block[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&half::f16::from_f32(0.25).to_bits().to_le_bytes());
        block[4..8].fill(1);
        block[8..12].fill(2);
        block[12..16].fill(0x21);
        for (index, value) in block[16..].iter_mut().enumerate() {
            let low = (index % 16) as u8;
            let high = 15 - low;
            *value = low | (high << 4);
        }

        let values = dequantize_q4_k(&block, 256).unwrap();
        assert_eq!(values[0], -0.5);
        assert_eq!(values[15], 7.0);
        assert_eq!(values[32], 7.0);

        let input = vec![1.0; 256];
        let output = matvec(GgmlType::Q4K, &block, 1, 256, &input).unwrap();
        let expected = values.iter().sum::<f32>();
        assert!((output[0] - expected).abs() < 1e-4);

        let experts = [block.clone(), block].concat();
        assert_eq!(
            expert_matvec(GgmlType::Q4K, &experts, [2, 1, 256], 1, &input).unwrap(),
            output
        );
    }

    #[test]
    fn dequantizes_q5_k_and_computes_matvec() {
        let mut block = vec![0; Q5_K_BLOCK_BYTES];
        block[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        block[2..4].copy_from_slice(&half::f16::from_f32(0.25).to_bits().to_le_bytes());
        block[4..8].fill(1);
        block[8..12].fill(2);
        block[12..16].fill(0x21);
        for (index, value) in block[16..48].iter_mut().enumerate() {
            *value = index as u8;
        }
        for (index, value) in block[48..].iter_mut().enumerate() {
            let low = (index % 16) as u8;
            *value = low | ((15 - low) << 4);
        }

        let values = dequantize_q5_k(&block, 256).unwrap();
        assert_eq!(values[0], -0.5);
        assert_eq!(values[1], 8.0);
        assert_eq!(values[32], 7.0);
        assert_eq!(values[68], 9.5);
        let output = matvec(GgmlType::Q5K, &block, 1, 256, &vec![1.0; 256]).unwrap();
        assert!((output[0] - values.iter().sum::<f32>()).abs() < 1e-4);
    }

    #[test]
    fn dequantizes_q6_k_and_computes_matvec() {
        let mut block = vec![0; Q6_K_BLOCK_BYTES];
        block[192..208].fill(1);
        block[208..210].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());

        let values = dequantize_q6_k(&block, 256).unwrap();
        assert_eq!(values, vec![-16.0; 256]);
        assert_eq!(
            matvec(GgmlType::Q6K, &block, 1, 256, &vec![1.0; 256]).unwrap(),
            vec![-4096.0]
        );
    }
}
