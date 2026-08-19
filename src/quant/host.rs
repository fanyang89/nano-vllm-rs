use anyhow::{bail, ensure, Result};

use crate::gguf::GgmlType;

use super::{Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES};

pub const Q8_K_BLOCK_VALUES: usize = 256;
pub const Q8_K_BLOCK_BYTES: usize = 4 + Q8_K_BLOCK_VALUES + Q8_K_BLOCK_VALUES / 16 * 2;

/// Quantizes contiguous 256-value blocks to GGML's intermediate Q8_K layout.
pub fn quantize_q8_k(values: &[f32]) -> Result<Vec<u8>> {
    ensure!(
        values.len().is_multiple_of(Q8_K_BLOCK_VALUES),
        "Q8_K element count must be divisible by {Q8_K_BLOCK_VALUES}"
    );
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "Q8_K input values must be finite"
    );

    let capacity = values
        .len()
        .checked_div(Q8_K_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q8_K_BLOCK_BYTES))
        .ok_or_else(|| anyhow::anyhow!("Q8_K byte size overflows"))?;
    let mut output = vec![0; capacity];
    quantize_q8_k_into(values, &mut output)?;
    Ok(output)
}

/// Quantizes into an exactly-sized caller-owned Q8_K buffer.
pub(crate) fn quantize_q8_k_into(values: &[f32], output: &mut [u8]) -> Result<()> {
    ensure!(
        values.len().is_multiple_of(Q8_K_BLOCK_VALUES),
        "Q8_K element count must be divisible by {Q8_K_BLOCK_VALUES}"
    );
    let expected_bytes = values
        .len()
        .checked_div(Q8_K_BLOCK_VALUES)
        .and_then(|blocks| blocks.checked_mul(Q8_K_BLOCK_BYTES))
        .ok_or_else(|| anyhow::anyhow!("Q8_K byte size overflows"))?;
    ensure!(
        output.len() == expected_bytes,
        "Q8_K output byte size mismatch"
    );
    ensure!(
        values.iter().all(|value| value.is_finite()),
        "Q8_K input values must be finite"
    );

    for (values, output) in values
        .chunks_exact(Q8_K_BLOCK_VALUES)
        .zip(output.chunks_exact_mut(Q8_K_BLOCK_BYTES))
    {
        let mut max = 0.0_f32;
        let mut amax = 0.0_f32;
        for &value in values {
            let abs = value.abs();
            if abs > amax {
                amax = abs;
                max = value;
            }
        }

        if amax == 0.0 {
            output.fill(0);
            continue;
        }

        let inverse_scale = -127.0 / max;
        let scale = 1.0 / inverse_scale;
        output[..4].copy_from_slice(&scale.to_le_bytes());

        let mut block_sums = [0_i16; Q8_K_BLOCK_VALUES / 16];
        for (index, &value) in values.iter().enumerate() {
            let quant = (inverse_scale * value).round_ties_even() as i32;
            let quant = quant.min(127) as i8;
            output[4 + index] = quant as u8;
            block_sums[index / 16] += quant as i16;
        }

        for (index, sum) in block_sums.into_iter().enumerate() {
            let offset = 4 + Q8_K_BLOCK_VALUES + index * 2;
            output[offset..offset + 2].copy_from_slice(&sum.to_le_bytes());
        }
    }

    Ok(())
}

/// Computes a packed-weight dot product against reusable Q8_K activations.
pub fn dot_qk_q8_k(kind: GgmlType, weights: &[u8], activations: &[u8]) -> Result<f32> {
    let (block_bytes, name) = match kind {
        GgmlType::Q4K => (Q4_K_BLOCK_BYTES, "Q4_K"),
        GgmlType::Q5K => (Q5_K_BLOCK_BYTES, "Q5_K"),
        GgmlType::Q6K => (Q6_K_BLOCK_BYTES, "Q6_K"),
        _ => bail!("unsupported Q8_K dot weight type: {kind:?}"),
    };
    validate_dot_blocks(weights, block_bytes, name, activations)?;
    Ok(dot_qk_q8_k_unchecked(kind, weights, activations))
}

/// Computes a dot product after the caller has validated both packed row layouts.
pub(crate) fn dot_qk_q8_k_unchecked(kind: GgmlType, weights: &[u8], activations: &[u8]) -> f32 {
    match kind {
        GgmlType::Q4K => dot_q4_k_q8_k_unchecked(weights, activations),
        GgmlType::Q5K => dot_q5_k_q8_k_unchecked(weights, activations),
        GgmlType::Q6K => dot_q6_k_q8_k_unchecked(weights, activations),
        _ => unreachable!("packed expert kind was validated"),
    }
}

pub fn dot_q4_k_q8_k(weights: &[u8], activations: &[u8]) -> Result<f32> {
    validate_dot_blocks(weights, Q4_K_BLOCK_BYTES, "Q4_K", activations)?;
    Ok(dot_q4_k_q8_k_unchecked(weights, activations))
}

fn dot_q4_k_q8_k_unchecked(weights: &[u8], activations: &[u8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected at runtime and the caller validated both block layouts.
        return unsafe { dot_q4_k_q8_k_avx2(weights, activations) };
    }

    dot_q4_k_q8_k_scalar(weights, activations)
}

fn dot_q4_k_q8_k_scalar(weights: &[u8], activations: &[u8]) -> f32 {
    let mut result = 0.0;

    for (weight, activation) in weights
        .chunks_exact(Q4_K_BLOCK_BYTES)
        .zip(activations.chunks_exact(Q8_K_BLOCK_BYTES))
    {
        let d = read_f16(weight, 0);
        let dmin = read_f16(weight, 2);
        let scales = &weight[4..16];
        let quants = &weight[16..];
        let activation_scale = read_f32(activation, 0);
        let activation_quants = &activation[4..4 + Q8_K_BLOCK_VALUES];
        let mut scaled_dot = 0_i32;
        let mut min_dot = 0_i32;

        for group in 0..8 {
            let (scale, min) = scale_min(group, scales);
            let quant_base = group / 2 * 32;
            let activation_base = group * 32;
            let mut dot = 0_i32;
            for index in 0..32 {
                let packed = quants[quant_base + index];
                let quant = if group % 2 == 0 {
                    packed & 0x0f
                } else {
                    packed >> 4
                };
                let activation = activation_quants[activation_base + index] as i8 as i32;
                dot += quant as i32 * activation;
            }
            scaled_dot += scale as i32 * dot;
            min_dot += min as i32
                * (q8_k_block_sum(activation, group * 2)
                    + q8_k_block_sum(activation, group * 2 + 1));
        }

        result += activation_scale * (d * scaled_dot as f32 - dmin * min_dot as f32);
    }

    result
}

pub fn dot_q5_k_q8_k(weights: &[u8], activations: &[u8]) -> Result<f32> {
    validate_dot_blocks(weights, Q5_K_BLOCK_BYTES, "Q5_K", activations)?;
    Ok(dot_q5_k_q8_k_unchecked(weights, activations))
}

fn dot_q5_k_q8_k_unchecked(weights: &[u8], activations: &[u8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected at runtime and the caller validated both block layouts.
        return unsafe { dot_q5_k_q8_k_avx2(weights, activations) };
    }

    dot_q5_k_q8_k_scalar(weights, activations)
}

fn dot_q5_k_q8_k_scalar(weights: &[u8], activations: &[u8]) -> f32 {
    let mut result = 0.0;

    for (weight, activation) in weights
        .chunks_exact(Q5_K_BLOCK_BYTES)
        .zip(activations.chunks_exact(Q8_K_BLOCK_BYTES))
    {
        let d = read_f16(weight, 0);
        let dmin = read_f16(weight, 2);
        let scales = &weight[4..16];
        let high_bits = &weight[16..48];
        let quants = &weight[48..];
        let activation_scale = read_f32(activation, 0);
        let activation_quants = &activation[4..4 + Q8_K_BLOCK_VALUES];
        let mut scaled_dot = 0_i32;
        let mut min_dot = 0_i32;

        for group in 0..8 {
            let (scale, min) = scale_min(group, scales);
            let quant_base = group / 2 * 32;
            let activation_base = group * 32;
            let high_mask = 1_u8 << group;
            let mut dot = 0_i32;
            for index in 0..32 {
                let packed = quants[quant_base + index];
                let low = if group % 2 == 0 {
                    packed & 0x0f
                } else {
                    packed >> 4
                };
                let quant = low + u8::from(high_bits[index] & high_mask != 0) * 16;
                let activation = activation_quants[activation_base + index] as i8 as i32;
                dot += quant as i32 * activation;
            }
            scaled_dot += scale as i32 * dot;
            min_dot += min as i32
                * (q8_k_block_sum(activation, group * 2)
                    + q8_k_block_sum(activation, group * 2 + 1));
        }

        result += activation_scale * (d * scaled_dot as f32 - dmin * min_dot as f32);
    }

    result
}

pub fn dot_q6_k_q8_k(weights: &[u8], activations: &[u8]) -> Result<f32> {
    validate_dot_blocks(weights, Q6_K_BLOCK_BYTES, "Q6_K", activations)?;
    Ok(dot_q6_k_q8_k_unchecked(weights, activations))
}

fn dot_q6_k_q8_k_unchecked(weights: &[u8], activations: &[u8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected at runtime and the caller validated both block layouts.
        return unsafe { dot_q6_k_q8_k_avx2(weights, activations) };
    }

    dot_q6_k_q8_k_scalar(weights, activations)
}

fn dot_q6_k_q8_k_scalar(weights: &[u8], activations: &[u8]) -> f32 {
    let mut result = 0.0;

    for (weight, activation) in weights
        .chunks_exact(Q6_K_BLOCK_BYTES)
        .zip(activations.chunks_exact(Q8_K_BLOCK_BYTES))
    {
        let d = read_f16(weight, 208);
        let activation_scale = read_f32(activation, 0);
        let activation_quants = &activation[4..4 + Q8_K_BLOCK_VALUES];
        let mut scaled_dot = 0_i32;

        for group in 0..16 {
            let mut unsigned_dot = 0_i32;
            let group_start = group * 16;
            for (group_index, &activation) in activation_quants[group_start..group_start + 16]
                .iter()
                .enumerate()
            {
                let index = group_start + group_index;
                let half = index / 128;
                let quarter = index % 128 / 32;
                let within = index % 32;
                let packed = weight[half * 64 + within + quarter % 2 * 32];
                let low = if quarter < 2 {
                    packed & 0x0f
                } else {
                    packed >> 4
                };
                let high = (weight[128 + half * 32 + within] >> (quarter * 2)) & 0x03;
                let quant = (low | high << 4) as i32;
                unsigned_dot += quant * activation as i8 as i32;
            }
            let scale = weight[192 + group] as i8 as i32;
            scaled_dot += scale * (unsigned_dot - 32 * q8_k_block_sum(activation, group));
        }

        result += d * activation_scale * scaled_dot as f32;
    }

    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot_q4_k_q8_k_avx2(weights: &[u8], activations: &[u8]) -> f32 {
    use std::arch::x86_64::*;

    let nibble_mask = _mm256_set1_epi8(0x0f);
    let mut result = 0.0;

    for (weight, activation) in weights
        .chunks_exact(Q4_K_BLOCK_BYTES)
        .zip(activations.chunks_exact(Q8_K_BLOCK_BYTES))
    {
        let d = read_f16(weight, 0);
        let dmin = read_f16(weight, 2);
        let scales = &weight[4..16];
        let quants = &weight[16..];
        let activation_scale = read_f32(activation, 0);
        let activation_quants = &activation[4..4 + Q8_K_BLOCK_VALUES];
        let mut scaled_dot = _mm256_setzero_si256();

        for chunk in 0..4 {
            let low_group = chunk * 2;
            let high_group = low_group + 1;
            let (low_scale, _) = scale_min(low_group, scales);
            let (high_scale, _) = scale_min(high_group, scales);
            let packed = load_256(quants, chunk * 32);
            let low = _mm256_and_si256(packed, nibble_mask);
            let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibble_mask);

            let low_products = scaled_dot_products(
                low,
                load_256(activation_quants, low_group * 32),
                low_scale as i16,
            );
            let high_products = scaled_dot_products(
                high,
                load_256(activation_quants, high_group * 32),
                high_scale as i16,
            );
            scaled_dot =
                _mm256_add_epi32(scaled_dot, _mm256_add_epi32(low_products, high_products));
        }

        let scaled_dot = horizontal_sum_i32x8(scaled_dot);
        let min_dot = min_dot_avx2(scales, activation);
        result += activation_scale * (d * scaled_dot as f32 - dmin * min_dot as f32);
    }

    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot_q5_k_q8_k_avx2(weights: &[u8], activations: &[u8]) -> f32 {
    use std::arch::x86_64::*;

    let nibble_mask = _mm256_set1_epi8(0x0f);
    let high_value = _mm256_set1_epi8(16);
    let mut result = 0.0;

    for (weight, activation) in weights
        .chunks_exact(Q5_K_BLOCK_BYTES)
        .zip(activations.chunks_exact(Q8_K_BLOCK_BYTES))
    {
        let d = read_f16(weight, 0);
        let dmin = read_f16(weight, 2);
        let scales = &weight[4..16];
        let high_bits = load_256(weight, 16);
        let quants = &weight[48..];
        let activation_scale = read_f32(activation, 0);
        let activation_quants = &activation[4..4 + Q8_K_BLOCK_VALUES];
        let mut scaled_dot = _mm256_setzero_si256();

        for group in 0..8 {
            let (scale, _) = scale_min(group, scales);
            let quant_base = group / 2 * 32;
            let activation_base = group * 32;
            let packed = load_256(quants, quant_base);
            let activation_values = load_256(activation_quants, activation_base);
            let low = if group % 2 == 0 {
                _mm256_and_si256(packed, nibble_mask)
            } else {
                _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibble_mask)
            };
            let high_mask = _mm256_set1_epi8((1_u8 << group) as i8);
            let high = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_and_si256(high_bits, high_mask), high_mask),
                high_value,
            );
            let quant = _mm256_or_si256(low, high);
            scaled_dot = _mm256_add_epi32(
                scaled_dot,
                scaled_dot_products(quant, activation_values, scale as i16),
            );
        }

        let scaled_dot = horizontal_sum_i32x8(scaled_dot);
        let min_dot = min_dot_avx2(scales, activation);
        result += activation_scale * (d * scaled_dot as f32 - dmin * min_dot as f32);
    }

    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dot_q6_k_q8_k_avx2(weights: &[u8], activations: &[u8]) -> f32 {
    use std::arch::x86_64::*;

    let low_mask = _mm256_set1_epi8(0x0f);
    let high_mask = _mm256_set1_epi8(0x03);
    let mut result = 0.0;

    for (weight, activation) in weights
        .chunks_exact(Q6_K_BLOCK_BYTES)
        .zip(activations.chunks_exact(Q8_K_BLOCK_BYTES))
    {
        let d = read_f16(weight, 208);
        let activation_scale = read_f32(activation, 0);
        let activation_quants = &activation[4..4 + Q8_K_BLOCK_VALUES];
        let mut scaled_dot = _mm256_setzero_si256();

        for chunk in 0..8 {
            let half = chunk / 4;
            let quarter = chunk % 4;
            let packed_low = load_256(weight, half * 64 + quarter % 2 * 32);
            let packed_high = load_256(weight, 128 + half * 32);
            let activation_values = load_256(activation_quants, chunk * 32);
            let low = if quarter < 2 {
                _mm256_and_si256(packed_low, low_mask)
            } else {
                _mm256_and_si256(_mm256_srli_epi16::<4>(packed_low), low_mask)
            };
            let high = match quarter {
                0 => _mm256_and_si256(packed_high, high_mask),
                1 => _mm256_and_si256(_mm256_srli_epi16::<2>(packed_high), high_mask),
                2 => _mm256_and_si256(_mm256_srli_epi16::<4>(packed_high), high_mask),
                3 => _mm256_and_si256(_mm256_srli_epi16::<6>(packed_high), high_mask),
                _ => unreachable!(),
            };
            let quant = _mm256_or_si256(low, _mm256_slli_epi16::<4>(high));
            let group = chunk * 2;
            let scales = _mm256_set_m128i(
                _mm_set1_epi16(weight[192 + group + 1] as i8 as i16),
                _mm_set1_epi16(weight[192 + group] as i8 as i16),
            );
            let pairs = _mm256_maddubs_epi16(quant, activation_values);
            scaled_dot = _mm256_add_epi32(scaled_dot, _mm256_madd_epi16(pairs, scales));
        }

        let q8_sums = load_256(activation, 4 + Q8_K_BLOCK_VALUES);
        let scales = _mm256_cvtepi8_epi16(load_128(weight, 192));
        let offset = _mm256_slli_epi32::<5>(_mm256_madd_epi16(q8_sums, scales));
        let scaled_dot = horizontal_sum_i32x8(_mm256_sub_epi32(scaled_dot, offset));
        result += d * activation_scale * scaled_dot as f32;
    }

    result
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn load_256(bytes: &[u8], offset: usize) -> std::arch::x86_64::__m256i {
    let bytes = &bytes[offset..][..32];
    // SAFETY: the safe slice operations above established a 32-byte range, and loadu is unaligned.
    unsafe { std::arch::x86_64::_mm256_loadu_si256(bytes.as_ptr().cast()) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn load_128(bytes: &[u8], offset: usize) -> std::arch::x86_64::__m128i {
    let bytes = &bytes[offset..][..16];
    // SAFETY: the safe slice operations above established a 16-byte range, and loadu is unaligned.
    unsafe { std::arch::x86_64::_mm_loadu_si128(bytes.as_ptr().cast()) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn scaled_dot_products(
    unsigned: std::arch::x86_64::__m256i,
    signed: std::arch::x86_64::__m256i,
    scale: i16,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;

    let pairs = _mm256_maddubs_epi16(unsigned, signed);
    _mm256_madd_epi16(pairs, _mm256_set1_epi16(scale))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn min_dot_avx2(scales: &[u8], activation: &[u8]) -> i32 {
    use std::arch::x86_64::*;

    let mut mins = [0_i16; 16];
    for group in 0..8 {
        let min = scale_min(group, scales).1 as i16;
        mins[group * 2] = min;
        mins[group * 2 + 1] = min;
    }
    let mins = load_256_i16(&mins);
    let q8_sums = load_256(activation, 4 + Q8_K_BLOCK_VALUES);
    horizontal_sum_i32x8(_mm256_madd_epi16(mins, q8_sums))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn load_256_i16(values: &[i16; 16]) -> std::arch::x86_64::__m256i {
    // SAFETY: the fixed-size array provides 32 readable bytes, and loadu is unaligned.
    unsafe { std::arch::x86_64::_mm256_loadu_si256(values.as_ptr().cast()) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn horizontal_sum_i32x8(values: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;

    horizontal_sum_i32(_mm_add_epi32(
        _mm256_castsi256_si128(values),
        _mm256_extracti128_si256::<1>(values),
    ))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn horizontal_sum_i32(values: std::arch::x86_64::__m128i) -> i32 {
    use std::arch::x86_64::*;

    let pairs = _mm_add_epi32(values, _mm_shuffle_epi32::<0b_1011_0001>(values));
    let total = _mm_add_epi32(pairs, _mm_shuffle_epi32::<0b_0100_1110>(pairs));
    _mm_cvtsi128_si32(total)
}

fn validate_dot_blocks(
    weights: &[u8],
    weight_block_bytes: usize,
    weight_name: &str,
    activations: &[u8],
) -> Result<()> {
    ensure!(
        weights.len().is_multiple_of(weight_block_bytes),
        "{weight_name} byte size must be divisible by {weight_block_bytes}"
    );
    ensure!(
        activations.len().is_multiple_of(Q8_K_BLOCK_BYTES),
        "Q8_K byte size must be divisible by {Q8_K_BLOCK_BYTES}"
    );
    ensure!(
        weights.len() / weight_block_bytes == activations.len() / Q8_K_BLOCK_BYTES,
        "{weight_name} and Q8_K block count mismatch"
    );
    Ok(())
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

fn q8_k_block_sum(block: &[u8], index: usize) -> i32 {
    let offset = 4 + Q8_K_BLOCK_VALUES + index * 2;
    i16::from_le_bytes([block[offset], block[offset + 1]]) as i32
}

fn read_f16(bytes: &[u8], offset: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32()
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{dequantize_q4_k, dequantize_q5_k, dequantize_q6_k};

    #[test]
    fn quantizes_q8_k_with_ggml_layout_and_rounding() {
        let mut values = vec![0.0; Q8_K_BLOCK_VALUES * 2];
        values[0] = 2.0;
        values[1] = -1.0;
        values[2] = 1.0;
        for (index, value) in values[16..Q8_K_BLOCK_VALUES].iter_mut().enumerate() {
            *value = (index as i32 % 17 - 8) as f32 * 0.125;
        }

        let packed = quantize_q8_k(&values).unwrap();
        assert_eq!(packed.len(), Q8_K_BLOCK_BYTES * 2);
        assert_eq!(read_f32(&packed, 0), -2.0 / 127.0);
        assert_eq!(&packed[4..7], &[(-127_i8) as u8, 64, (-64_i8) as u8]);
        assert_eq!(i16::from_le_bytes([packed[260], packed[261]]), -127);
        for group in 0..Q8_K_BLOCK_VALUES / 16 {
            let expected: i16 = packed[4 + group * 16..4 + (group + 1) * 16]
                .iter()
                .map(|&quant| quant as i8 as i16)
                .sum();
            let offset = 4 + Q8_K_BLOCK_VALUES + group * 2;
            assert_eq!(
                i16::from_le_bytes([packed[offset], packed[offset + 1]]),
                expected
            );
        }
        assert!(packed[Q8_K_BLOCK_BYTES..].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn direct_q4_k_dot_matches_dequantized_reference() {
        compare_direct_dot(
            Q4_K_BLOCK_BYTES,
            dequantize_q4_k,
            dot_q4_k_q8_k_scalar,
            dot_q4_k_q8_k,
        );
    }

    #[test]
    fn direct_q5_k_dot_matches_dequantized_reference() {
        compare_direct_dot(
            Q5_K_BLOCK_BYTES,
            dequantize_q5_k,
            dot_q5_k_q8_k_scalar,
            dot_q5_k_q8_k,
        );
    }

    #[test]
    fn direct_q6_k_dot_matches_dequantized_reference() {
        compare_direct_dot(
            Q6_K_BLOCK_BYTES,
            dequantize_q6_k,
            dot_q6_k_q8_k_scalar,
            dot_q6_k_q8_k,
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_dots_match_scalar_randomized() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }

        compare_avx2_dot(Q4_K_BLOCK_BYTES, dot_q4_k_q8_k_scalar, dot_q4_k_q8_k_avx2);
        compare_avx2_dot(Q5_K_BLOCK_BYTES, dot_q5_k_q8_k_scalar, dot_q5_k_q8_k_avx2);
        compare_avx2_dot(Q6_K_BLOCK_BYTES, dot_q6_k_q8_k_scalar, dot_q6_k_q8_k_avx2);
    }

    #[test]
    fn direct_dots_accept_empty_inputs() {
        assert_eq!(dot_q4_k_q8_k(&[], &[]).unwrap(), 0.0);
        assert_eq!(dot_q5_k_q8_k(&[], &[]).unwrap(), 0.0);
        assert_eq!(dot_q6_k_q8_k(&[], &[]).unwrap(), 0.0);
    }

    #[test]
    fn rejects_malformed_quantization_inputs() {
        assert!(quantize_q8_k(&vec![0.0; Q8_K_BLOCK_VALUES - 1]).is_err());
        let mut non_finite = vec![0.0; Q8_K_BLOCK_VALUES];
        non_finite[17] = f32::NAN;
        assert!(quantize_q8_k(&non_finite).is_err());
    }

    #[test]
    fn rejects_malformed_dot_block_lengths() {
        type Dot = fn(&[u8], &[u8]) -> Result<f32>;

        let activation = vec![0; Q8_K_BLOCK_BYTES];
        let cases: [(usize, Dot); 3] = [
            (Q4_K_BLOCK_BYTES, dot_q4_k_q8_k),
            (Q5_K_BLOCK_BYTES, dot_q5_k_q8_k),
            (Q6_K_BLOCK_BYTES, dot_q6_k_q8_k),
        ];

        for (weight_bytes, dot) in cases {
            assert!(dot(&vec![0; weight_bytes - 1], &activation).is_err());
            assert!(dot(&vec![0; weight_bytes], &activation[..activation.len() - 1]).is_err());
            assert!(dot(&vec![0; weight_bytes * 2], &activation).is_err());
        }
    }

    #[test]
    fn dispatches_supported_weight_types() {
        let activation = vec![0; Q8_K_BLOCK_BYTES];
        assert_eq!(
            dot_qk_q8_k(GgmlType::Q4K, &[0; Q4_K_BLOCK_BYTES], &activation).unwrap(),
            0.0
        );
        assert!(dot_qk_q8_k(GgmlType::Q8_0, &[], &[]).is_err());
    }

    fn compare_direct_dot(
        block_bytes: usize,
        dequantize: fn(&[u8], usize) -> Result<Vec<f32>>,
        scalar_dot: fn(&[u8], &[u8]) -> f32,
        direct_dot: fn(&[u8], &[u8]) -> Result<f32>,
    ) {
        for seed in [1, 0x1234_5678, 0xdead_beef] {
            let mut state = seed;
            let mut weights = random_bytes(&mut state, block_bytes * 3);
            set_weight_scales(&mut weights, block_bytes);
            let input: Vec<f32> = (0..Q8_K_BLOCK_VALUES * 3)
                .map(|_| (next_u32(&mut state) as i32 as f32) / i32::MAX as f32 * 3.0)
                .collect();
            let activations = quantize_q8_k(&input).unwrap();

            let weight_values = dequantize(&weights, input.len()).unwrap();
            let activation_values = dequantize_q8_k_reference(&activations);
            let expected: f32 = weight_values
                .iter()
                .zip(&activation_values)
                .map(|(weight, activation)| weight * activation)
                .sum();
            let scalar = scalar_dot(&weights, &activations);
            let dispatched = direct_dot(&weights, &activations).unwrap();
            let tolerance = expected.abs().max(1.0) * 1e-4;
            assert!(
                (scalar - expected).abs() <= tolerance,
                "scalar {scalar}, expected {expected}, tolerance {tolerance}, seed {seed:#x}"
            );
            assert!(
                (dispatched - expected).abs() <= tolerance,
                "dispatched {dispatched}, expected {expected}, tolerance {tolerance}, seed {seed:#x}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn compare_avx2_dot(
        block_bytes: usize,
        scalar_dot: fn(&[u8], &[u8]) -> f32,
        avx2_dot: unsafe fn(&[u8], &[u8]) -> f32,
    ) {
        for seed in [7, 0x1234_5678, 0x8765_4321, 0xc001_d00d, 0xdead_beef] {
            for (blocks, raw_q8) in [(1, false), (2, true), (7, false), (16, true)] {
                let mut state = seed;
                let mut weights = random_bytes(&mut state, block_bytes * blocks);
                set_weight_scales(&mut weights, block_bytes);
                let activations = if raw_q8 {
                    random_q8_k(&mut state, blocks)
                } else {
                    let input: Vec<f32> = (0..Q8_K_BLOCK_VALUES * blocks)
                        .map(|_| (next_u32(&mut state) as i32 as f32) / i32::MAX as f32 * 5.0)
                        .collect();
                    quantize_q8_k(&input).unwrap()
                };
                let expected = scalar_dot(&weights, &activations);
                // SAFETY: the test checked AVX2 support and constructed complete packed blocks.
                let actual = unsafe { avx2_dot(&weights, &activations) };
                let tolerance = expected.abs().max(1.0) * 1e-6;
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "AVX2 {actual}, scalar {expected}, tolerance {tolerance}, seed {seed:#x}, blocks {blocks}, raw Q8_K {raw_q8}"
                );
            }
        }
    }

    fn random_q8_k(state: &mut u32, blocks: usize) -> Vec<u8> {
        let mut output = vec![0; Q8_K_BLOCK_BYTES * blocks];
        for block in output.chunks_exact_mut(Q8_K_BLOCK_BYTES) {
            let scale = (next_u32(state) % 1000 + 1) as f32 * 1e-4;
            block[..4].copy_from_slice(&scale.to_le_bytes());
            for quant in &mut block[4..4 + Q8_K_BLOCK_VALUES] {
                *quant = next_u32(state) as u8;
            }
            for group in 0..Q8_K_BLOCK_VALUES / 16 {
                let start = 4 + group * 16;
                let sum: i16 = block[start..start + 16]
                    .iter()
                    .map(|&quant| quant as i8 as i16)
                    .sum();
                let offset = 4 + Q8_K_BLOCK_VALUES + group * 2;
                block[offset..offset + 2].copy_from_slice(&sum.to_le_bytes());
            }
        }
        output
    }

    fn set_weight_scales(weights: &mut [u8], block_bytes: usize) {
        for (index, block) in weights.chunks_exact_mut(block_bytes).enumerate() {
            let d = half::f16::from_f32(0.003 * (index + 1) as f32)
                .to_bits()
                .to_le_bytes();
            if block_bytes == Q6_K_BLOCK_BYTES {
                block[208..210].copy_from_slice(&d);
            } else {
                block[0..2].copy_from_slice(&d);
                block[2..4].copy_from_slice(
                    &half::f16::from_f32(0.002 * (index + 1) as f32)
                        .to_bits()
                        .to_le_bytes(),
                );
            }
        }
    }

    fn dequantize_q8_k_reference(data: &[u8]) -> Vec<f32> {
        let mut output = Vec::with_capacity(data.len() / Q8_K_BLOCK_BYTES * Q8_K_BLOCK_VALUES);
        for block in data.chunks_exact(Q8_K_BLOCK_BYTES) {
            let scale = read_f32(block, 0);
            output.extend(
                block[4..4 + Q8_K_BLOCK_VALUES]
                    .iter()
                    .map(|&quant| scale * quant as i8 as f32),
            );
        }
        output
    }

    fn random_bytes(state: &mut u32, len: usize) -> Vec<u8> {
        (0..len).map(|_| next_u32(state) as u8).collect()
    }

    fn next_u32(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }
}
