use anyhow::{Result, ensure};

#[cfg(any(feature = "cpu", feature = "cuda"))]
pub mod cube;
#[cfg(any(feature = "cpu", feature = "cuda"))]
pub mod layer;

#[derive(Debug, Clone)]
pub struct CausalConvState {
    channels: usize,
    kernel_size: usize,
    values: Vec<f32>,
}

impl CausalConvState {
    pub fn new(channels: usize, kernel_size: usize) -> Self {
        Self {
            channels,
            kernel_size,
            values: vec![0.0; channels * kernel_size],
        }
    }

    pub fn step(&mut self, input: &[f32], weight: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            input.len() == self.channels,
            "causal conv input size mismatch"
        );
        ensure!(
            weight.len() == self.values.len(),
            "causal conv weight size mismatch"
        );

        let mut output = vec![0.0; self.channels];
        for channel in 0..self.channels {
            let start = channel * self.kernel_size;
            let state = &mut self.values[start..start + self.kernel_size];
            state.copy_within(1.., 0);
            state[self.kernel_size - 1] = input[channel];
            let sum = state
                .iter()
                .zip(&weight[start..start + self.kernel_size])
                .map(|(value, weight)| value * weight)
                .sum::<f32>();
            output[channel] = silu(sum);
        }
        Ok(output)
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

#[derive(Debug, Clone)]
pub struct GatedDeltaState {
    num_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    values: Vec<f32>,
}

impl GatedDeltaState {
    pub fn new(num_heads: usize, key_head_dim: usize, value_head_dim: usize) -> Self {
        Self {
            num_heads,
            key_head_dim,
            value_head_dim,
            values: vec![0.0; num_heads * key_head_dim * value_head_dim],
        }
    }

    pub fn step(
        &mut self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        decay: &[f32],
        beta: &[f32],
    ) -> Result<Vec<f32>> {
        ensure!(
            query.len() == self.num_heads * self.key_head_dim,
            "gated delta query size mismatch"
        );
        ensure!(key.len() == query.len(), "gated delta key size mismatch");
        ensure!(
            value.len() == self.num_heads * self.value_head_dim,
            "gated delta value size mismatch"
        );
        ensure!(
            decay.len() == self.num_heads,
            "gated delta decay size mismatch"
        );
        ensure!(
            beta.len() == self.num_heads,
            "gated delta beta size mismatch"
        );

        let mut output = vec![0.0; value.len()];
        let query_scale = 1.0 / (self.key_head_dim as f32).sqrt();
        for head in 0..self.num_heads {
            let key_start = head * self.key_head_dim;
            let value_start = head * self.value_head_dim;
            let query_head = &query[key_start..key_start + self.key_head_dim];
            let key_head = &key[key_start..key_start + self.key_head_dim];
            let query_norm = inverse_l2_norm(query_head);
            let key_norm = inverse_l2_norm(key_head);
            let state_start = head * self.key_head_dim * self.value_head_dim;
            let state = &mut self.values
                [state_start..state_start + self.key_head_dim * self.value_head_dim];
            let retention = decay[head].exp();

            for value_index in 0..self.value_head_dim {
                let mut remembered = 0.0;
                for (key_index, key_value) in key_head.iter().copied().enumerate() {
                    let index = key_index * self.value_head_dim + value_index;
                    state[index] *= retention;
                    remembered += state[index] * key_value * key_norm;
                }
                let delta = (value[value_start + value_index] - remembered) * beta[head];
                let mut mixed = 0.0;
                for (key_index, key_value) in key_head.iter().copied().enumerate() {
                    let index = key_index * self.value_head_dim + value_index;
                    state[index] += key_value * key_norm * delta;
                    mixed += state[index] * query_head[key_index] * query_norm;
                }
                output[value_start + value_index] = mixed * query_scale;
            }
        }
        Ok(output)
    }

    pub fn values(&self) -> &[f32] {
        &self.values
    }
}

fn inverse_l2_norm(values: &[f32]) -> f32 {
    values
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt()
        .max(1e-6)
        .recip()
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn causal_conv_step_updates_history_and_applies_silu() {
        let mut state = CausalConvState::new(1, 3);
        let weight = [1.0, 2.0, 3.0];
        let first = state.step(&[2.0], &weight).unwrap();
        assert!((first[0] - silu(6.0)).abs() < 1e-6);
        assert_eq!(state.values(), [0.0, 0.0, 2.0]);

        let second = state.step(&[4.0], &weight).unwrap();
        assert!((second[0] - silu(16.0)).abs() < 1e-6);
        assert_eq!(state.values(), [0.0, 2.0, 4.0]);
    }

    #[test]
    fn recurrent_delta_step_updates_state_and_returns_query_readout() {
        let mut state = GatedDeltaState::new(1, 2, 2);
        let output = state
            .step(&[3.0, 4.0], &[0.0, 5.0], &[2.0, -1.0], &[0.0], &[0.5])
            .unwrap();
        let scale = 0.8 / 2.0f32.sqrt();
        assert!((output[0] - scale).abs() < 1e-5);
        assert!((output[1] + 0.5 * scale).abs() < 1e-5);
        assert!((state.values()[2] - 1.0).abs() < 1e-6);
        assert!((state.values()[3] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn recurrent_delta_decay_retains_previous_memory() {
        let mut state = GatedDeltaState::new(1, 1, 1);
        state.step(&[1.0], &[1.0], &[2.0], &[0.0], &[1.0]).unwrap();
        let output = state
            .step(&[1.0], &[1.0], &[2.0], &[0.5f32.ln()], &[0.0])
            .unwrap();
        assert!((state.values()[0] - 1.0).abs() < 1e-5);
        assert!((output[0] - 1.0).abs() < 1e-5);
    }
}
