#[cfg(feature = "rocm")]
mod tests {
    use nano_vllm_rs::{LLMEngine, RuntimeDevice, SamplingParams};

    #[test]
    #[ignore = "requires a local ROCm GGUF model file"]
    fn rocm_qwen2_gguf_greedy_hello_regression() {
        let mut engine = LLMEngine::new(
            "./models/zeta-gguf/zed-industries_zeta-Q4_K_M.gguf",
            RuntimeDevice::Rocm,
        )
        .expect("create engine");
        let params = SamplingParams::new(1.0, 2, false, false);

        let outputs = engine
            .generate(&["Hello"], &params, false)
            .expect("generate text");

        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].text, ", I");
    }
}
