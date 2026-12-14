# Run metadata — GLM-5.3 FP8 native P/D on GB200 (AgentX pd-low / pd-high)

- Date: 2026-12-13 (deployment applied 17:14:54 UTC)
- Code: branch glm-5.3-afd-path-b-pd-agentx @ 0cb5320f (9233e2ab + GB200 8+8 profile fix);
  main-based twin glm53-pd-agentx @ 11f33ce1. Only `recipe/` and `tools/` shipped to the pods.
- Image: vllm/vllm-openai:v0.34.0, digest sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1
  (aarch64; vLLM 0.34.0, Python 3.12.3, torch 2.14.0, transformers 5.22.2, nixl 1.5.2 incl. nixl-cu13).
  No afd-plugin installed (native P/D does not use it).
- Hardware: NVIDIA GB200 (189,471 MiB per GPU), driver 580.82.07, 4 GPUs per tray, NVL72 rack;
  4 trays (16 GPUs) on one rack (podAffinity on nvidia.com/gpu.clique), ComputeDomain numNodes 4.
- HW profile: gb200 (DECODE_GPUS=8, PREFILL_GPUS=8, CONCURRENCY_SCALE=1).
- Model: zai-org/GLM-5.3 @ ba32f8c1 (GlmMoeDsaForCausalLM, FP8 block 128x128), 704 GiB on Lustre.
- Recipe: recipe/gpu/baseline/glm_5_3/prefill_decode_disaggregation/multipod_pd_fp8.sh, all defaults
  (HW=gb200, MAX_MODEL_LEN=262144, prefill eager max-num-seqs 8 / max-num-batched-tokens 32768 / util 0.88,
  decode FULL_DECODE_ONLY graphs 1,2,4,8, max-num-seqs 16 / util 0.9, deep_gemm MoE, FP8 KV, prefix caching).
  Overrides: none. Environment added by the pod spec: HF_HOME/HF_HUB_OFFLINE, HF_MODULES_CACHE=/tmp/hf_modules,
  DG_JIT_CACHE_DIR on Lustre, OPENBLAS_NUM_THREADS=1.
- Client: agentx-harness 1.0.14 (venv on Lustre), dataset semianalysis_cc_traces_weka_062126_256k
  revision 8fecd2fc (matches datasets.lock), MAX_CONTEXT_LENGTH 262144.
