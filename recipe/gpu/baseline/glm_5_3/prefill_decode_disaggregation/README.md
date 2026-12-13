# GLM-5.3 FP8 native prefill/decode on several pods

Native vLLM prefill/decode disaggregation (no AFD) for the block-128 FP8
GLM-5.3 checkpoint (`zai-org/GLM-5.3`, `GlmMoeDsaForCausalLM`), one role per
pod. It is the control deployment for the AFD recipe
[`multipod_pd_afd_fp8.sh`](../../../DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/README.md),
which runs the same prefill and splits decode into Attention and FFN.

| | |
| --- | --- |
| Recipe | `multipod_pd_fp8.sh` |
| Launcher | [`pd_multipod.sh`](../../../common/README.md#multi-pod-prefilldecode) |
| Checkpoint | `zai-org/GLM-5.3`, block-128 FP8, about 756 GB |
| Runtime | `vllm==0.34.0` |
| Validation | none recorded; no E2E case, no model qualification |

GLM-5.3 is not listed in [supported configurations](../../../../../docs/support.md);
this recipe claims no support. A checkpoint that does not load at the pinned
vLLM is a model-adapter task.

## Topology

`ROLE` selects what a pod runs: `prefill`, `decode` or `proxy`. Each prefill or
decode *instance* is one engine over `PODS_PER_INSTANCE` pods of
`GPUS_PER_POD` GPUs, DP × TP1 with expert parallelism over every rank of the
instance; its pod 0 serves the API and the others run headless.

| `HW` | GPUs/pod | Pods/instance | DP/instance | Weights/rank (≈) |
| --- | ---: | ---: | ---: | ---: |
| `gb200` (default) | 4 | 2 | 8 | 111 GB |
| `h100` | 8 | 4 | 32 | 43 GB |

Fewer ranks do not fit: about 20 GB of the checkpoint is replicated on every
rank and about 724 GB of routed experts is split across the instance, and each
rank must also hold one `MAX_MODEL_LEN` sequence of KV cache (about 61 KB per
token with the FP8 cache). How many instances of each role to run is the
deployment's choice; the proxy lists them.

| Setting | Prefill | Decode |
| --- | --- | --- |
| Port | 18301 | 18303 |
| NIXL role | `kv_producer` | `kv_consumer` |
| Mode | eager | `FULL_DECODE_ONLY` graphs of `CUDAGRAPH_CAPTURE_SIZES` (`1,2,4,8`) |
| `--max-num-seqs` per DP rank | `MAX_NUM_SEQS_PREFILL` (8) | `MAX_NUM_SEQS_DECODE` (16) |
| `--max-num-batched-tokens` | `MAX_NUM_BATCHED_TOKENS` (16384) | default |
| `--gpu-memory-utilization` | `GPU_MEMORY_UTILIZATION_PREFILL` (0.90) | `GPU_MEMORY_UTILIZATION_DECODE` (0.9) |

Both roles: `--kv-cache-dtype fp8`, `--enable-ep-weight-filter`,
`--moe-backend deep_gemm` (`MOE_BACKEND`), `--enable-prefix-caching`,
`--max-model-len` `MAX_MODEL_LEN` (262144), served name `SERVED_MODEL_NAME`
(`glm-5.3`). Speculative decoding is off because the AFD counterpart cannot
enable it. The proxy listens on 18305.

## Running

Every pod runs the same script with its own `ROLE` and `POD_INDEX`, the
address of its instance's pod 0 (`LEADER_HOST`) and its own address
(`NIXL_HOST`); see [Multi-pod prefill/decode](../../../common/README.md#multi-pod-prefilldecode)
for every setting and the Kubernetes shape.

```bash
R=recipe/gpu/baseline/glm_5_3/prefill_decode_disaggregation/multipod_pd_fp8.sh
# prefill instance 0, pods 0 and 1 (gb200)
MODEL_PATH=/models/GLM-5.3 ROLE=prefill POD_INDEX=0 LEADER_HOST=<pod 0> NIXL_HOST=<this pod> bash "$R"
MODEL_PATH=/models/GLM-5.3 ROLE=prefill POD_INDEX=1 LEADER_HOST=<pod 0> NIXL_HOST=<this pod> bash "$R"
# decode instances: the same with ROLE=decode
# proxy: the instance leaders
ROLE=proxy PREFILL_HOSTS="<prefill 0 pod 0> <prefill 1 pod 0>" \
    DECODE_HOSTS="<decode 0 pod 0> <decode 1 pod 0>" bash "$R"
```

`AFD_DRY_RUN=1` prints a pod's command instead of running it.

## Checking a deployment

```bash
curl -s http://<proxy>:18305/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3","messages":[{"role":"user","content":"The capital of France is"}],"max_tokens":16,"temperature":0}'
```

The answer should name Paris, and `vllm:request_success_total` should grow on
a prefill **and** a decode leader's `/metrics`. To benchmark with agentic
traces, see [AgentX](../../../../../tools/benchmarks/agentx/README.md).

## Limitations

- The proxy balances by load; it has no prefix-affinity routing.
- No host-memory KV tier on prefill.
- KV per request is large (about 13 GB at a 219 K-token context): NIXL must
  run over NVLink or RDMA, not TCP.
