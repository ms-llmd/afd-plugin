# GLM-5.3 FP8 native prefill/decode on several pods

Native vLLM prefill/decode disaggregation (no AFD) for the block-128 FP8
GLM-5.3 checkpoint (`zai-org/GLM-5.3`, `GlmMoeDsaForCausalLM`), one role per
pod. It is the control deployment for the AFD recipe
[`multipod_pd_afd_fp8.sh`](../../../DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/README.md),
which runs the same prefill and splits decode into Attention and FFN.

| | |
| --- | --- |
| Recipes | `multipod_pd_fp8.sh`; `multipod_pd_mtp_fp8.sh` adds MTP ([below](#mtp)); `1p1d_dp4tp1.sh` and `2p2d_dp4tp1.sh`, one DP4 engine per pod ([below](#dp4-1p1d-and-2p2d)) |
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
(`glm-5.3`). The proxy listens on 18305.

### MTP

`multipod_pd_mtp_fp8.sh` runs `multipod_pd_fp8.sh` with GLM-5.3's MTP layer as
the draft model (`{"method":"mtp"}`). `NUM_SPECULATIVE_TOKENS` > 0 enables it
in `multipod_pd_fp8.sh` too.

| Setting | Prefill | Decode |
| --- | --- | --- |
| `num_speculative_tokens` | `NUM_SPECULATIVE_TOKENS_PREFILL` (1) | `NUM_SPECULATIVE_TOKENS` (3) |
| `CUDAGRAPH_CAPTURE_SIZES` | eager | `4,8,16,32,64` (1–16 requests) |
| `--max-num-seqs` per DP rank | 8 | `MAX_NUM_SEQS_DECODE` (16) |

NIXL's handshake requires the prefill and the decode to run the same draft
model; only the draft depth may differ. The prefill fills the MTP layer's KV,
which moves with the rest; its single output token needs no deeper draft.
Capture sizes count tokens, and a decode step carries
`1 + NUM_SPECULATIVE_TOKENS` tokens per request: vLLM replays a graph only for
a batch that is a multiple of that, so the sizes above are the
`1,2,4,8,16` request graphs of the decode without MTP times 4. Scale them with
`NUM_SPECULATIVE_TOKENS`. The AFD counterpart is
[`multipod_pd_afd_mtp_fp8.sh`](../../../DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/README.md#mtp),
which runs this prefill.

## DP4 1P1D and 2P2D

`1p1d_dp4tp1.sh` runs one prefill and one decode instance, and `2p2d_dp4tp1.sh`
two of each. Every instance is one DP4 × TP1 expert-parallel engine on one pod
of 4 GPUs (`PODS_PER_INSTANCE=1`, so no `LEADER_HOST` and no headless pods).
One engine holds the whole checkpoint, about 756 GB, on 4 GPUs: it needs GPUs
of about 190 GB or more. The proxy requires exactly `PREFILL_INSTANCES` and
`DECODE_INSTANCES` leaders (1 and 1, or 2 and 2).

| Setting | Prefill | Decode |
| --- | --- | --- |
| Port | 18301 | 18303 |
| Mode | eager | one `FULL_DECODE_ONLY` graph for 8 requests (`CUDAGRAPH_CAPTURE_SIZES`); larger batches run without a graph |
| `--max-num-seqs` per DP rank | `MAX_NUM_SEQS_PREFILL` (64) | `MAX_NUM_SEQS_DECODE` (32) |
| `--max-num-batched-tokens` | `MAX_NUM_BATCHED_TOKENS` (32768) | default |
| `--gpu-memory-utilization` | `GPU_MEMORY_UTILIZATION_PREFILL` (0.88) | `GPU_MEMORY_UTILIZATION_DECODE` (0.9) |

Both roles: `--enable-ep-weight-filter`, `--moe-backend deep_gemm`
(`MOE_BACKEND`), `--max-model-len` `MAX_MODEL_LEN` (1048576), prefix caching
unless `ENABLE_PREFIX_CACHING=0`, and the default KV cache dtype.
`ENABLE_MTP=1` runs GLM-5.3's MTP layer as the draft model: the decode drafts
`NUM_SPECULATIVE_TOKENS` (3) tokens per step and the prefill
`NUM_SPECULATIVE_TOKENS_PREFILL` (1), as in [MTP](#mtp); the decode graph then
counts `8 × (1 + 3)` = 32 tokens.

```bash
R=recipe/gpu/baseline/glm_5_3/prefill_decode_disaggregation/2p2d_dp4tp1.sh
# one pod each: two prefill pods, two decode pods
MODEL_PATH=/models/GLM-5.3 ROLE=prefill NIXL_HOST=<this pod> bash "$R"
MODEL_PATH=/models/GLM-5.3 ROLE=decode NIXL_HOST=<this pod> bash "$R"
ROLE=proxy PREFILL_HOSTS="<prefill 0> <prefill 1>" DECODE_HOSTS="<decode 0> <decode 1>" bash "$R"
```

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
- MTP is not validated in this deployment (GLM-5.3 MTP has run only
  colocated, on H200).
- KV per request is large (about 13 GB at a 219 K-token context): NIXL must
  run over NVLink or RDMA, not TCP.
