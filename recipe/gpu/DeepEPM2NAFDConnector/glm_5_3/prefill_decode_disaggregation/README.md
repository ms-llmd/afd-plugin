# GLM-5.3 FP8 prefill/decode with an AFD decode on several pods

Prefill/decode disaggregation for the block-128 FP8 GLM-5.3 checkpoint
(`zai-org/GLM-5.3`) with a **native vLLM prefill** and an **AFD decode** on
`DeepEPM2NAFDConnector`, one role per pod. The prefill is exactly the one of
the native control,
[`multipod_pd_fp8.sh`](../../../baseline/glm_5_3/prefill_decode_disaggregation/README.md);
the decode replaces its decode instances with one Attention + FFN deployment.

| | |
| --- | --- |
| Recipe | `multipod_pd_afd_fp8.sh` |
| Launchers | [`pd_multipod.sh`](../../../common/README.md#multi-pod-prefilldecode), which builds the decode with [`afd_colocation.sh`](../../../common/README.md) |
| Connector | `DeepEPM2NAFDConnector`, FFN on the [standalone FFN service](../../../../../docs/gpu/STANDALONE_FFN_SERVICE.md), FP8 experts on DeepGEMM (FP8 payload) |
| Runtime | `vllm==0.34.0`, afdEP-comm (`afdep` extra) |
| Validation | none recorded; needs a tree with GLM-5.3 support on `DeepEPM2NAFDConnector` |

GLM-5.3 is not listed in [supported configurations](../../../../../docs/support.md).
Where the plugin does not admit GLM-5.3 on this connector, the Attention role
stops at startup.

## Topology

`ROLE` selects what a pod runs: `prefill` (as in the native recipe), `afd`
(one entry of `LAYOUT`, `POD_INDEX` = entry index) or `proxy`.

| `HW` | Prefill instance | AFD `LAYOUT` | Attention ranks | FFN ranks | Experts/FFN rank (≈) |
| --- | --- | --- | ---: | ---: | ---: |
| `gb200` (default) | DP8 over 2 × 4 GPUs | `0A4F,0A4F,4A0F,4A0F` | 8 | 8 | 91 GB |
| `h100` | DP32 over 4 × 8 GPUs | `0A8F,0A8F,8A0F,8A0F` | 16 | 16 | 45 GB |

Both layouts put the FFN on the first pods and give every pod the same GPU
count, as the connector's
[supported layouts](../../../../../docs/gpu/DEEPEP_M2N_CONNECTOR_USER_GUIDE.md#supported-layouts)
require. Attention ranks hold no routed experts (`--enable-ep-weight-filter`),
so most of their memory goes to KV cache: that headroom is what the comparison
with the native decode measures.

| Setting | Attention (decode) | FFN |
| --- | --- | --- |
| Port | 18000 (the proxy's decoder) | 18001 + local rank, service status on loopback |
| NIXL | `kv_consumer` | none |
| Mode | `MODE` (`graph`): `FULL_DECODE_ONLY` graphs of `CUDAGRAPH_CAPTURE_SIZES` (`1,2,4,8,16,24,32`) | captures what Attention asks for |
| `--max-num-seqs` per DP rank | `MAX_NUM_SEQS_ATTN` (32) | none (no request shaping) |
| `--moe-backend` | none | `deep_gemm` (first in `FFN_ARGS`) |

Both decode roles: `--kv-cache-dtype fp8`, `--max-model-len` `MAX_MODEL_LEN`
(262144), `--gpu-memory-utilization` `GPU_MEMORY_UTILIZATION_DECODE` (0.9).
`DBO=1` adds two-micro-batch DBO on decode steps only; the prefill threshold
stays above the 4096-token step budget because micro-batched GLM prefill is not
yet correct.

## Running

Prefill pods run exactly as in the native recipe. AFD pods run the script with
`ROLE=afd`, their `POD_INDEX`, the pod holding FFN rank 0 (`FFN_HEAD_HOST`, also
the AFD rendezvous) and the first pod with Attention ranks (`ATTN_HEAD_HOST`):

```bash
R=recipe/gpu/DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/multipod_pd_afd_fp8.sh
for k in 0 1 2 3; do   # one pod each (gb200)
  MODEL_PATH=/models/GLM-5.3 ROLE=afd POD_INDEX=$k FFN_HEAD_HOST=<pod 0> \
      ATTN_HEAD_HOST=<pod 2> NIXL_HOST=<this pod> bash "$R"
done
ROLE=proxy PREFILL_HOSTS="<prefill 0 pod 0> <prefill 1 pod 0>" DECODE_HOSTS="<AFD pod 2>" bash "$R"
```

If afdEP-comm was built against the `nvidia-nccl` wheel, export
`AFDEP_NCCL_ROOT` and `LD_LIBRARY_PATH` first, as the
[connector recipes README](../../README.md) shows. Stop the FFN service cleanly
with `POST /stop` to every FFN rank from its pod, then stop Attention.

## Limitations

- As the native recipe: no prefix-affinity routing, no host KV tier, NIXL
  must run over NVLink or RDMA.
- No speculative decoding on the AFD roles.
- Attention TP1 only (GLM's DSA layer reduces the MLP output inside the next
  layer's norm).
