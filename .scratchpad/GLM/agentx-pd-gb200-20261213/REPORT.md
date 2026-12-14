# GLM-5.3 FP8 prefill/decode on GB200: native vLLM vs AFD decode, AgentX agentic traces

Date: 2026-12-13/14. Status: final. All six reference AgentX cells ran (native smoke/low/high, AFD smoke/low/high);
the AFD low/high cells ran on 2026-12-14 after a first attempt was cut off. The extra same-concurrency AFD cells
(c32, c64) did not complete: the trays were reclaimed a second time (§4.3, §7).

## 1. Summary

- GLM-5.3 FP8 ran on GB200 as one 8-GPU prefill instance and one 8-GPU decode instance (4 trays, 16 GPUs). Two
  decode variants used the same prefill and the same trays: native vLLM 0.34 decode (DP8/EP8), and AFD decode
  with 4 Attention GPUs and 4 FFN GPUs (`LAYOUT=0A4F,4A0F`, `DeepEPM2NAFDConnector`, Path B on SM100).
- Both deployments passed every deployment gate and ran all their AgentX cells with **0 failed requests**.
- **Path B on SM100 works.** The AFD decode loaded, paired its 4 Attention and 4 FFN ranks, and passed every gate:
  KV hand-off over NIXL, the 131K-token prompt, KV drain, and coherence matching native in substance. The M2N wire
  runs in **BF16** on SM100, not the FP8 the docs describe.

| Cell | Native: conc → output tok/s, req/s, ITL mean / P95 | AFD: conc → output tok/s, req/s, ITL mean / P95 |
| --- | --- | --- |
| smoke | c4 → 132.8, 0.18, 21.0 / 23.9 ms | c4 → 132.4, 0.18, 22.9 / 26.4 ms |
| low | c32 → 557.9, 0.66, 32.4 / 40.5 ms | c24 → 506.2, 0.58, 33.6 / 37.4 ms |
| high | c64 → 624.6, 0.73, 46.0 / 75.7 ms | c96 → **865.5, 1.00**, 54.1 / 63.3 ms |

- **High load point: AFD +38.6% output tokens/s and +37% req/s** on the same 16 GPUs (54.1 vs 39.0 output tok/s
  per GPU). Its decode carried 59% more running requests (48.9 vs 30.8 on average) at 18% higher mean ITL, with a
  *lower* P95 ITL (63.3 vs 75.7 ms). Native's decode KV pool was close to full (87% P95); AFD's was at 51%. The
  repo's load points give AFD more clients here (96 vs 64), so the gain is "what each design sustains at its
  reference load point", not a same-concurrency comparison.
- **Low load point and smoke: no AFD gain.** At a similar effective decode batch (17.3 vs 18.2 running requests),
  AFD's ITL is within 4% of native (33.6 vs 32.4 ms). At c4 AFD adds 1.8 ms per token (+8.7%). AFD-low's lower
  throughput (−9%) comes from its lower client concurrency (24 vs 32), not slower decoding.
- **Memory:** AFD gives the decode instance 3.0× the KV capacity on the same 8 GPUs, 12.5 M tokens vs 4.2 M
  (Attention ranks hold 22 GiB of weights instead of 107 GiB). The FFN tray is the tight side, with 8.6 GiB free
  per GPU. The recipe's prefill defaults did not fit GB200 (§3.3, fixed in the repo).
- **Time to first token** is dominated by the shared 8-GPU prefill at both high points (prefill queue 27 native,
  65 AFD): 63 s vs 76 s mean, 137 s vs 116 s P95.
- **Not measured:** AFD at the native concurrencies (c32, c64). That same-concurrency comparison is the main
  open item (§7).
- Repo fixes found by this run, all pushed (§5): the GB200 GPU count, the prefill memory defaults, the proxy's
  `/v1/models`, and the AFD launcher ignoring SIGTERM (verified on GPU).

## 2. Setup

### 2.1 Hardware and software

| Item | Value |
| --- | --- |
| GPUs | NVIDIA GB200, 189,471 MiB (184.3 GiB usable) each, 4 per tray, driver 580.82.07, CUDA 13.0 |
| Trays | 4 trays = 16 GPUs, all on one NVL72 rack (podAffinity on `nvidia.com/gpu.clique`), one ComputeDomain (`numNodes: 4`, IMEX channel claimed in the pod and the container) |
| KV transport | NIXL 1.5.2 (UCX) over the trays' 4 active 400G NDR InfiniBand ports (`UCX_NET_DEVICES=mlx5_0:1,mlx5_1:1,mlx5_3:1,mlx5_4:1`) |
| Image | `vllm/vllm-openai:v0.34.0` (aarch64, digest `sha256:20fdb089…1ce1`): vLLM 0.34.0, torch 2.14.0, transformers 5.22.2, Python 3.12.3 |
| AFD layer | `vllm-afd-plugin` from `ca15a3f6` + `afdep-comm` 1.3.1, installed `--no-deps` into a `PYTHONPATH` directory on Lustre and used only by the AFD decode pods |
| Model | `zai-org/GLM-5.3` @ `ba32f8c1` (`GlmMoeDsaForCausalLM`, block-128 FP8, 703.7 GiB), on the shared Lustre volume |
| Code | branch `glm-5.3-afd-path-b-pd-agentx`: native cells and AFD smoke on `ca15a3f6` (native started from `0cb5320f`); the 12-14 AFD low/high cells ran the launcher from `36ad4927` (SIGTERM fix, recipe files only; the plugin stayed at `ca15a3f6`). Main-based twin `glm53-pd-agentx` (`31b3d1d4`) |
| Client | AgentX `agentx-harness` 1.0.14 in its own venv, CPU-only arm64 node; proxy (`tools/proxy_server.py`, 4 workers) on a CPU-only node |
| Dataset | `semianalysis_cc_traces_weka_062126_256k` @ `8fecd2fc` (matches `datasets.lock`), `MAX_CONTEXT_LENGTH` 262144 |

### 2.2 Native P/D (vanilla vLLM) — 1 prefill + 1 decode instance, 8 + 8 GPUs

Recipe `recipe/gpu/baseline/glm_5_3/prefill_decode_disaggregation/multipod_pd_fp8.sh`, `HW=gb200`,
defaults after the fixes in §5 (no per-run overrides).

| Setting | Prefill (`prefill-0`, 2 trays) | Decode (`decode-0`, 2 trays) |
| --- | --- | --- |
| Parallelism | DP8 × TP1, EP8 (pod 0 leads, pod 1 `--headless --data-parallel-start-rank 4`) | DP8 × TP1, EP8 |
| Execution | eager (`--enforce-eager`) | CUDA graphs `FULL_DECODE_ONLY`, capture sizes `1,2,4,8` (`--max-cudagraph-capture-size 8`); larger per-rank batches run eagerly |
| `--max-num-seqs` per DP rank | 8 | 16 |
| `--max-num-batched-tokens` | 16,384 | 16,384 (vLLM default, chunked prefill) |
| `--gpu-memory-utilization` | 0.90 | 0.90 |
| `--max-model-len` | 262,144 | 262,144 |
| KV cache | FP8 (`--kv-cache-dtype fp8`), prefix caching on | FP8, prefix caching on |
| MoE | `--moe-backend deep_gemm`, `--enable-ep-weight-filter` | same |
| NIXL role | `kv_producer` | `kv_consumer` |
| Runner | `VLLM_USE_V2_MODEL_RUNNER=1` | same |
| Speculative decoding | off | off |
| Ports | API 18301 | API 18303 |

### 2.3 AFD P/D — same prefill, decode = 1 Attention tray + 1 FFN tray (8 + 8 GPUs)

Recipe `recipe/gpu/DeepEPM2NAFDConnector/glm_5_3/prefill_decode_disaggregation/multipod_pd_afd_fp8.sh`,
`HW=gb200`, override `LAYOUT=0A4F,4A0F` (the recipe default `0A4F,0A4F,4A0F,4A0F` uses 16 decode
GPUs). The prefill is byte-identical to §2.2 (same 2 trays, `ROLE=prefill` of this recipe). The AFD decode
runs in the same two decode trays as the native run: the recipe ConfigMap switched the decode pods to
`ROLE=afd` (pod 0 = `AFD_0` = `0A4F`, pod 1 = `AFD_1` = `4A0F`), so no tray was released between the runs.

| Setting | Attention (decode endpoint, tray `decode-0-1`) | FFN (tray `decode-0-0`) |
| --- | --- | --- |
| Process | `vllm serve` DP4 × TP1 (4 Attention ranks), API 18000 | standalone FFN service, `torchrun -m afd_plugin.ffn_faas serve --backend gpu-deepep-m2n`, 4 ranks (EP4, 64 routed experts each) |
| Holds | DSA attention + indexer, 3 dense layers, shared experts, router gate (`compute_gate_on_attention`), KV cache | the 75 MoE layers' routed experts, no KV |
| Execution | CUDA graphs `FULL_DECODE_ONLY`, capture sizes `1,2,4,8,16,24,32` | `FULL_DECODE_ONLY`, 7 buckets mirroring Attention's sizes |
| `--max-num-seqs` per DP rank | 32 (`MAX_NUM_SEQS_ATTN`) | — (no request shaping) |
| `--max-num-batched-tokens` | 4,096 | capacity 4,096 tokens per Attention rank |
| `--gpu-memory-utilization` | 0.90 | 0.90 (weights only; no KV) |
| KV cache | FP8, prefix caching on (vLLM default; the recipe does not pass the flag) | — |
| MoE | — | `--moe-backend deep_gemm` (vendored `vllm.third_party.deep_gemm`, UE8M0 scales on SM100) |
| Connector | `DeepEPM2NAFDConnector`, afdEP-comm 1.3.1 (DeepEP v2 kernels JIT-built for SM100), FFN-prefix placement inside one NVLink domain, 1 lane, no DBO | same |
| M2N payload | **BF16** (Path B picks it on SM100; the docs expect FP8) | FFN quantizes to FP8 with UE8M0 scales |
| NIXL | `kv_consumer` | none |
| Speculative decoding | off | — |

## 3. Memory

### 3.1 Native per-rank budget (measured, DP0 of each instance)

| | Prefill | Decode |
| --- | ---: | ---: |
| Weights loaded (EP8 filter) | 107.36 GiB | 107.36 GiB |
| `gpu_memory_utilization` budget (0.90 × 184.3) | 165.9 GiB | 165.9 GiB |
| KV cache | 36.93 GiB | 36.93 GiB |
| KV tokens per rank | 535,168 | 527,872 |
| Max 262,144-token sequences per rank | 2.04 | 2.01 |
| Activation peak + rest (budget − weights − KV) | ≈ 21.6 GiB | ≈ 21.6 GiB |
| CUDA graph capture | — | 0.20 GiB (sizes 1–8, 3 s) |
| Engine init (profile + KV + warmup) | 223 s | 248 s |
| Weight load (Lustre, warm) | 120–195 s | 127–153 s |

KV costs ≈ 47.7 KB/token (11.65 GiB per 262,144 tokens, FP8 MLA + DSA indexer cache).

### 3.2 AFD decode per-rank budget (measured)

| | Attention rank | FFN rank |
| --- | ---: | ---: |
| Weights | 22.22 GiB | 170.3 GiB (182.85 GB of expert parameters) |
| KV cache | 139.58 GiB | — |
| KV tokens per rank | 3,116,544 (5.9× a native decode rank) | — |
| Max 262,144-token sequences per rank | 11.89 | — |
| Activation peak + rest (0.90 budget − weights − KV) | ≈ 4.1 GiB (4,096-token step) | — |
| CUDA graph capture | 0.17 GiB (sizes 1–32, 22 s) | — |
| GPU memory in use when serving (`nvidia-smi`) | 165.4–166.7 GiB of 185.0 | 176.4 GiB of 185.0 (≈ 8.6 GiB free) |
| Weight load | 106 s | 384 s (4 ranks each read ≈ 170 GiB) |

Decode KV capacity, whole instance: native 8 × 527,872 = 4.2 M tokens; AFD 4 × 3,116,544 = 12.5 M tokens
(3.0×) on the same 8 decode GPUs. The FFN tray is the tight one: 170 GiB of FP8 experts per GPU leaves
≈ 8.6 GiB for afdEP buffers, DeepGEMM workspace and graphs; a larger `MAX_NUM_SEQS_ATTN` or graph sizes
would have to be checked against it.

### 3.3 Memory issues hit

1. **Prefill KV below one sequence at the recipe defaults** (§5 issue 2). 0.88 × 184.3 GiB = 162.2 GiB budget −
   107.36 GiB weights − ≈ 44 GiB activation peak of a 32,768-token eager step = 11.45 GiB of KV, against 11.65 GiB
   needed for one 262,144-token sequence. The original planning figure (≈ 49 GB of KV per rank) left the
   activation peak out.
2. **DeepGEMM warmup OOM at util 0.95** (§5 issue 3). The warmup allocates its grouped-GEMM cases after the KV
   cache, outside vLLM's profiled budget; at `max_tokens` 32,768 it needed more than the ≈ 9 GiB left. Halving
   the step (16,384 tokens) shrinks both the activation peak and the warmup, so 0.90 gives a larger KV cache
   (36.93 GiB) than 0.95 did at 32K (24.35 GiB).
3. **FFN tray headroom** (§3.2): 170.3 GiB of routed FP8 experts per GPU at EP4; 8.6 GiB free while serving.
   No OOM at `MAX_NUM_SEQS_ATTN` 32 and graph sizes up to 32, but this is the constraint on raising either.
4. **Prefill GPU memory held by stale AFD Attention processes** (§5 issue 6): ≈ 24 GiB per prefill GPU stayed
   allocated while the old Attention processes (which had pulled KV from those buffers over NIXL) were alive;
   it freed as soon as they were stopped.
5. Native decode at 0.90: KV 36.93 GiB per rank; the decode KV pool reached 72.7% (P95) at c32 and 87.3% at c64,
   i.e. the native decode was close to KV-bound at the high point.

## 4. Benchmark

### 4.1 Method

- Client: `agentx-harness` 1.0.14, run by `tools/benchmarks/agentx/run_agentx.sh`. It replays the
  `semianalysis_cc_traces_weka_062126_256k` traces (revision `8fecd2fc`; max context 262,144 tokens; real
  multi-turn agentic sessions, ISL ≈ 67–97 K tokens, OSL ≈ 760–850 tokens).
- Each cell has a warmup phase, which fills the prefix cache with `max_tokens=1` replays, then a 1,800 s
  measured window. The smoke cell uses a 900 s window.
- The client sends every request to `tools/proxy_server.py`: prefill (`max_tokens=1`, NIXL `kv_producer`), then
  decode (NIXL `kv_consumer`). Server metrics are scraped from the prefill leader and from the decode leader
  (native) or the Attention head (AFD).
- Hardware config `configs/hw/gb200.env`: per-GPU rates divide by 8 decode and 8 prefill GPUs. "Per total GPU"
  divides by 16. For AFD the FFN GPUs count as decode GPUs.
- Every cell started on freshly started engines (empty prefix cache): a cold restart of all four engine
  containers before each cell. The exceptions are the AFD smoke, which ran right after the gates, and AFD low,
  which ran on newly scheduled pods.
- Load points come from the repo's cell configs and are not the same for the two deployments: native low/high =
  c32/c64; AFD low/high = c24/c96. Only the smoke cell (c4) is a like-for-like comparison.

### 4.2 Results

Per-GPU columns divide by 8 decode or 8 prefill GPUs. ITL is reported with every point.

| Cell | Deployment | Conc. | Requests (failed) | Req/s | Output tok/s (per decode GPU) | Input tok/s per prefill GPU | TTFT mean / P95 (s) | ITL mean / P95 (ms) | ISL / OSL mean | Decode KV mean / P95 | Eff. decode conc. mean / P95 | Prefill queue mean | Prefix hit P / D | KV-transfer share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| smoke | native | 4 | 163 (0) | 0.18 | 132.75 (16.59) | 1,463 | 2.83 / 6.26 | 21.02 / 23.90 | 66,778 / 757 | 6.6% / 11.1% | 2.91 / 6.27 | 0.00 | 57.9% / 64.4% | 35.6% |
| smoke | AFD 0A4F,4A0F | 4 | 163 (0) | 0.18 | 132.44 (16.55) | 1,463 | 2.55 / 6.05 | 22.85 / 26.41 | 66,774 / 756 | 2.3% / 3.9% | 3.04 / 6.83 | 0.00 | 58.2% / 79.0% | 21.1% |
| pd-low | native | 32 | 2,398 (0) | 0.66 | 557.94 (69.74) | 8,040 | 14.35 / 32.25 | 32.43 / 40.50 | 97,365 / 845 | 55.8% / 72.7% | 18.21 / 24.44 | 1.93 | 19.9% / 15.6% | 84.4% |
| pd-high | native | 64 | 2,670 (0) | 0.73 | 624.60 (78.07) | 7,872 | 63.19 / 136.63 | 45.96 / 75.68 | 85,854 / 852 | 74.0% / 87.3% | 30.75 / 44.34 | 27.32 | 5.0% / 2.2% | 97.8% |
| afd-low | AFD 0A4F,4A0F | 24 | 2,116 (0) | 0.58 | 506.17 (63.27) | 7,215 | 8.14 / 19.20 | 33.55 / 37.37 | 99,022 / 868 | 17.7% / 22.8% | 17.32 / 22.03 | 0.39 | 27.8% / 76.8% | 23.2% |
| afd-high | AFD 0A4F,4A0F | 96 | 3,636 (0) | 1.00 | 865.54 (108.19) | 10,358 | 76.07 / 116.01 | 54.13 / 63.27 | 82,958 / 867 | 40.4% / 51.1% | 48.92 / 64.04 | 65.33 | 2.0% / 17.2% | 82.8% |

Reading the numbers:

- **Smoke (c4):** the load is too light to separate the two decode designs on throughput; both are bound by the
  client's session pacing. AFD adds about 1.8 ms per token (+8.7% ITL). That is the extra Attention → FFN → Attention
  round trip over NVLink per MoE layer, which native's in-place EP all-to-all does not pay at this batch size.
  The KV pool shows the capacity difference: AFD peaks at 3.9% where native peaks at 11.1%.
- **Native c32 → c64:** output rises only 12% (558 → 625 tok/s) while TTFT mean rises 4.4× and the prefill
  queue goes from 1.9 to 27.3. Decode ITL also rises (32 → 46 ms) as the effective decode batch grows from 18 to
  31, and the decode KV pool reaches 87% (P95).
- **AFD c24 vs native c32:** at a similar effective decode batch (17.3 vs 18.2), ITL is 33.6 vs 32.4 ms (+3.5%)
  and P95 is lower (37.4 vs 40.5 ms). Throughput is 9% lower because the client offers less load (24 vs 32
  sessions); TTFT is lower (8.1 vs 14.4 s) for the same reason (prefill queue 0.4 vs 1.9). AFD's decode prefix
  cache hit rate is much higher (76.8% vs 15.6%), because its 3× larger KV pool keeps more of each session's
  previous turns, so less KV has to cross from prefill (23% vs 84% of decode prompt tokens).
- **AFD c96 vs native c64:** +38.6% output (865.5 vs 624.6 tok/s), +37% req/s (1.00 vs 0.73), with 59% more
  running decode requests (48.9 vs 30.8) at +18% mean ITL (54.1 vs 46.0 ms) and −16% P95 ITL (63.3 vs 75.7 ms).
  Native's decode is KV-limited at this point (87% P95); AFD's is at 51%, so it was not KV-limited.
- **The prefill moved 32% more input tokens per GPU under AFD-high** (10,358 vs 7,872 tok/s per GPU). Native c64
  was therefore not purely limited by prefill capacity. Our reading (inferred, not measured directly): a nearly
  full decode KV pool slows how fast native decode can admit transferred requests, which backs up the prefill.
  AFD-high's queue (65) shows its prefill was saturated.
- **Same-concurrency comparison:** these numbers compare each design at its own reference load point (§4.1). AFD
  runs at c32 and c64 would give the direct same-concurrency comparison. They were started on 2026-12-14
  but did not complete (§4.3 step 6).

### 4.3 AFD low/high: first attempt cut off, rerun on 2026-12-14

1. 2026-12-13 22:09 UTC: the first AFD cold restart for `afd-low` left the old Attention and FFN processes
   running (§5 issue 6). The prefill crash-looped on 3.55 GiB of KV because the old decode still held its
   NIXL-mapped buffers. Restarting with `kill -TERM -1` worked around it; all engines were up again at 22:40.
2. 22:40: `afd-low` started. About 22:43, both StatefulSets were scaled to 0 replicas from outside this run, and
   the trays went to another team's deployment in the shared namespace. The partial artifacts are kept as
   `gb200-afd-low-aborted-20261213`; they hold no measured-window data.
3. 2026-12-14, after approval: the trays were scaled back up (all 4 scheduled within a minute), with the fixed
   launcher in the ConfigMap. `afd-low` ran on the fresh engines from 04:48 to 05:59.
4. The cold restart before `afd-high` missed prefill-0-0: a `kubectl exec` failed while the API connection was
   dropping. The stale leader still reported ready, and a first `afd-high` launch (06:30) was deleted within a
   minute; its artifacts are kept as `gb200-afd-high-aborted-20261214`. All four engines were then restarted
   (prefill with `kill -TERM -1`; AFD decode with `kill -TERM 1` to PID 1, which checks the §5 issue 6 fix on GPU).
   The final `afd-high` ran from a clean cold start, 06:41 to 08:11.
5. The restart script now retries each `kubectl exec` and accepts an engine as ready only if its run directory
   is newer than the restart, so a missed pod can no longer pass as ready.
6. Same-concurrency AFD runs (requested after the reference cells): after a cold restart at 08:18, AFD at c32
   (`afd-low.env` with `CONCURRENCY=32`, run ID `gb200-afd-c32`) started at 08:28. At 08:36:50, 351 warmup
   requests in, both StatefulSets were again **scaled to 0 from outside this run**. The killed engines reset two
   in-flight requests, and AgentX aborted on the warmup failure, so no measured data exists. The c64 run never
   started. This was the second reclaim of these trays, so they were not scaled back up.

## 5. Issues and fixes

Commits are on `origin/glm-5.3-afd-path-b-pd-agentx` (run branch) and `origin/glm53-pd-agentx` (main-based),
signed off, no PR.

| # | Issue | Effect | Fix | Where |
| --- | --- | --- | --- | --- |
| 1 | AgentX GB200 hardware config said 16 prefill + 16 decode GPUs (2P + 2D); the deployment is one DP8 instance per role | per-GPU throughput divided by twice the GPUs in use | `configs/hw/gb200.env`: `DECODE_GPUS=8`, `PREFILL_GPUS=8`, `CONCURRENCY_SCALE=1`; README example with one instance per role | `0cb5320f` / `11f33ce1` |
| 2 | **Memory:** prefill defaults (`--max-num-batched-tokens 32768`, `--gpu-memory-utilization 0.88`) left 11.45 GiB of KV per rank, below one 262,144-token sequence (11.65 GiB); the activation peak of a 32K-token eager step is ≈ 44 GiB | prefill refused to start (crash loop) | — (see 3) | — |
| 3 | **Memory:** at util 0.95 the KV sized (24.35 GiB) but DeepGEMM's kernel warmup, which runs after the KV cache is allocated and outside the profiled budget, ran out of memory at `max_tokens` 32,768 (184.29 of 184.31 GiB in use) | prefill crash loop | prefill default 16,384 batched tokens at 0.90: KV 36.93 GiB, 535,168 tokens/rank, warmup passes; both GLM P/D recipes (shared prefill) and the README | `f15f4164` / `4b1c2028` |
| 4 | NIXL backend creation failed (`NIXL_ERR_BACKEND`): UCX tries `rc_verbs` on `mlx5_2`, the tray's Ethernet NIC, which has no RoCE GID inside the pod (`uct_iface_open … Address not valid`); the 4 InfiniBand ports work | every engine aborts at KV-connector init | cluster environment, not repo: `UCX_NET_DEVICES=mlx5_0:1,mlx5_1:1,mlx5_3:1,mlx5_4:1` exported by the ConfigMap's wrapper `recipe.sh`. KV hand-off then 0.54 s for a 131K-token request | `k8s/recipe-wrapper*.sh` |
| 5 | `tools/proxy_server.py` had no `GET /v1/models`; `run_agentx.sh`'s preflight requires it | AgentX refused to start | proxy forwards `/v1/models` to the first decode instance that answers | `ca15a3f6` / `19dbc3bf` |
| 6 | The AFD decode's PID 1 (`pd_afd_serve` → `afd_colocation.sh`) `wait`s without a TERM trap, so it ignores SIGTERM. The native `pd_run` traps the signal and passes it on | the first AFD cold restart left the old Attention and FFN processes running. They kept ≈ 24 GiB per prefill GPU mapped (the prefill's old NIXL-registered KV), so the restarted prefill saw 3.55 GiB of KV and crash-looped. A pod delete would have waited out the grace period, then SIGKILLed | `pd_afd_serve` traps TERM/INT, passes it on to the servers and waits for them; `afd_colocation.sh` (shared by the colocation recipes) is unchanged. New unit test runs the launcher with fake servers. The recipe tests pass 86/86 in a CPU pod with the vLLM 0.34 image; the new test fails without the fix. On GPU (2026-12-14): `kill -TERM 1` on both AFD decode pods stopped the servers, PID 1 exited 0 within ≈ 10 s and the containers restarted in place | `36ad4927` / `31b3d1d4` |
| 7 | **Observation.** On SM100 Path B runs the M2N wire with `payload_format: bf16`; the FFN quantizes to FP8 with UE8M0 scales (`DeepGEMM E8M0 enabled`). The recipe README says "FP8 payload" | twice the dispatch bytes of an FP8 wire; output correct | none (branch behavior); worth confirming it is intended | — |
| 8 | **Observation.** AgentX omits `error_request_count` when no request failed; `summarize.py` then lists it as "missing" | cosmetic | not fixed (0.00% error rate is in AgentX's own table) | — |
| 9 | **Observation.** The README expects decode prompt tokens by KV transfer "near 100%"; the measured share is lower whenever decode's own prefix cache hits (35.6% at c4, 84.4% at c32, 97.8% at c64 native) | metric interpretation | none; documented here | — |
| 10 | **Observation.** The AFD Attention command does not pass `--enable-prefix-caching` (the native decode does); vLLM 0.34 enables it by default, and the AFD Attention decode prefix hit rate was 79% in the smoke run | none | none | — |
| 11 | Install: the image has no `git` (afdEP-comm `git+` URL fails) and a slim tree has no `.git` (setuptools-scm) | install fails | afdEP-comm v1.3.1 from the tag tarball; `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM_AFD_PLUGIN=0.0.0+gca15a3f6` | run notes |
| 12 | Cold starts: first DeepGEMM JIT warmup ≈ 8 min (31,150 kernels), afdEP DeepEP-v2 extension JIT build on the first FFN start; both cached on Lustre afterwards | longer first start | `DG_JIT_CACHE_DIR`, `AFDEP_CACHE_DIR`, `EP_JIT_CACHE_DIR` on Lustre | pod env |
| 13 | Run automation: the SOCKS tunnel to the cluster API dropped every 30–60 min. One drop made the cold restart skip prefill-0-0, and the stale leader still reported ready | a first `afd-high` launch against a half-restarted prefill (deleted within a minute, §4.3 step 4) | run scripts only: `kubectl --request-timeout` plus retries on every exec; an engine counts as ready only if its run directory is newer than the restart (`SINCE`); the watcher restarts the tunnel | `scripts/restart-and-run.sh` |
| 14 | Shared cluster: the engine StatefulSets were scaled to 0 from outside the run twice (12-13 22:43, 12-14 08:36 UTC). No GPU pods were pending in the namespace afterwards; the reclaimer is not visible to this account | two cells lost (first AFD low attempt; AFD c32) | none in the repo; agree on GPU time before a long run | — |

The GLM-5.3 answers stream the model's reasoning inside `content` (no reasoning parser is configured on
either deployment); the coherence answers are correct and identical in substance between native and AFD.

## 6. Artifacts

All under this folder:

- `run-metadata.md`: image, commits, dataset revision, tray and clique layout (no hostnames).
- `k8s/`: the ComputeDomain, the prefill/decode StatefulSets, the proxy, both ConfigMaps (native and AFD recipe
  wrappers with `UCX_NET_DEVICES`), the staging pod, and the AgentX Job template plus each rendered Job.
- `scripts/`: `gates.py` (gates 2–7 and coherence), `restart-and-run.sh JOB CONFIG RUN_ID [KEY=VAL...]` (cold
  restart, then launch a cell; `DECODE_LEADER` picks the decode endpoint, `SKIP_RESTART=1` for fresh pods,
  `SINCE` for the freshness check, extra `KEY=VAL` such as `CONCURRENCY=32` reach the Job), `after-job.sh`,
  `afd-switch.sh`, `render-agentx-job.sh`, `watch-*.sh`.
- `results/`: gate output and coherence answers for both deployments (`gates-raw.txt`, `gates-afd.txt`,
  `coherence*.jsonl`), the FFN `/status` of all 4 ranks (`afd-handshake.md`), and the AgentX `summary.md` of
  every completed cell (`smoke`, `pd-low`, `pd-high`, `afd-smoke`, `afd-low`, `afd-high`).
- Engine and client logs are not in this branch. Every engine log of every start and each cell's AgentX log
  (including the three aborted attempts) are kept with the original run folder.
- Full AgentX artifacts (per-request records, server-metric scrapes) and the engine logs of every start are on
  the cluster's shared filesystem under the run's `pd-agentx/artifacts/` and `pd-agentx/runs/` directories.

## 7. Open items

1. **Same-concurrency AFD cells (c32, c64)** for a direct comparison with native `pd-low`/`pd-high`. Ready to run
   with the run scripts (`restart-and-run.sh <job-name> configs/afd-low.env gb200-afd-c32
   CONCURRENCY=32`, then c64 with `configs/afd-high.env`); about 1.5 h each on the same 4 trays, which need to
   be held for the whole run.
2. **M2N payload on SM100 is BF16**, not the FP8 the recipe README describes (§5 issue 7): confirm it is
   intended, or enable the FP8 wire on SM100 and re-measure the c4 ITL gap (+8.7%).
3. **The prefill is the next limit at the high points** (queue 27 native, 65 AFD; TTFT 63–76 s mean). A second
   prefill instance, or a larger prefill batch where memory allows, is the lever for TTFT at high load.
4. **FFN tray headroom** is 8.6 GiB per GPU (§3.2). Raising `MAX_NUM_SEQS_ATTN` or the graph sizes to use AFD's
   3× KV capacity has to be checked against it.
5. Cluster cleanup when done with these trays: the two 0-replica StatefulSets, their headless Services, the
   ComputeDomain and the recipe ConfigMap (all deleted at the end of this run).
