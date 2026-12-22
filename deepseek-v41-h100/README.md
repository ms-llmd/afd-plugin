# DeepSeek-V4.1-Flash: AFD against plain vLLM on H100

As of 2026-12-21.

Terms used below:

- **AFD xAyF**: the AFD plugin with x Attention GPUs and y FFN (expert) GPUs, DeepEP M2N between them, the FFN
  on the standalone FFN service.
- **Plain DPn**: plain vLLM with one engine per GPU on n GPUs, the experts split across them (EP).
- **Pinned**: a session-affinity proxy sends every request of an AgentX session to the same engine.
- **CPU cache**: vLLM's OffloadingConnector (TieringOffloadingSpec, 4 blocks per chunk) with 64 GiB of host
  memory per engine for KV.
- **Replay**: vLLM's SWA bounded replay for V4.1 prefill; AFD runs it only with a change that is not merged
  yet, branch [`feat/deepseek-v41-bounded-replay`](https://github.com/ms-llmd/afd-plugin/tree/feat/deepseek-v41-bounded-replay) (runs kv2 to
  kv6, bal1, dbo1, dbo2, pd3 and ah2).
- **DSpark**: vLLM's speculative decoding with DeepSeek-V4.1's own drafter. Runs kv6 and kv7 draft 3 tokens per
  step with probabilistic drafting.
- **DBO**: dual batch overlap. Each decode step is split into two microbatches, so one half's Attention runs
  while the other half's experts run on the FFN GPUs. On the V4.1 Attention only with a change that is not
  merged, branch [`feat/deepseek-v41-dbo`](https://github.com/ms-llmd/afd-plugin/tree/feat/deepseek-v41-dbo) (built on the replay branch).

Every measured cell of the study, by experiment, except run kv1 (long conversations on 8 H100), which has no AFD cell to compare with. Plain vLLM leads on the short traces once its sessions are pinned and in decode-only runs until its KV cache is full; in P/D plain leads by 7% in output tokens/s and 4% in requests/s once both servers keep SWA bounded replay. AFD’s one clear lead is with long conversations at 256 sessions, where it finishes 36% more requests per second at the same output tokens/s; with DSpark on both sides it gives 6% more output tokens/s and 50% more requests per second. Spreading AFD over two nodes (12 Attention + 4 FFN GPUs) gives 20 to 34% less output per GPU than on one node. DBO on the AFD Attention adds at most 8% decode output. All runs: DeepSeek-V4.1-Flash on H100 80 GB with vLLM 0.34.0; every AgentX cell is one 15-minute window, with output tok/s summed over the deployment. AgentX: agentx-harness 1.0.14 on the dataset semianalysisai/cc-traces-weka-062126 (revision 23f152f6); AFD runs use the plugin's CUDA DeepSeek-V4.1 adapter (vllm-project/afd-plugin#758).

## Long conversations, 6 H100, sessions pinned

AFD’s one clear lead is here: with the CPU KV cache on both sides, AFD 2A4F and plain vLLM DP6 give the same output tok/s at 256 sessions, and AFD finishes 36% more requests per second with a mean TTFT of 7.4 s against 84 s. With DSpark on both sides AFD stays ahead: 2,030 against 1,912 output tok/s and 2.93 against 1.95 requests/s. At 128 sessions plain with the cache is 8% ahead; without it plain collapses there. Runs kv2 to kv7 (2026-12-19 to 21): AgentX traces up to 990K tokens, 1M context, every session pinned to one engine, 3 warmup requests per session. AFD runs SWA bounded replay. Plain runs 64 sequences per engine and CUDA graphs up to 32 (with DSpark: decode graphs for 1 to 32 requests, no prefill graphs). DSpark drafts 3 tokens per step, probabilistic drafting.

| Setup | Sessions | Output tok/s | Requests/s | TTFT mean / P95 (s) | ITL mean (ms) | Requests running, mean | GPU KV pool in use, mean | Run | Note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Plain DP6 | 64 | 1,188 | 1.43 | 1.2 / 4.0 | 41 | 46 | 38% | kv3 |  |
| AFD 2A4F | 64 | 1,130 | 1.36 | 1.6 / 6.8 | 41 | 47 | 15% | kv3 |  |
| Plain DP6 | 128 | 284 | 0.56 | 65 / 308 | 292 | 120 | 78% | kv3 | drops and recomputes conversations |
| Plain DP6 + CPU cache | 128 | 1,648 | 2.31 | 7.3 / 39 | 69 | 124 | 80% | kv4 | 1 failed request (client side) |
| AFD 2A4F | 128 | 1,521 | 2.21 | 2.7 / 14 | 86 | 143 | 35% | kv2 |  |
| Plain DP6 + CPU cache | 256 | 1,544 | 1.97 | 84 / 171 | 67 | 113 | 94% | kv5 | most requests wait for a free slot; 1 failed request (client side) |
| AFD 2A4F + CPU cache | 256 | 1,575 | 2.67 | 7.4 / 43 | 148 | 280 | 79% | kv5 | 256 sequences per Attention rank |
| Plain DP6 + CPU cache + DSpark | 256 | 1,912 | 1.95 | 114 / 257 | 28 | 51 | 87% | kv7 | decode-only CUDA graphs, one CPU-cache load at a time |
| AFD 2A4F + CPU cache + DSpark | 256 | 2,030 | 2.93 | 29 / 78 | 88 | 200 | 92% | kv6 | 256 sequences per Attention rank |

## Short traces, 6 H100, sessions pinned

Pinned plain DP6 gives more output than any AFD cell on these traces: 1,526 tok/s at 64 sessions, 1,986 with DSpark, against at most 904 for AFD (1A4F on 5 GPUs, next table). Run pin1 (2026-12-18): AgentX traces capped at 250K tokens.

| Setup | Sessions | Output tok/s | Requests/s | TTFT mean / P95 (s) | ITL mean (ms) | Requests running, mean | GPU KV pool in use, mean | Run | Note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Plain DP6 | 64 | 1,526 | 2.30 | 0.8 / 2.6 | 40 | 64 | 18% | pin1 |  |
| Plain DP6 + DSpark | 64 | 1,986 | 2.63 | 0.8 / 2.6 | 30 | 55 | 17% | pin1 |  |

## Short traces, 5 and 6 H100, not pinned

AFD 1A4F beats unpinned plain DP5 (867 against 460 output tok/s at 64 sessions), a lead that comes from the routing: unpinned plain spreads each session over its engines and loses its prefix cache, while AFD 1A4F has one Attention engine; pinned plain DP6 gives 1,526 (table above). On 6 GPUs AFD 2A4F and plain DP6 stay within 7% of each other, except with DSpark (plain 17% ahead). Runs agx1 to agx10 (2026-12-16 and 17): traces capped at 250K tokens; AFD without bounded replay. The GPU count is in the setup: plain DPn uses n GPUs, AFD xAyF x + y. AFD 2A4F at 16 sessions in agx1 ran out of memory (44 failed requests) and ran again in agx2.

| Setup | Sessions | Output tok/s | Requests/s | TTFT mean / P95 (s) | ITL mean (ms) | Requests running, mean | GPU KV pool in use, mean | Run | Note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Plain DP5 | 32 | 457 | 0.94 | 2.3 / 7.7 | 66 | 31 | 22% | agx4 |  |
| AFD 1A4F | 32 | 711 | 1.14 | 1.3 / 4.7 | 36 | 24 | 8% | agx3 |  |
| Plain DP5 | 64 | 460 | 0.93 | 7.7 / 41 | 147 | 78 | 49% | agx4 |  |
| AFD 1A4F | 64 | 867 | 1.50 | 12 / 24 | 63 | 62 | 17% | agx4 | 64 sequences |
| AFD 1A4F | 64 | 904 | 1.64 | 2.4 / 11 | 76 | 76 | 21% | agx7 | 128 sequences |
| AFD 1A4F + DSpark | 64 | 904 | 1.61 | 4.2 / 17 | 75 | 73 | 25% | agx9 |  |
| AFD 1A4F | 128 | 844 | 1.66 | 35 / 56 | 124 | 121 | 32% | agx7 | 128 sequences |
| Plain DP6 | 16 | 470 | 0.57 | 1.9 / 6.2 | 33 | 13 | 4% | agx1 |  |
| AFD 2A4F | 16 | 439 | 0.58 | 1.9 / 7.2 | 35 | 13 | 2% | agx2 |  |
| Plain DP6 | 48 | 611 | 1.24 | 2.5 / 9.2 | 83 | 55 | 16% | agx2 |  |
| AFD 2A4F | 48 | 644 | 1.26 | 2.5 / 8.4 | 81 | 54 | 8% | agx2 |  |
| Plain DP6 | 64 | 622 | 1.19 | 4.4 / 18 | 117 | 78 | 21% | agx8 |  |
| Plain DP6 + DSpark | 64 | 878 | 1.50 | 5.5 / 19 | 85 | 74 | 22% | agx10 |  |
| AFD 2A4F + DSpark | 64 | 752 | 1.36 | 7.9 / 38 | 93 | 72 | 13% | agx10 |  |
| Plain DP6 | 96 | 632 | 1.35 | 9.5 / 58 | 187 | 130 | 31% | agx5 |  |
| Plain DP3 x TP2 | 96 | 501 | 1.11 | 16 / 98 | 239 | 130 | 38% | agx5 |  |
| AFD 2A4F | 96 | 596 | 1.32 | 12 / 82 | 190 | 127 | 15% | agx5 | 1 failed request (client side) |
| Plain DP6 | 128 | 559 | 1.34 | 19 / 109 | 256 | 171 | 42% | agx8 |  |
| AFD 2A4F | 128 | 580 | 1.38 | 18 / 108 | 249 | 166 | 21% | agx8 |  |

## Full P/D, 8 prefill + 8 decode H100

With SWA bounded replay on both servers, AFD decode comes within 7% of plain P/D: 1,610 against 1,737 output tok/s and 2.29 against 2.39 requests/s (run pd3, 2026-12-20). Before the bounded-replay change, AFD needed the prefill tier off replay and served 1.11 against 2.40 requests/s (run pd2, 2026-12-17); behind that same replay-off prefill, AFD decode matched plain decode in requests/s but produced 10% fewer output tok/s. Short traces, NIXL KV transfer, sessions not pinned; output tok/s for the whole 16-GPU deployment; running and KV pool on the decode tier.

| Setup | Sessions | Output tok/s | Requests/s | TTFT mean / P95 (s) | ITL mean (ms) | Requests running, mean | GPU KV pool in use, mean | Run | Note |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Plain prefill DP8 + plain decode DP8 | 64 | 1,737 | 2.39 | 13 / 32 | 16 | 31 | 5% | pd3 |  |
| Plain prefill DP8 + AFD 4A4F decode, both with replay | 64 | 1,610 | 2.29 | 12 / 30 | 21 | 37 | 3% | pd3 |  |
| Plain prefill DP8 + plain decode DP8 | 64 | 1,748 | 2.40 | 13 / 32 | 16 | 31 | 5% | pd2 |  |
| Plain prefill DP8 without replay + AFD 4A4F decode | 64 | 755 | 1.11 | 54 / 98 | 16 | 15 | 1% | pd2 | before the bounded-replay change |
| Plain prefill DP8 + plain decode DP8, both without replay | 64 | 840 | 1.11 | 57 / 105 | 14 | 13 | 2% | pd2 |  |

## Decode-only, 8 H100, prefill faked

Plain DP8 is 4 to 38% ahead until the load passes about twice its KV capacity, where AFD 4A4F leads by 2 to 9%. Runs dec1 to dec3 (2026-12-17): the decode-bench connector fills each prompt’s KV at once, random prompts, 256 output tokens each; plain DP8 with 512 sequences per engine, 2,096 batched tokens, a 0.88 memory share and CUDA graphs up to 256, AFD 4A4F without bounded replay. dec2 and dec3 drove the load with more client processes; points that ran twice show both.

| Context (tokens) | Concurrent requests | AFD 4A4F (tok/s) | Plain DP8 (tok/s) | Ahead | Run | Note |
| --- | ---: | ---: | ---: | --- | --- | --- |
| 64K | 128 | 3,924 | 4,956 | plain 26% | dec1 |  |
| 64K | 256 | 5,735 | 6,980 | plain 22% | dec1 |  |
| 64K | 512 | 7,661 | 10,555 | plain 38% | dec1 |  |
| 64K | 512 | 8,090 | 10,452 | plain 29% | dec2 |  |
| 64K | 1,024 | 10,351 | 11,743 | plain 13% | dec1 | plain KV full |
| 64K | 1,024 | 10,806 | 12,677 | plain 17% | dec2 | plain KV full |
| 64K | 1,536 | 11,922 | 12,952 | plain 9% | dec2 | plain KV full |
| 128K | 64 | 2,412 | 3,014 | plain 25% | dec1 |  |
| 128K | 128 | 3,566 | 4,660 | plain 31% | dec1 |  |
| 128K | 256 | 5,084 | 6,506 | plain 28% | dec1 |  |
| 128K | 512 | 7,016 | 7,454 | plain 6% | dec1 | plain KV full |
| 128K | 512 | 7,504 | 7,796 | plain 4% | dec2 | plain KV full |
| 128K | 768 | 8,512 | 8,091 | AFD 5% | dec2 | plain KV full |
| 128K | 1,024 | 9,080 | 8,357 | AFD 9% | dec2 | plain KV full |
| 256K | 32 | 1,517 | 1,781 | plain 17% | dec1 |  |
| 256K | 64 | 2,218 | 2,904 | plain 31% | dec1 |  |
| 256K | 128 | 3,086 | 4,074 | plain 32% | dec1 |  |
| 256K | 256 | 4,285 | 4,668 | plain 9% | dec1 | plain KV full |
| 256K | 256 | 4,577 | 5,028 | plain 10% | dec3 | plain KV full |
| 256K | 384 | 5,453 | 5,359 | AFD 2% | dec3 | plain KV full |
| 256K | 512 | 5,715 | 5,353 | AFD 7% | dec3 | plain KV full |

## Decode-only, 6 H100, AFD 2A4F only

These points measured AFD’s decode steps to predict what DBO would gain; there is no plain counterpart. Run bal1 (2026-12-20): decode-bench connector, one wave of requests per point, 800 output tokens each, AFD GPU profiler on both roles, no DBO.

| Context (tokens) | Requests | Per Attention rank | Output tok/s | Time per output token, mean (ms) |
| --- | ---: | ---: | ---: | ---: |
| 128K | 64 | 32 | 2,167 | 27 |
| 128K | 128 | 64 | 3,030 | 38 |
| 128K | 256 | 128 | 3,973 | 56 |
| 16K | 128 | 64 | 3,578 | 34 |
| 16K | 256 | 128 | 5,136 | 48 |
| 16K | 512 | 256 | 7,571 | 63 |

## DBO on the V4.1 Attention, 6 H100, decode-only

DBO adds at most 7.6% decode output and loses about 3% at 32 and at 256 requests per Attention GPU; the answers do not change (full GSM8K 92.7% with DBO, 92.3% without). Runs dbo1 and dbo2 (2026-12-20): AFD 2A4F with the DBO change of branch `feat/deepseek-v41-dbo`, decode steps split into two microbatches, prefill faked, the points of run bal1.

| Context (tokens) | Requests per Attention rank | Output tok/s without DBO | Output tok/s with DBO | Change |
| --- | ---: | ---: | ---: | ---: |
| 128K | 32 | 2,188 | 2,129 | −2.7% |
| 128K | 64 | 3,034 | 3,134 | +3.3% |
| 128K | 128 | 3,968 | 4,268 | +7.6% |
| 16K | 64 | 3,587 | 3,616 | +0.8% |
| 16K | 128 | 5,155 | 5,517 | +7.0% |
| 16K | 256 | 7,565 | 7,330 | −3.1% |

The profiler traces of run bal1 predicted more (each point read against the point at half its load):

| Context (tokens) | Per Attention rank | Step without DBO (ms) | FFN / Attention compute | Predicted step with DBO (ms) | Predicted gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128K | 64 | 35.1 | 1.02 | 28.7 | 1.22x |
| 128K | 128 | 51.3 | 1.09 | 37.0 | 1.39x |
| 16K | 128 | 44.8 | 1.50 | 36.0 | 1.25x |
| 16K | 256 | 59.7 | 1.22 | 54.4 | 1.10x |

Measured with DBO, the GPU step got only 1.02 to 1.13 times shorter: the round trip between Attention and FFN stays exposed with two microbatches, and DBO adds about 2 ms of host time per step.

## Decode-only, two nodes (16 H100), 12 Attention + 4 FFN GPUs

Two nodes give 20 to 34% less output per GPU than AFD 4A4F on one node at the same requests per Attention GPU. Run ah2 (2026-12-21): layout `6A2F,6A2F` (6 Attention and 2 FFN GPUs on each node), decode-bench connector, the client and loads of runs dec2 and dec3; the one-node column is those runs’ AFD 4A4F at the same requests per Attention GPU.

| Context (tokens) | Concurrent requests | Per Attention GPU | Output tok/s, 16 GPUs | Per GPU | Per GPU, AFD 4A4F on one node | Change | Time per output token, mean (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64K | 1,536 | 128 | 11,367 | 710 | 1,011 | −30% | 122 |
| 64K | 3,072 | 256 | 14,309 | 894 | 1,351 | −34% | 195 |
| 128K | 1,536 | 128 | 10,467 | 654 | 938 | −30% | 128 |
| 128K | 2,304 | 192 | 12,444 | 778 | 1,064 | −27% | 162 |
| 256K | 768 | 64 | 7,296 | 456 | 572 | −20% | 88 |
| 256K | 1,152 | 96 | 8,673 | 542 | 682 | −21% | 111 |

## Answer checks

With replay on the AFD side, the repo's DeepSeek-V4.1 E2E entry passed (native control, AFD 2A4F eager and graph with the logprob check, the DSpark case), and the full GSM8K set (1,319 questions, 8-shot) scored 93.0% with replay, 92.9% without it and 92.6% on plain vLLM DP6. Prefill of one cold prompt took 12.1 s with replay against 22.4 s without at 250K tokens, and 59.7 s against 154.3 s at 980K.

DBO kept the answers (run dbo1): 16 of 16 long-context recall prompts of 53K to 133K tokens right, decoded together, and full GSM8K 92.7% with DBO (graph and eager) against 92.3% without.

Every AgentX number above comes from the cell's AgentX summary (`summary.json`).
