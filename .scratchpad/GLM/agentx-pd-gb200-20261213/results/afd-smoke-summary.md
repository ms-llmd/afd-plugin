# AgentX cell gb200-afd-smoke

Deployment `pd-afd`, load point `low`, concurrency 4, dataset `semianalysis_cc_traces_weka_062126_256k` @ `8fecd2fc5669`, max context 262144, decode / prefill GPUs 8 / 8, 1.0.14.

| Metric | Value |
| --- | ---: |
| Output tok/s per decode GPU | 16.55 |
| Output tok/s per total GPU | 8.28 |
| Output tok/s | 132.44 |
| Input tok/s per prefill GPU | 1,462.92 |
| Requests/s | 0.18 |
| TTFT mean / P95 (ms) | 2,547.14 / 6,053.60 |
| ITL mean / P95 (ms) | 22.85 / 26.41 |
| ISL / OSL mean | 66,773.94 / 755.61 |
| Decode KV pool mean / P95 (%) | 2.28 / 3.85 |
| Effective decode concurrency mean / P95 | 3.04 / 6.83 |
| Prefill queue mean / first third / last third | 0.00 / 0.00 / 0.00 |
| Prefix hit % prefill / decode | 58.20 / 78.95 |
| Decode prompt tokens by KV transfer (%) | 21.05 |
| Requests / failed | 163.00 / — |

Missing from the cell: `error_request_count`
