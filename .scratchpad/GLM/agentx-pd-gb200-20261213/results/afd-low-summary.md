# AgentX cell gb200-afd-low

Deployment `pd-afd`, load point `low`, concurrency 24, dataset `semianalysis_cc_traces_weka_062126_256k` @ `8fecd2fc5669`, max context 262144, decode / prefill GPUs 8 / 8, 1.0.14.

| Metric | Value |
| --- | ---: |
| Output tok/s per decode GPU | 63.27 |
| Output tok/s per total GPU | 31.64 |
| Output tok/s | 506.17 |
| Input tok/s per prefill GPU | 7,215.22 |
| Requests/s | 0.58 |
| TTFT mean / P95 (ms) | 8,144.33 / 19,197.73 |
| ITL mean / P95 (ms) | 33.55 / 37.37 |
| ISL / OSL mean | 99,021.85 / 868.34 |
| Decode KV pool mean / P95 (%) | 17.70 / 22.80 |
| Effective decode concurrency mean / P95 | 17.32 / 22.03 |
| Prefill queue mean / first third / last third | 0.39 / 0.61 / 0.29 |
| Prefix hit % prefill / decode | 27.81 / 76.78 |
| Decode prompt tokens by KV transfer (%) | 23.22 |
| Requests / failed | 2,116.00 / — |

Missing from the cell: `error_request_count`
