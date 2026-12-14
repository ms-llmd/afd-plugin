# AgentX cell gb200-pd-high

Deployment `pd-native`, load point `high`, concurrency 64, dataset `semianalysis_cc_traces_weka_062126_256k` @ `8fecd2fc5669`, max context 262144, decode / prefill GPUs 8 / 8, 1.0.14.

| Metric | Value |
| --- | ---: |
| Output tok/s per decode GPU | 78.07 |
| Output tok/s per total GPU | 39.04 |
| Output tok/s | 624.60 |
| Input tok/s per prefill GPU | 7,871.90 |
| Requests/s | 0.73 |
| TTFT mean / P95 (ms) | 63,190.24 / 136,628.79 |
| ITL mean / P95 (ms) | 45.96 / 75.68 |
| ISL / OSL mean | 85,853.91 / 851.51 |
| Decode KV pool mean / P95 (%) | 74.04 / 87.26 |
| Effective decode concurrency mean / P95 | 30.75 / 44.34 |
| Prefill queue mean / first third / last third | 27.32 / 44.50 / 13.82 |
| Prefix hit % prefill / decode | 4.99 / 2.16 |
| Decode prompt tokens by KV transfer (%) | 97.84 |
| Requests / failed | 2,670.00 / — |

Missing from the cell: `error_request_count`
