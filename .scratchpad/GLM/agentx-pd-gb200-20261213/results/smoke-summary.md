# AgentX cell gb200-pd-smoke

Deployment `pd-native`, load point `low`, concurrency 4, dataset `semianalysis_cc_traces_weka_062126_256k` @ `8fecd2fc5669`, max context 262144, decode / prefill GPUs 8 / 8, 1.0.14.

| Metric | Value |
| --- | ---: |
| Output tok/s per decode GPU | 16.59 |
| Output tok/s per total GPU | 8.30 |
| Output tok/s | 132.75 |
| Input tok/s per prefill GPU | 1,463.02 |
| Requests/s | 0.18 |
| TTFT mean / P95 (ms) | 2,827.37 / 6,255.63 |
| ITL mean / P95 (ms) | 21.02 / 23.90 |
| ISL / OSL mean | 66,778.40 / 757.40 |
| Decode KV pool mean / P95 (%) | 6.57 / 11.13 |
| Effective decode concurrency mean / P95 | 2.91 / 6.27 |
| Prefill queue mean / first third / last third | 0.00 / 0.01 / 0.00 |
| Prefix hit % prefill / decode | 57.90 / 64.41 |
| Decode prompt tokens by KV transfer (%) | 35.59 |
| Requests / failed | 163.00 / — |

Missing from the cell: `error_request_count`
