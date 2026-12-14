# AgentX cell gb200-pd-low

Deployment `pd-native`, load point `low`, concurrency 32, dataset `semianalysis_cc_traces_weka_062126_256k` @ `8fecd2fc5669`, max context 262144, decode / prefill GPUs 8 / 8, 1.0.14.

| Metric | Value |
| --- | ---: |
| Output tok/s per decode GPU | 69.74 |
| Output tok/s per total GPU | 34.87 |
| Output tok/s | 557.94 |
| Input tok/s per prefill GPU | 8,040.00 |
| Requests/s | 0.66 |
| TTFT mean / P95 (ms) | 14,351.19 / 32,252.41 |
| ITL mean / P95 (ms) | 32.43 / 40.50 |
| ISL / OSL mean | 97,365.22 / 844.59 |
| Decode KV pool mean / P95 (%) | 55.79 / 72.67 |
| Effective decode concurrency mean / P95 | 18.21 / 24.44 |
| Prefill queue mean / first third / last third | 1.93 / 4.37 / 0.67 |
| Prefix hit % prefill / decode | 19.88 / 15.63 |
| Decode prompt tokens by KV transfer (%) | 84.37 |
| Requests / failed | 2,398.00 / — |

Missing from the cell: `error_request_count`
