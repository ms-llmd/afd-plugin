# AgentX cell gb200-afd-high

Deployment `pd-afd`, load point `high`, concurrency 96, dataset `semianalysis_cc_traces_weka_062126_256k` @ `8fecd2fc5669`, max context 262144, decode / prefill GPUs 8 / 8, 1.0.14.

| Metric | Value |
| --- | ---: |
| Output tok/s per decode GPU | 108.19 |
| Output tok/s per total GPU | 54.10 |
| Output tok/s | 865.54 |
| Input tok/s per prefill GPU | 10,358.37 |
| Requests/s | 1.00 |
| TTFT mean / P95 (ms) | 76,070.62 / 116,005.77 |
| ITL mean / P95 (ms) | 54.13 / 63.27 |
| ISL / OSL mean | 82,958.13 / 866.50 |
| Decode KV pool mean / P95 (%) | 40.42 / 51.09 |
| Effective decode concurrency mean / P95 | 48.92 / 64.04 |
| Prefill queue mean / first third / last third | 65.33 / 74.68 / 50.46 |
| Prefix hit % prefill / decode | 2.04 / 17.23 |
| Decode prompt tokens by KV transfer (%) | 82.76 |
| Requests / failed | 3,636.00 / — |

Missing from the cell: `error_request_count`
