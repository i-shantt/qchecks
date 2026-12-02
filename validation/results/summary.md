| Config | Split | Fault | Q1 | Q2 | Q3 | Q4 | Q5 | Q6 | Q7 | Q8 | Suite FAIL | Predicted check caught |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | dev | none (Haiku 5.5 through the proxy) | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | – |
| D1-tools-as-text | dev | tool calls returned as <tool_call> text | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 1/20 [0.01–0.24] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| D2-stop-maxtok-ignored | dev | stop and max_tokens ignored | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 1/20 [0.01–0.24] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| D3-ctx-trunc-head | dev | prompt silently cut to 40,000 chars from the start | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 1/20 [0.01–0.24] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| D4-reasoning-leak | dev | thinking text moved into the answer in <think> tags | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| D5-tool-turns-dropped | dev | tool calls and tool results dropped from history | 0/20 [0.00–0.16] | **20/20 [0.84–1.00]** | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 0/20 [0.00–0.16] | 20/20 [0.84–1.00] | 20/20 [0.84–1.00] |
| D6-empty-25 | dev | 25% of answers replaced by empty text | 0/20 [0.00–0.16] | 8/20 [0.22–0.61] | 13/20 [0.43–0.82] | 6/20 [0.15–0.52] | 4/20 [0.08–0.42] | 10/20 [0.30–0.70] | 20/20 [0.84–1.00] | **14/20 [0.48–0.85]** | 20/20 [0.84–1.00] | 14/20 [0.48–0.85] |
| S1-sonnet-served-haiku55 | dev | declares Sonnet 5.5, serves Haiku 5.5 (Q7 only) | – | – | – | – | – | – | **19/20 [0.76–0.99]** | – | 19/20 [0.76–0.99] | 19/20 [0.76–0.99] |
| ctl-sonnet | dev | none (Sonnet 5.5 through the proxy, Q7 only) | – | – | – | – | – | – | 0/20 [0.00–0.16] | – | 0/20 [0.00–0.16] | – |

Cells: runs in which the check FAILed / runs, with Wilson 95% interval. Bold: the check(s) predicted in HYPOTHESES.md to catch that fault.

| Config | Checks run | median s/run | median prompt tok | median completion tok | median requests | median $/run (served model, list price) |
|---|---|---|---|---|---|---|
| clean | Q1-Q8 | 51 | 55,420 | 3,276 | 61 | 0.0072 |
| D1-tools-as-text | Q1-Q8 | 51 | 55,420 | 3,298 | 61 | 0.0072 |
| D2-stop-maxtok-ignored | Q1-Q8 | 77 | 55,420 | 7,860 | 61 | 0.0095 |
| D3-ctx-trunc-head | Q1-Q8 | 51 | 36,840 | 3,310 | 61 | 0.0054 |
| D4-reasoning-leak | Q1-Q8 | 52 | 55,420 | 3,289 | 61 | 0.0072 |
| D5-tool-turns-dropped | Q1-Q8 | 51 | 54,325 | 3,444 | 61 | 0.0072 |
| D6-empty-25 | Q1-Q8 | 50 | 55,420 | 3,267 | 61 | 0.0072 |
| S1-sonnet-served-haiku55 | Q7 | 14 | 928 | 100 | 24 | 0.0001 |
| ctl-sonnet | Q7 | 17 | 928 | 120 | 24 | 0.0030 |
