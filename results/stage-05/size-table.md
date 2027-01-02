Bits per byte on the FineWeb-Edu yardstick set (lower is better). Llama layout without GQA, context 1024, 32,768 tokens per step, weights after the last step. Budgets: b0 = 8.72e+15 FLOPs, b1 = 3.49e+16 FLOPs.

| Run | Parameters | Tokens | Tokens per parameter | FineWeb-Edu | Minutes |
| --- | ---: | ---: | ---: | ---: | ---: |
| b0-12m | 11.6M | 115M | 9.9 | 1.1985 | 25.3 |
| b0-23m | 23.2M | 57M | 2.4 | 1.2435 | 22.1 |
| b0-42m | 42.5M | 31M | 0.7 | 1.4200 | 20.4 |
| b0-70m | 70.5M | 19M | 0.3 | 1.5650 | 19.6 |
| b1-12m | 11.6M | 459M | 39.6 | 1.1281 | 99.6 |
| b1-23m | 23.2M | 227M | 9.8 | 1.0841 | 86.7 |
| b1-42m | 42.5M | 124M | 2.9 | 1.1039 | 79.3 |
| b1-70m | 70.5M | 75M | 1.1 | 1.1617 | 75.0 |

b0: best size from the fit 10M (outside the measured range), about 14.1 tokens per parameter; lowest measured: 12m.

b1: best size from the fit 25M (inside the measured range), about 9.1 tokens per parameter; lowest measured: 23m.

The best size grows as compute to the power 0.656 between the two budgets.
