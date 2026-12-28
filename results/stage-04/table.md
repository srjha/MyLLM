Bits per byte on the FineWeb-Edu yardstick set (lower is better), `small` shape, 199,999,488 tokens each, weights after the last step.

Baseline seeds 1, 2, 3: 1.1812, 1.1824, 1.1845. Spread 0.0033, so a change has to move bits per byte by more than 0.0066 to count. Rule: simpler.

Each run is compared with the baseline of the same seed, so both saw the same batches.

| Run | Seed | Parameters | FineWeb-Edu | Change | Verdict | Kept | TinyStories | Shakespeare | Next word |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| baseline-s1 | 1 | 23.33M | 1.1812 |  |  |  | 1.2614 | 2.2372 | 59.9% |
| baseline-s2 | 2 | 23.33M | 1.1824 |  |  |  | 1.2617 | 2.1830 | 60.2% |
| baseline-s3 | 3 | 23.33M | 1.1845 |  |  |  | 1.2738 | 2.2937 | 61.5% |
| rope | 1 | 23.23M | 1.1645 | -0.0167 | better | yes | 1.2440 | 2.2192 | 59.3% |
| rmsnorm | 1 | 23.32M | 1.1822 | +0.0010 | same | yes | 1.2612 | 2.2003 | 58.7% |
| swiglu | 1 | 23.33M | 1.1846 | +0.0034 | same | no | 1.2643 | 2.2656 | 59.5% |
| no-bias | 1 | 23.30M | 1.1846 | +0.0034 | same | yes | 1.2597 | 2.2294 | 59.9% |
| gqa | 1 | 22.15M | 1.1864 | +0.0052 | same | yes | 1.2709 | 2.2874 | 58.5% |
| llama | 1 | 23.20M | 1.1682 | -0.0130 |  |  | 1.2443 | 2.2481 | 60.6% |
| llama-s2 | 2 | 23.20M | 1.1683 | -0.0141 |  |  | 1.2521 | 2.2539 | 59.8% |
| winners-no-gqa | 1 | 23.20M | 1.1669 | -0.0143 |  |  | 1.2411 | 2.2180 | 60.0% |
| winners | 1 | 22.03M | 1.1743 | -0.0069 |  |  | 1.2552 | 2.2390 | 60.5% |
