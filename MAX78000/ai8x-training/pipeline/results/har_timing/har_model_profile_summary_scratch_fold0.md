| Model | FP32 weights / params | Int8 weights / params | Peak act logical / deployed | Cycles | MACs | Total ops | Expected time | Real time | MAC throughput | Ops throughput |
|---|---|---|---|---|---|---|---|---|---|---|
| Tiny | 35.56 / 36.02 KiB | 8.89 / 9.00 KiB | 4.69 / 4.69 KiB | 12,073 | 566,752 | 588,256 | 241.46 us | 252 us | 2.25 GMAC/s | 2.33 GOPS/s |
| Small | 287.12 / 288.64 KiB | 71.78 / 72.16 KiB | 9.38 / 9.38 KiB | 44,935 | 7,099,328 | 7,163,456 | 898.70 us | 910 us | 7.80 GMAC/s | 7.87 GOPS/s |
| ResNet | 291.12 / 293.02 KiB | 72.78 / 73.25 KiB | 9.38 / 18.75 KiB | 94,009 | 8,451,008 | 8,555,456 | 1880.18 us | 1891 us | 4.47 GMAC/s | 4.52 GOPS/s |

Notes:
- Weight columns are shown as `weights only / parameters including bias`.
- Biases are small, but the parameter-including-bias number is the better deployment memory figure.
- ResNet deployed physical activation is larger because residual add operands use the gapped paired layout.
- MAC throughput is MACs divided by measured board inference time; ops throughput uses total hardware ops from ai8xize.
