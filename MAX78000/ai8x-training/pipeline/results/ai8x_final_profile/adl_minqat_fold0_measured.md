Clock/context: M4 100 MHz, CNN engine 50 MHz, 64 CNN processors, 442 KB weight memory, 512 KB data memory.

Inference time is `RESULT time_us` from the generated CNN timer: `load_input_from_buffer()` runs before `cnn_start()`, and `cnn_unload()`/softmax run after the timer stops.

| Model | #Params | #MMACs | MAC/cycle | Pure inference | UART e2e | FW post-RX | Load/unload+SM | Weight KB | CNN data KB | Energy | MAC/W | Accuracy | Metric |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Tiny | 9,221 | 0.567 | 46.94 | 250.0 us median | 93.95 ms median | 317.0 us | 67.0 us | 8.89 | 11.22 | TBD | TBD | TBD | Macro-F1 |
| Small | 73,893 | 7.099 | 157.99 | 907.0 us median | 94.96 ms median | 974.0 us | 67.0 us | 71.78 | 28.27 | TBD | TBD | TBD | Macro-F1 |
| ResNet | 84,229 | 8.451 | 89.90 | 1889.0 us median | 95.92 ms median | 1956.0 us | 67.0 us | 77.78 | 28.52 | TBD | TBD | TBD | Macro-F1 |

Notes:
- QAT was performed via ai8x; q8 on-device inference is bit-exact to ai8x simulation.
- `#Params` is counted from the exact q8 checkpoint recorded in the ai8xize log, including biases.
- `#MMACs` is the ai8xize hardware macc count divided by 1e6.
- `MAC/cycle` is ai8xize macc count divided by ai8xize estimated CNN cycles.
- `CNN data KB` is the mapped CNN SRAM activation/input footprint estimated from processors, offsets, dimensions, and data width in the ai8xizer log.
- `FW post-RX` excludes UART receive and printf; it is load + pure CNN + unload + software softmax.
- `Load/unload+SM` is measured with a separate microsecond firmware timer on TMR1.
- UART e2e sends 904 bytes at 78.47 ms theoretical wire time before firmware/host overhead.
- Energy fields use pure CNN inference time. Pass `--power-mw` or `--current-ma --voltage-v` after measuring board power/current.
- Accuracy/F1 should be filled from float32 and quantized evaluation results.
