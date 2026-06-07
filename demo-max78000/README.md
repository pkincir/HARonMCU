# ADL MAX78000 Live Replay Demo

This folder is a self-contained demo bundle for replaying ADL inertial samples to the MAX78000 over UART and showing live predictions while switching between folds.

## Contents

- `send_har_tiny_uart_sample.py`: Python sender, sample browser, live plot, and fold flashing UI.
- `run_replay_demo.sh`: convenience launcher for the ADL fold-button replay demo.
- `har_tiny_uart_main.c`: UART firmware source used in the bundled synthesized projects.
- `samples/adl_train_save_samples/`: replay samples with the original fold/class folder structure.
- `synthed_net/`: generated MAX78000 projects for ADL minqat tiny, small, and resnet, folds 0-6.

## Requirements

- MAX78000 board connected over USB/UART.
- Python with `numpy`, `pyserial`, and `matplotlib`.
- Maxim/Analog Devices MSDK installed locally.
- GNU Arm Embedded toolchain available on `PATH`, including `arm-none-eabi-gcc` and `arm-none-eabi-size`.
- OpenOCD available on `PATH`.
- `make` available on `PATH`.
- `MAXIM_PATH` set to the root of the MSDK installation when running from this standalone demo folder.

The generated projects default to `TARGET=MAX78000` and `BOARD=FTHR_RevA`. The fold buttons flash by running `make flash.openocd` inside the selected project under `synthed_net/`.

Install the Python packages in your environment:

```bash
pip install -r requirements-demo.txt
```

Quick dependency checks:

```bash
make --version
arm-none-eabi-gcc --version
arm-none-eabi-size --version
openocd --version
test -d "$MAXIM_PATH/Libraries/CMSIS"
```

If `MAXIM_PATH` is not already set:

```bash
export MAXIM_PATH=/path/to/MaximSDK
```

The SDK/toolchain/OpenOCD are external dependencies and are not bundled in this folder.

## Flashing Check

Before using the fold-button UI, you can verify flashing with one project:

```bash
cd synthed_net/har-adl-final-tiny-fold0/har-adl-final-tiny-fold0
make
make flash.openocd
cd ../../..
```

If your board is not `FTHR_RevA`, pass the board name to make:

```bash
make BOARD=EvKit_V1
make BOARD=EvKit_V1 flash.openocd
```

## Run

From this folder:

```bash
PORT=/dev/cu.usbmodem102 MODEL=tiny ./run_replay_demo.sh
```

If `MAXIM_PATH` is not exported globally:

```bash
MAXIM_PATH=/path/to/MaximSDK PORT=/dev/cu.usbmodem102 MODEL=tiny ./run_replay_demo.sh
```

Use `MODEL=small` or `MODEL=resnet` to demo the other ADL networks:

```bash
PORT=/dev/cu.usbmodem102 MODEL=small ./run_replay_demo.sh
PORT=/dev/cu.usbmodem102 MODEL=resnet ./run_replay_demo.sh
```

The script opens a live plot with fold buttons. Choose a sample in the terminal, then click a fold button to flash that fold and replay the sample. After one fold is active, choosing another sample replays it on the active fold without reflashing; clicking another fold flashes that model/fold and replays the same selected sample.

## Useful Options

Run the Python script directly for more control:

```bash
python send_har_tiny_uart_sample.py \
  --port /dev/cu.usbmodem102 \
  --label-set adl \
  --replay-live \
  --plot-live \
  --fold-buttons \
  --fold-model tiny \
  --fold-count 7
```

Dry-run without hardware:

```bash
python send_har_tiny_uart_sample.py --replay-live --dry-run --plot-live --fold-buttons
```

Skip flashing and only replay on the currently flashed board:

```bash
python send_har_tiny_uart_sample.py \
  --port /dev/cu.usbmodem102 \
  --label-set adl \
  --replay-live \
  --plot-live \
  --fold-buttons \
  --skip-flash
```
