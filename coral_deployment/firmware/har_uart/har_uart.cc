// HAR UART inference demo for Coral Dev Board Micro.
//
// Protocol:
//   Host sends byte 'S' to run the packaged sample, or byte 'I' followed by
//   input_tensor->bytes raw int8 bytes.
//   Board replies one line:
//     RESULT pred=<id> q=<q0>,<q1>,<q2>,<q3>,<q4> scale=<s> zero=<z> us=<t>

#include <algorithm>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "libs/base/console_m7.h"
#include "libs/base/filesystem.h"
#include "libs/base/led.h"
#include "libs/base/timer.h"
#include "third_party/nxp/rt1176-sdk/devices/MIMXRT1176/fsl_device_registers.h"  // DWT cycle counter
#include "libs/tensorflow/utils.h"
#include "libs/tpu/edgetpu_manager.h"
#include "libs/tpu/edgetpu_op.h"
#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"
#include "third_party/tflite-micro/tensorflow/lite/c/common.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_error_reporter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_interpreter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "third_party/tflite-micro/tensorflow/lite/schema/schema_generated.h"

namespace coralmicro {
namespace {

// Pure-TPU model must compile to a single edgetpu-custom-op (no CPU builtins
// after it) or Coral Micro hangs in Invoke(). See
// project_docs/CORAL_EDGETPU_INVOKE_HANG_HANDOFF.md.
#ifdef HAR_UART_CPU
constexpr char kModelPath[] = "/models/har_tiny_scratch_fold0_cpu.tflite";
#elif defined(HAR_MODEL_PATH)
constexpr char kModelPath[] = HAR_MODEL_PATH;
#else
constexpr char kModelPath[] = "/models/har_small_scratch_fold0_edgetpu.tflite";
#endif
#ifdef HAR_SAMPLE_PATH
constexpr char kSamplePath[] = HAR_SAMPLE_PATH;
#else
constexpr char kSamplePath[] = "/models/har_tiny_scratch_fold0_sample0_int8.bin";
#endif
constexpr int kTensorArenaSize = 1024 * 1024;
#ifndef HAR_NUM_CLASSES
#define HAR_NUM_CLASSES 5
#endif
constexpr int kNumClasses = HAR_NUM_CLASSES;  // override for non-5-class datasets (e.g. WISDM=18)
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena, kTensorArenaSize);

// Cortex-M7 DWT cycle counter for per-stage on-chip profiling (counts core
// clock cycles; CpuCycles()/elapsed_us recovers the core frequency).
inline void EnableCycleCounter() {
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}
inline uint32_t CpuCycles() { return DWT->CYCCNT; }

void Trace(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  char buffer[160];
  const int len = vsnprintf(buffer, sizeof(buffer), fmt, ap);
  va_end(ap);
  if (len > 0) {
    ConsoleM7::GetSingleton()->EmergencyWrite("%s", buffer);
  }
}

bool ReadExact(void* dst, size_t bytes) {
  auto* out = static_cast<uint8_t*>(dst);
  size_t offset = 0;
  TickType_t last_print = xTaskGetTickCount();
  while (offset < bytes) {
    const size_t remaining = bytes - offset;
    const int chunk =
        static_cast<int>(std::min<size_t>(remaining, std::numeric_limits<int>::max()));
    const int n =
        ConsoleM7::GetSingleton()->Read(reinterpret_cast<char*>(out + offset), chunk);
    if (n > 0) {
      offset += static_cast<size_t>(n);
    } else {
      taskYIELD();
    }
    const auto now = xTaskGetTickCount();
    if (now - last_print > pdMS_TO_TICKS(1000)) {
      printf("RX_PROGRESS got=%u need=%u avail=%u\r\n",
             static_cast<unsigned>(offset), static_cast<unsigned>(bytes),
             static_cast<unsigned>(ConsoleM7::GetSingleton()->available()));
      last_print = now;
    }
  }
  return true;
}

template <typename T>
int Argmax(const T* data, int count) {
  int best = 0;
  T best_value = std::numeric_limits<T>::min();
  for (int i = 0; i < count; ++i) {
    if (data[i] > best_value) {
      best_value = data[i];
      best = i;
    }
  }
  return best;
}

void PrintResult(TfLiteTensor* output, uint64_t start_us, uint64_t end_us) {
  // newlib-nano printf does not support %llu (64-bit) conversions; the elapsed
  // time fits in 32 bits, so format as unsigned long with %lu.
  const unsigned long us = static_cast<unsigned long>(end_us - start_us);
  const bool is_int8 = output->type == kTfLiteInt8;
  const int pred = is_int8
      ? Argmax(tflite::GetTensorData<int8_t>(output), kNumClasses)
      : Argmax(tflite::GetTensorData<uint8_t>(output), kNumClasses);
  // Print pred + all kNumClasses quantized logits (works for any class count).
  printf("RESULT pred=%d q=", pred);
  for (int i = 0; i < kNumClasses; ++i) {
    const int v = is_int8
        ? static_cast<int>(tflite::GetTensorData<int8_t>(output)[i])
        : static_cast<int>(tflite::GetTensorData<uint8_t>(output)[i]);
    printf(i == 0 ? "%d" : ",%d", v);
  }
  printf(" scale=%f zero=%d us=%lu\r\n",
         output->params.scale, static_cast<int>(output->params.zero_point), us);
}

bool InvokeAndPrint(tflite::MicroInterpreter* interpreter,
                    TfLiteTensor* output) {
  Trace("INVOKE_START\r\n");
  const uint64_t start_us = TimerMicros();
  if (interpreter->Invoke() != kTfLiteOk) {
    printf("ERROR invoke_failed\r\n");
    return false;
  }
  const uint64_t end_us = TimerMicros();
  PrintResult(output, start_us, end_us);
  return true;
}

void Main() {
  printf("HAR UART %s demo\r\n",
#ifdef HAR_UART_CPU
         "CPU"
#else
         "Edge TPU"
#endif
  );
  printf("Model: %s\r\n", kModelPath);
  LedSet(Led::kStatus, true);
  EnableCycleCounter();

  std::vector<uint8_t> model;
  if (!LfsReadFile(kModelPath, &model)) {
    printf("ERROR failed_to_load_model path=%s\r\n", kModelPath);
    return;
  }

#ifndef HAR_UART_CPU
  auto tpu_context = EdgeTpuManager::GetSingleton()->OpenDevice();
  if (!tpu_context) {
    printf("ERROR failed_to_open_edgetpu\r\n");
    return;
  }
#endif

  tflite::MicroErrorReporter error_reporter;
#ifdef HAR_UART_CPU
  tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddAveragePool2D();
  resolver.AddConv2D();
  resolver.AddFullyConnected();
  resolver.AddMaxPool2D();
  resolver.AddQuantize();
#else
  tflite::MicroMutableOpResolver<1> resolver;
  resolver.AddCustom(kCustomOp, RegisterCustomOp());
#endif

  tflite::MicroInterpreter interpreter(tflite::GetModel(model.data()), resolver,
                                       tensor_arena, kTensorArenaSize,
                                       &error_reporter);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("ERROR allocate_tensors_failed\r\n");
    return;
  }

  auto* input = interpreter.input_tensor(0);
  auto* output = interpreter.output_tensor(0);
  if (input->type != kTfLiteInt8 && input->type != kTfLiteUInt8) {
    printf("ERROR expected_8bit_input got_type=%d\r\n", input->type);
    return;
  }
  if (output->type != kTfLiteInt8 && output->type != kTfLiteUInt8) {
    printf("ERROR expected_8bit_output got_type=%d\r\n", output->type);
    return;
  }
  if (output->bytes < kNumClasses) {
    printf("ERROR output_too_small bytes=%u\r\n",
           static_cast<unsigned>(output->bytes));
    return;
  }

  printf("READY input_bytes=%u output_bytes=%u input_scale=%f input_zero=%d "
         "output_scale=%f output_zero=%d\r\n",
         static_cast<unsigned>(input->bytes),
         static_cast<unsigned>(output->bytes), input->params.scale,
         static_cast<int>(input->params.zero_point), output->params.scale,
         static_cast<int>(output->params.zero_point));

  auto* input_data = input->data.raw;
  TickType_t last_wait_print = xTaskGetTickCount();
  while (true) {
    const auto now = xTaskGetTickCount();
    if (now - last_wait_print > pdMS_TO_TICKS(1000)) {
      printf("WAIT avail=%u\r\n",
             static_cast<unsigned>(ConsoleM7::GetSingleton()->available()));
      last_wait_print = now;
    }

    char command = 0;
    if (ConsoleM7::GetSingleton()->Read(&command, 1) != 1) {
      taskYIELD();
      continue;
    }
    if (command == 'S') {
      Trace("GOT_CMD_S\r\n");
      std::vector<uint8_t> sample;
      // Per-stage on-chip profiling: Capture -> Preprocess -> Invoke -> Decode.
      // Each stage records DWT cycles and TimerMicros at its boundary.
      const uint32_t c0 = CpuCycles();
      const uint64_t u0 = TimerMicros();
      // --- Capture: read the packaged input window from LittleFS (stands in
      //     for the accelerometer read on a live device). ---
      if (!LfsReadFile(kSamplePath, &sample)) {
        Trace("ERROR failed_to_load_sample path=%s\r\n", kSamplePath);
        continue;
      }
      const uint32_t c1 = CpuCycles();
      const uint64_t u1 = TimerMicros();
      if (sample.size() != input->bytes) {
        printf("ERROR sample_size_mismatch got=%u need=%u\r\n",
               static_cast<unsigned>(sample.size()),
               static_cast<unsigned>(input->bytes));
        continue;
      }
      // --- Preprocess: copy the already-int8-quantized window into the input
      //     tensor (HAR needs no float scaling on-device). ---
      std::memcpy(input_data, sample.data(), input->bytes);
      const uint32_t c2 = CpuCycles();
      const uint64_t u2 = TimerMicros();
      // --- Invoke: run the whole CNN as one op on the Edge TPU. ---
      if (interpreter.Invoke() != kTfLiteOk) {
        printf("ERROR invoke_failed\r\n");
        continue;
      }
      const uint32_t c3 = CpuCycles();
      const uint64_t u3 = TimerMicros();
      // --- Decode: argmax over the output logits (trivial for HAR). ---
      const int pred = (output->type == kTfLiteInt8)
          ? Argmax(tflite::GetTensorData<int8_t>(output), kNumClasses)
          : Argmax(tflite::GetTensorData<uint8_t>(output), kNumClasses);
      const uint32_t c4 = CpuCycles();
      const uint64_t u4 = TimerMicros();
      (void)pred;
      PrintResult(output, u2, u3);  // RESULT line (us = Invoke time)
      printf("PROFILE capture_cyc=%lu capture_us=%lu pre_cyc=%lu pre_us=%lu "
             "invoke_cyc=%lu invoke_us=%lu decode_cyc=%lu decode_us=%lu "
             "total_cyc=%lu total_us=%lu\r\n",
             static_cast<unsigned long>(c1 - c0), static_cast<unsigned long>(u1 - u0),
             static_cast<unsigned long>(c2 - c1), static_cast<unsigned long>(u2 - u1),
             static_cast<unsigned long>(c3 - c2), static_cast<unsigned long>(u3 - u2),
             static_cast<unsigned long>(c4 - c3), static_cast<unsigned long>(u4 - u3),
             static_cast<unsigned long>(c4 - c0), static_cast<unsigned long>(u4 - u0));
      continue;
    }

    if (command != 'I') {
      printf("ERR unknown_command=%d\r\n", static_cast<int>(command));
      continue;
    }
    printf("GOT_CMD input_bytes=%u\r\n", static_cast<unsigned>(input->bytes));

    ReadExact(input_data, input->bytes);
    printf("GOT_INPUT\r\n");

    InvokeAndPrint(&interpreter, output);
  }
}

}  // namespace
}  // namespace coralmicro

extern "C" void app_main(void* param) {
  (void)param;
  coralmicro::Main();
  vTaskSuspend(nullptr);
  while (true) {
    taskYIELD();
  }
}
