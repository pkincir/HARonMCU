# Copyright 2026
# TinyStudent zero-padded to 64ch (numerically identical) so the compiled
# program clears the Coral Micro TPU's ~30-35KiB minimum-size threshold.

add_executable_m7(har_uart_tiny_pad64_adl_kd
    ../har_uart/har_uart.cc
    DATA
    ${PROJECT_SOURCE_DIR}/models/har_tiny_pad64_adl_kd_fold0_edgetpu.tflite
    ${PROJECT_SOURCE_DIR}/models/har_tiny_scratch_fold0_sample0_int8.bin
)

target_compile_definitions(har_uart_tiny_pad64_adl_kd
    PRIVATE
    HAR_MODEL_PATH="/models/har_tiny_pad64_adl_kd_fold0_edgetpu.tflite"
)

target_link_libraries(har_uart_tiny_pad64_adl_kd
    libs_base-m7_freertos
)
