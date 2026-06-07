# Copyright 2026 - WISDM (18-class) KD student on Edge TPU
add_executable_m7(har_uart_tiny_pad64_wisdm_kd
    ../har_uart/har_uart.cc
    DATA
    ${PROJECT_SOURCE_DIR}/models/har_tiny_pad64_wisdm_kd_fold0_edgetpu.tflite
    ${PROJECT_SOURCE_DIR}/models/har_tiny_pad64_wisdm_sample0_int8.bin
)
target_compile_definitions(har_uart_tiny_pad64_wisdm_kd PRIVATE
    HAR_MODEL_PATH="/models/har_tiny_pad64_wisdm_kd_fold0_edgetpu.tflite"
    HAR_SAMPLE_PATH="/models/har_tiny_pad64_wisdm_sample0_int8.bin"
    HAR_NUM_CLASSES=18
)
target_link_libraries(har_uart_tiny_pad64_wisdm_kd libs_base-m7_freertos)
