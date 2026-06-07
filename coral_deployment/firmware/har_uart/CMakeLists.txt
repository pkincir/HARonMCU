# Copyright 2026

add_executable_m7(har_uart
    har_uart.cc
    DATA
    ${PROJECT_SOURCE_DIR}/models/har_small_scratch_fold0_edgetpu.tflite
    ${PROJECT_SOURCE_DIR}/models/har_tiny_scratch_fold0_sample0_int8.bin
)

target_link_libraries(har_uart
    libs_base-m7_freertos
)
