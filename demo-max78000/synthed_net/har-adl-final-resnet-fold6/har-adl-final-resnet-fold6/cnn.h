/**************************************************************************************************
* Copyright (C) 2019-2021 Maxim Integrated Products, Inc. All Rights Reserved.
*
* Maxim Integrated Products, Inc. Default Copyright Notice:
* https://www.maximintegrated.com/en/aboutus/legal/copyrights.html
**************************************************************************************************/

/*
 * This header file was automatically @generated for the har-adl-final-resnet-fold6 network from a template.
 * Please do not edit; instead, edit the template and regenerate.
 */

#ifndef __CNN_H__
#define __CNN_H__

#include <stdint.h>
typedef int32_t q31_t;
typedef int16_t q15_t;

/* Return codes */
#define CNN_FAIL 0
#define CNN_OK 1

/*
  SUMMARY OF OPS
  Hardware: 8,555,456 ops (8,451,008 macc; 82,944 comp; 21,504 add; 0 mul; 0 bitwise)
    Layer 0 (stem_Conv_16): 153,600 ops (144,000 macc; 9,600 comp; 0 add; 0 mul; 0 bitwise)
    Layer 1 (res1_a): 0 ops (0 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 2 (res1.conv1_Conv_15): 931,200 ops (921,600 macc; 9,600 comp; 0 add; 0 mul; 0 bitwise)
    Layer 3 (res1.conv2_Conv_15): 921,600 ops (921,600 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 4 (res1.add): 9,600 ops (0 macc; 0 comp; 9,600 add; 0 mul; 0 bitwise)
    Layer 5 (res1.relu_Conv_1): 316,800 ops (307,200 macc; 9,600 comp; 0 add; 0 mul; 0 bitwise)
    Layer 6 (conv2_Conv_15): 940,800 ops (921,600 macc; 19,200 comp; 0 add; 0 mul; 0 bitwise)
    Layer 7 (res2_a): 0 ops (0 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 8 (res2.conv1_Conv_15): 1,852,800 ops (1,843,200 macc; 9,600 comp; 0 add; 0 mul; 0 bitwise)
    Layer 9 (res2.conv2_Conv_15): 1,843,200 ops (1,843,200 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 10 (res2.add): 9,600 ops (0 macc; 0 comp; 9,600 add; 0 mul; 0 bitwise)
    Layer 11 (res2.relu_Conv_1): 624,000 ops (614,400 macc; 9,600 comp; 0 add; 0 mul; 0 bitwise)
    Layer 12 (pool2.pool): 9,600 ops (0 macc; 9,600 comp; 0 add; 0 mul; 0 bitwise)
    Layer 13 (res3_a): 0 ops (0 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 14 (res3.conv1_Conv_15): 370,560 ops (368,640 macc; 1,920 comp; 0 add; 0 mul; 0 bitwise)
    Layer 15 (res3.conv2_Conv_15): 368,640 ops (368,640 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 16 (res3.add): 1,920 ops (0 macc; 0 comp; 1,920 add; 0 mul; 0 bitwise)
    Layer 17 (res3.relu_Conv_1): 124,800 ops (122,880 macc; 1,920 comp; 0 add; 0 mul; 0 bitwise)
    Layer 18 (conv4_Conv_15): 76,032 ops (73,728 macc; 2,304 comp; 0 add; 0 mul; 0 bitwise)
    Layer 19 (gap_pool): 384 ops (0 macc; 0 comp; 384 add; 0 mul; 0 bitwise)
    Layer 20 (fc_Gemm_11): 320 ops (320 macc; 0 comp; 0 add; 0 mul; 0 bitwise)

  RESOURCE USAGE
  Weight memory: 79,648 bytes out of 442,368 bytes total (18.0%)
  Bias memory:   485 bytes out of 2,048 bytes total (23.7%)
*/

/* Number of outputs for this network */
#define CNN_NUM_OUTPUTS 5

/* Use this timer to time the inference */
#define CNN_INFERENCE_TIMER MXC_TMR0

/* Port pin actions used to signal that processing is active */

#define CNN_START LED_On(1)
#define CNN_COMPLETE LED_Off(1)
#define SYS_START LED_On(0)
#define SYS_COMPLETE LED_Off(0)

/* Run software SoftMax on unloaded data */
void softmax_q17p14_q15(const q31_t * vec_in, const uint16_t dim_vec, q15_t * p_out);
/* Shift the input, then calculate SoftMax */
void softmax_shift_q17p14_q15(q31_t * vec_in, const uint16_t dim_vec, uint8_t in_shift, q15_t * p_out);

/* Stopwatch - holds the runtime when accelerator finishes */
extern volatile uint32_t cnn_time;

/* Custom memcopy routines used for weights and data */
void memcpy32(uint32_t *dst, const uint32_t *src, int n);
void memcpy32_const(uint32_t *dst, int n);

/* Enable clocks and power to accelerator, enable interrupt */
int cnn_enable(uint32_t clock_source, uint32_t clock_divider);

/* Disable clocks and power to accelerator */
int cnn_disable(void);

/* Perform minimum accelerator initialization so it can be configured */
int cnn_init(void);

/* Configure accelerator for the given network */
int cnn_configure(void);

/* Load accelerator weights */
int cnn_load_weights(void);

/* Verify accelerator weights (debug only) */
int cnn_verify_weights(void);

/* Load accelerator bias values (if needed) */
int cnn_load_bias(void);

/* Start accelerator processing */
int cnn_start(void);

/* Force stop accelerator */
int cnn_stop(void);

/* Continue accelerator after stop */
int cnn_continue(void);

/* Unload results from accelerator */
int cnn_unload(uint32_t *out_buf);

/* Turn on the boost circuit */
int cnn_boost_enable(mxc_gpio_regs_t *port, uint32_t pin);

/* Turn off the boost circuit */
int cnn_boost_disable(mxc_gpio_regs_t *port, uint32_t pin);

#endif // __CNN_H__
