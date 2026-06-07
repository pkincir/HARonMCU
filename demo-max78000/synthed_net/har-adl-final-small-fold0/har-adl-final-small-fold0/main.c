/*******************************************************************************
* UART-driven HAR Tiny demo for MAX78000.
*
* This file is intended to replace the generated one-shot KAT main.c in the
* ai8xize project. It keeps the generated cnn.c/cnn.h/weights.h unchanged, but
* receives ADL samples over the console UART instead of using sampledata.h.
*******************************************************************************/

#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include "mxc.h"
#include "cnn.h"

#define CON_BAUD 115200
#define SAMPLE_BYTES 900
#define CHANNEL_WORDS 75
#define PROFILE_TIMER MXC_TMR1

volatile uint32_t cnn_time; // Stopwatch

static uint32_t sample_words[SAMPLE_BYTES / 4];
static int32_t ml_data[CNN_NUM_OUTPUTS];
static q15_t ml_softmax[CNN_NUM_OUTPUTS];
static uint32_t load_time_us;
static uint32_t unload_time_us;
static uint32_t softmax_time_us;

#if CNN_NUM_OUTPUTS == 3
static const char *classes[CNN_NUM_OUTPUTS] = {
  "squatting",
  "standing",
  "walking",
};
#elif CNN_NUM_OUTPUTS == 5
static const char *classes[CNN_NUM_OUTPUTS] = {
  "climb_stairs",
  "drink_glass",
  "getup_bed",
  "pour_water",
  "walk",
};
#elif CNN_NUM_OUTPUTS == 18
static const char *classes[CNN_NUM_OUTPUTS] = {
  "catch",
  "chips",
  "clapping",
  "dribbling",
  "drinking",
  "folding",
  "jogging",
  "kicking",
  "pasta",
  "sandwich",
  "sitting",
  "soup",
  "stairs",
  "standing",
  "teeth",
  "typing",
  "walking",
  "writing",
};
#else
static const char *classes[CNN_NUM_OUTPUTS] = {
  "class_0",
};
#endif

void fail(void)
{
  printf("\n*** FAIL ***\n\n");
  while (1);
}

static void timing_init(void)
{
}

static uint32_t timing_now(void)
{
  MXC_TMR_SW_Start(PROFILE_TIMER);
  return 0;
}

static uint32_t timing_elapsed_us(uint32_t start)
{
  (void)start;
  return MXC_TMR_SW_Stop(PROFILE_TIMER);
}

static int console_uart_init(uint32_t baud)
{
  mxc_uart_regs_t *uart = MXC_UART_GET_UART(CONSOLE_UART);
  int err;

  NVIC_ClearPendingIRQ(MXC_UART_GET_IRQ(CONSOLE_UART));
  NVIC_DisableIRQ(MXC_UART_GET_IRQ(CONSOLE_UART));
  NVIC_SetPriority(MXC_UART_GET_IRQ(CONSOLE_UART), 1);
  NVIC_EnableIRQ(MXC_UART_GET_IRQ(CONSOLE_UART));

  err = MXC_UART_Init(uart, baud, MXC_UART_IBRO_CLK);
  if (err != E_NO_ERROR) {
    return err;
  }

  MXC_UART_ClearRXFIFO(uart);
  return 0;
}

static uint8_t uart_read_byte(void)
{
  int ch;

  do {
    ch = MXC_UART_ReadCharacter(MXC_UART_GET_UART(CONSOLE_UART));
  } while (ch < 0);

  return (uint8_t)ch;
}

static void wait_for_magic(void)
{
  static const uint8_t magic[] = { 'A', 'D', 'L', '1' };
  unsigned int matched = 0;

  while (matched < sizeof(magic)) {
    uint8_t ch = uart_read_byte();
    if (ch == magic[matched]) {
      matched++;
    } else {
      matched = (ch == magic[0]) ? 1 : 0;
    }
  }
}

static void receive_sample(void)
{
  uint8_t *sample_bytes = (uint8_t *)sample_words;

  wait_for_magic();
  for (int i = 0; i < SAMPLE_BYTES; i++) {
    sample_bytes[i] = uart_read_byte();
  }
}

static void load_input_from_buffer(void)
{
  // The generated YAML maps the three ADL channels to these CNN SRAM banks.
  memcpy32((uint32_t *)0x50400000, &sample_words[0], CHANNEL_WORDS);
  memcpy32((uint32_t *)0x50800000, &sample_words[CHANNEL_WORDS], CHANNEL_WORDS);
  memcpy32((uint32_t *)0x50c00000, &sample_words[2 * CHANNEL_WORDS], CHANNEL_WORDS);
}

static void unload_layer(void)
{
  cnn_unload((uint32_t *)ml_data);
}

static void softmax_layer(void)
{
  softmax_q17p14_q15((const q31_t *)ml_data, CNN_NUM_OUTPUTS, ml_softmax);
}

static int argmax_logits(void)
{
  int best = 0;

  for (int i = 1; i < CNN_NUM_OUTPUTS; i++) {
    if (ml_data[i] > ml_data[best]) {
      best = i;
    }
  }

  return best;
}

static void print_result(unsigned int sample_count)
{
  int pred = argmax_logits();
  const char *label = classes[pred] == NULL ? "unknown" : classes[pred];

  printf("RESULT sample=%u time_us=%u load_us=%u unload_us=%u softmax_us=%u post_rx_us=%u pred=%d label=%s logits=",
         sample_count, cnn_time, load_time_us, unload_time_us, softmax_time_us,
         load_time_us + cnn_time + unload_time_us + softmax_time_us, pred, label);
  for (int i = 0; i < CNN_NUM_OUTPUTS; i++) {
    printf("%s%d", i == 0 ? "" : ",", ml_data[i]);
  }

  printf(" probs_x10pct=");
  for (int i = 0; i < CNN_NUM_OUTPUTS; i++) {
    int prob_x10 = (1000 * ml_softmax[i] + 0x4000) >> 15;
    printf("%s%d", i == 0 ? "" : ",", prob_x10);
  }
  printf("\n");
}

int main(void)
{
  unsigned int sample_count = 0;

  MXC_ICC_Enable(MXC_ICC0); // Enable cache

  // Switch to 100 MHz clock
  MXC_SYS_Clock_Select(MXC_SYS_CLOCK_IPO);
  SystemCoreClockUpdate();
  timing_init();

  if (console_uart_init(CON_BAUD) != E_NO_ERROR) {
    fail();
  }
  printf("\n*** HAR Tiny UART Demo ***\n");
  printf("Protocol: send ASCII magic ADL1 followed by %d raw int8 bytes in CHW order.\n",
         SAMPLE_BYTES);

  // DO NOT DELETE THIS LINE:
  MXC_Delay(SEC(2)); // Let debugger interrupt if needed

  // CNN clock: APB (50 MHz) div 1
  cnn_enable(MXC_S_GCR_PCLKDIV_CNNCLKSEL_PCLK, MXC_S_GCR_PCLKDIV_CNNCLKDIV_DIV1);
  cnn_init();
  cnn_load_weights();
  cnn_load_bias();
  cnn_configure();

  while (1) {
    printf("READY ADL1 BYTES %d\n", SAMPLE_BYTES);
    receive_sample();

    sample_count++;
    uint32_t started = timing_now();
    load_input_from_buffer();
    load_time_us = timing_elapsed_us(started);
    cnn_start();

    while (cnn_time == 0) {
      MXC_LP_EnterSleepMode();
    }

    started = timing_now();
    unload_layer();
    unload_time_us = timing_elapsed_us(started);

    started = timing_now();
    softmax_layer();
    softmax_time_us = timing_elapsed_us(started);

    print_result(sample_count);
  }
}
