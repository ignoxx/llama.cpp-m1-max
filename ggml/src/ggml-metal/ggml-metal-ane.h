// Apple Neural Engine (ANE) programs for the Metal backend, through the private AppleNeuralEngine framework
// (_ANEInMemoryModel). A program is a fixed-shape set of token-major linear projections:
//   y_j[T, N_j] = x_{in_j}[T, K_{in_j}] * W_j^T     (fp16 in, fp16 out, ANE accumulation)
// Inputs and outputs live in IOSurfaces that are also exposed as MTLBuffers, so the GPU stages inputs and reads
// outputs without copies. A process can keep at most ~119 programs loaded (M1 Max, macOS 27).
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_METAL_ANE_MAX_IN  3
#define GGML_METAL_ANE_MAX_OUT 8

typedef struct ggml_metal_ane_prog * ggml_metal_ane_prog_t;

// true when the framework and classes are available (loads them on first call)
bool ggml_metal_ane_available(void);

// compile + load a program; w[j] is the fp16 weight [n_out[j], k[in_idx[j]]] row-major (copied)
// returns NULL on failure (logged)
ggml_metal_ane_prog_t ggml_metal_ane_prog_init(
        void * mtl_device, int n_tok,
        int n_in,  const int * k,
        int n_out, const int * n, const int * in_idx, const uint16_t * const * w);

void ggml_metal_ane_prog_free(ggml_metal_ane_prog_t prog);

// MTLBuffer (id<MTLBuffer>, as void *) over input i / output j: [n_tok, k_i] / [n_tok, n_j] fp16 row-major
void * ggml_metal_ane_prog_in_buf (ggml_metal_ane_prog_t prog, int i);
void * ggml_metal_ane_prog_out_buf(ggml_metal_ane_prog_t prog, int j);

// CPU pointers of the same memory (for tests)
uint16_t * ggml_metal_ane_prog_in_ptr (ggml_metal_ane_prog_t prog, int i);
uint16_t * ggml_metal_ane_prog_out_ptr(ggml_metal_ane_prog_t prog, int j);

// run the program synchronously on the ANE; false on failure
bool ggml_metal_ane_prog_eval(ggml_metal_ane_prog_t prog);

// number of programs currently loaded in this process
int ggml_metal_ane_n_loaded(void);

// MTLSharedEvent (as void *, retained) used to order ANE work within a Metal command stream
void * ggml_metal_ane_event_new(void * mtl_device);
void   ggml_metal_ane_event_free(void * event);

// at value on the command buffer timeline the GPU signals the event; a listener then runs the program on the ANE
// and signals value + 1. A watchdog signals value + 1 after timeout_ms if the ANE has not, so the GPU never waits
// forever (the outputs are then garbage and ggml_metal_ane_failed() reports it)
// next (may be NULL): the program expected next; it is run once on stale inputs right after prog, while the ANE would
// idle, because a program's first run after other ANE work is 2-3x slower than an immediate repeat (M1 Max)
void ggml_metal_ane_encode_run (void * cmd_buf, void * event, uint64_t value, ggml_metal_ane_prog_t prog, ggml_metal_ane_prog_t next, int timeout_ms);
// the GPU waits here until the program started at value has finished
void ggml_metal_ane_encode_wait(void * cmd_buf, void * event, uint64_t value);

// keep the ANE clocks up for the next ~50 ms (call when ANE work is about to come; GGML_ANE_NO_WARM disables)
void ggml_metal_ane_warm(void);

// true when an ANE run failed or timed out since the last call (clears the flag)
bool ggml_metal_ane_failed(void);

#ifdef __cplusplus
}
#endif
