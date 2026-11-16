#ifndef FLAX_WEBGPU_BEGIN_PASS_H
#define FLAX_WEBGPU_BEGIN_PASS_H
#include <stddef.h>
#include <stdint.h>
// Private synchronous ABI. Keep the engine copy byte-identical; negotiate sizes.
#define FLAX_BEGIN_PASS_VERSION 1u
#define FLAX_BEGIN_PASS_MAX_COLORS 8u
enum FlaxBeginPassOp { FLAX_BEGIN_UNDEFINED, FLAX_BEGIN_LOAD_OR_STORE, FLAX_BEGIN_CLEAR_OR_DISCARD };
typedef struct FlaxBeginPassColor {
  void *view, *resolveTarget;
  double clearValue[4];
  uint32_t loadOp, storeOp, hasClearValue;
} FlaxBeginPassColor;
typedef struct FlaxBeginPassDepth {
  void *view;
  float depthClearValue;
  uint32_t hasDepthClearValue, depthLoadOp, depthStoreOp, depthReadOnly;
  uint32_t stencilClearValue, stencilLoadOp, stencilStoreOp, stencilReadOnly;
} FlaxBeginPassDepth;
typedef struct FlaxBeginPass {
  uint32_t version, size;
  void *encoder;
  const char *label;
  size_t labelLength, colorCount;
  const FlaxBeginPassColor *colors;
  const FlaxBeginPassDepth *depth;
} FlaxBeginPass;
#ifdef __cplusplus
extern "C" {
#endif
uint32_t flax_webgpu_begin_pass_query_v1(uint32_t version, uint32_t packetSize,
                                      uint32_t colorSize, uint32_t depthSize);
void *flax_webgpu_begin_pass_v1(const FlaxBeginPass *packet);
#ifdef __cplusplus
}
#endif
#endif
