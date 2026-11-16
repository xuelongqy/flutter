#ifndef FLAX_WEBGPU_NATIVE_H_
#define FLAX_WEBGPU_NATIVE_H_

#include <stddef.h>
#include <stdint.h>

#include "webgpu_begin_pass.h"

#ifdef __cplusplus
extern "C" {
#endif

// Private ABI between the maintained V8 engine and the optional Dawn library.
// The engine resolves this getter once. Applications cannot select operations,
// supply signatures, or construct byte views through the bridge.
#define FLAX_WEBGPU_NATIVE_VERSION 1u

typedef enum FlaxWebGpuType {
  kFlaxWebGpuVoid,
  kFlaxWebGpuPointer,
  kFlaxWebGpuU32,
  kFlaxWebGpuI32,
  kFlaxWebGpuU64,
  kFlaxWebGpuI64,
  kFlaxWebGpuF32,
  kFlaxWebGpuF64,
  kFlaxWebGpuCString,
  kFlaxWebGpuString,
} FlaxWebGpuType;

typedef struct FlaxWebGpuStringView {
  const char* data;
  size_t length;
} FlaxWebGpuStringView;

typedef union FlaxWebGpuValue {
  void* pointer;
  uint64_t u64;
  int64_t i64;
  double number;
  const char* cstring;
  FlaxWebGpuStringView string;
} FlaxWebGpuValue;

typedef struct FlaxWebGpuOperation {
  const char* name;
  FlaxWebGpuType result;
  size_t argument_count;
  const FlaxWebGpuType* arguments;
  FlaxWebGpuValue (*invoke)(const FlaxWebGpuValue*);
} FlaxWebGpuOperation;

typedef struct FlaxWebGpuNativeApi {
  uint32_t version;
  uint32_t size;
  const FlaxWebGpuOperation* operations;
  size_t operation_count;
  void (*signal)(void* context, void (*wake)(void*), void* userdata);
  void* (*mapped_data)(void* mapping);
  const void* (*encoded_image_bytes)(const void* image, size_t* length);
  void* (*begin_pass)(const FlaxBeginPass*);
  uint32_t (*query_begin_pass)(uint32_t version,
                              uint32_t packet_size,
                              uint32_t color_size,
                              uint32_t depth_size);
  // The engine supplies its detached-runtime ownership mode.
  void* (*create_context)(uint32_t owner_may_migrate);
} FlaxWebGpuNativeApi;

const FlaxWebGpuNativeApi* flax_webgpu_get_native_api(uint32_t version);

#ifdef __cplusplus
}
#endif

#endif  // FLAX_WEBGPU_NATIVE_H_
