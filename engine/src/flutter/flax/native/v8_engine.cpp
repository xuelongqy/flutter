#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "engine.h"
#include "flax_v8.h"
unsigned flaxV8JitEventCount();
namespace flax {
std::unique_ptr<V8Session> createEngineRuntime(size_t*) {
  auto previous = flaxV8JitEventCount();
  auto runtime = V8Session::create();
  if (std::getenv("FLAX_VERIFY_V8_JIT")) {
    V8Scope scope(runtime.get());
    try {
#ifndef V8_JITLESS
      evaluate(*runtime,
               "function flaxJitProbe(x) { return x + 1; "
               "}%PrepareFunctionForOptimization(flaxJitProbe);flaxJitProbe(1);"
               "flaxJitProbe(2);%OptimizeFunctionOnNextCall(flaxJitProbe);"
               "flaxJitProbe(3);",
               "flax:jit-verification");
      if (flaxV8JitEventCount() == previous)
        throw std::runtime_error(
            "V8 did not generate machine code for the JIT probe");
#else
      evaluate(*runtime,
               "function flaxJitProbe(x) { return x + 1; }for (let i = 0; i < "
               "10000; i++) flaxJitProbe(i);",
               "flax:jitless-verification");
      if (flaxV8JitEventCount() != previous)
        throw std::runtime_error("iOS V8 unexpectedly generated machine code");
      std::puts(
          "FLAX_V8_JITLESS: probe executed without generated machine code");
#endif
    } catch (const V8PendingException&) {
      throw scope.error();
    }
  }
  return runtime;
}
}  // namespace flax
extern "C" const void* flax_v8_get_api(uint32_t version) {
  return version == FLAX_ABI_VERSION ? flax::runtimeApi() : nullptr;
}

extern "C" __attribute__((visibility("default"))) const FlaxApi*
flax_engine_get_api(uint32_t version) {
  return version == FLAX_ABI_VERSION ? flax::runtimeApi() : nullptr;
}
