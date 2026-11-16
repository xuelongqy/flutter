#ifndef FLUTTER_FLAX_NATIVE_SRC_ENGINE_H_
#define FLUTTER_FLAX_NATIVE_SRC_ENGINE_H_

#include <cppgc/persistent.h>
#include <dart_api.h>

#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "flax/runtime.h"
#include "v8/v8_core.h"

namespace flax {
class JointHeap;
struct JointCell;
struct FlaxModules;
struct HostFunction;
struct NativeState;
struct RuntimeWakeup {
  std::atomic<int64_t> port{0};
  std::atomic<bool> pending{false};
  void notify();
};

// One concrete Context and explicit microtask queue. UI sessions share
// JointHeap; detached Workers and FFI callback contexts own an independent
// isolate.
struct V8Session {
  static std::unique_ptr<V8Session> create(bool detached = false);
  ~V8Session();
  v8::Isolate* isolate = nullptr;
  std::shared_ptr<JointHeap> heap;
  cppgc::Persistent<v8::MicrotaskQueue> microtasks;
  v8::Global<v8::Context> context;
  std::shared_ptr<FlaxModules> modules;
  std::shared_ptr<RuntimeWakeup> wakeup;
  v8rt::IsolateData* isolateData = nullptr;
  std::list<HostFunction*> hostFunctions;
  std::list<NativeState*> nativeStates;
  HostFunction* collectedHostFunctions = nullptr;
  NativeState* collectedNativeStates = nullptr;
  void releaseCollectedMetadata();
  std::unique_ptr<v8rt::UnhandledPromiseRejection> last_unhandled_promise;
  struct WorkerRejection {
    v8::Global<v8::Promise> promise;
    v8::Global<v8::Value> reason;
    bool handled;
  };
  bool worker_rejection_tracking = false;
  std::atomic<bool> worker_termination_requested{false};
  bool formattingError = false;
  std::vector<WorkerRejection> worker_rejections;
  v8::Local<v8::Context> getContextLocal() const {
    return context.Get(isolate);
  }
  static V8Session* fromContext(v8::Local<v8::Context>) noexcept;
  static void PromiseRejectCallback(v8::PromiseRejectMessage);
  void SetUnhandledPromise(v8::Local<v8::Promise>, v8::Local<v8::Message>,
                           v8::Local<v8::Value>);
  void RemoveUnhandledPromise(v8::Local<v8::Promise>);
};

struct V8PendingException {};
struct V8Error : std::runtime_error {
  std::string message, stack;
  V8Error(std::string message, std::string stack = {})
      : std::runtime_error(stack.empty() ? message : message + "\n\n" + stack),
        message(std::move(message)),
        stack(std::move(stack)) {}
};
V8Error captureError(v8::TryCatch&);
struct V8Scope {
  struct ForegroundGCReservation {
    explicit ForegroundGCReservation(const V8Session*);
    ~ForegroundGCReservation();
    void Release();
    JointHeap* heap;
  } foreground_gc;
  v8::Locker locker;
  v8::Isolate::Scope isolate_scope;
  v8::HandleScope handle_scope;
  v8::Context::Scope context_scope;
  v8::TryCatch errors;
  JointHeap* heap;
  V8Session* session;
  explicit V8Scope(V8Session*);
  ~V8Scope();
  V8Error error();
  static thread_local unsigned depth;
  static thread_local v8::Isolate* foreground_pump_isolate;
};

template <class T>
v8::Local<T> local(v8::MaybeLocal<T> value) {
  v8::Local<T> result;
  if (!value.ToLocal(&result)) throw V8PendingException{};
  return result;
}
inline void check(v8::Maybe<bool> result) {
  if (result.IsNothing()) throw V8PendingException{};
  if (!result.FromJust()) throw V8Error("JavaScript operation failed");
}
using V8Value = v8::Local<v8::Value>;
using V8Info = v8::FunctionCallbackInfo<v8::Value>;
v8::Local<v8::String> str(V8Session&, const std::string&);
v8::Local<v8::String> str16(V8Session&, const char16_t*, size_t);
std::string utf8(V8Session&, V8Value);
std::u16string utf16(V8Session&, V8Value);
[[noreturn]] void throwError(V8Session&, const std::string&);
v8::Local<v8::Object> asObject(V8Session&, V8Value);
v8::Local<v8::Function> asFunction(V8Session&, V8Value);
v8::Local<v8::Array> asArray(V8Session&, V8Value);
v8::Local<v8::ArrayBuffer> asBuffer(V8Session&, V8Value);
V8Value get(V8Session&, v8::Local<v8::Object>, V8Value);
V8Value get(V8Session&, v8::Local<v8::Object>, const char*);
V8Value get(V8Session&, v8::Local<v8::Array>, uint32_t);
void set(V8Session&, v8::Local<v8::Object>, V8Value, V8Value);
void set(V8Session&, v8::Local<v8::Object>, const char*, V8Value);
void set(V8Session&, v8::Local<v8::Array>, uint32_t, V8Value);
V8Value call(V8Session&, v8::Local<v8::Function>, V8Value, const V8Value*,
             size_t);
V8Value evaluate(V8Session&, const std::string&, const std::string&);
struct PreparedScript {
  v8::Isolate* isolate;
  v8::Global<v8::UnboundScript> script;
  PreparedScript(v8::Isolate* isolate, v8::Local<v8::UnboundScript> script)
      : isolate(isolate), script(isolate, script) {}
  ~PreparedScript() {
    v8::Locker locker(isolate);
    v8::Isolate::Scope scope(isolate);
    script.Reset();
  }
};
std::shared_ptr<PreparedScript> prepare(V8Session&, const std::string&,
                                        const std::string&);
v8::Local<v8::Function> hostFunction(V8Session&, const std::string&, int,
                                     std::function<V8Value(const V8Info&)>);
void setNativeState(V8Session&, v8::Local<v8::Object>, std::shared_ptr<void>,
                    const void* type);
std::shared_ptr<void> getNativeState(V8Session&, v8::Local<v8::Object>,
                                     const void* type);

// BackingStore ownership survives detachment and transfers without retaining a
// JS object or entering V8 from its release thread.
struct Uint8View {
  std::shared_ptr<v8::BackingStore> storage;
  size_t offset = 0, length = 0;
};
Uint8View readUint8Array(V8Session&, v8::Local<v8::Object>);
Uint8View readFfiBytes(V8Session&, v8::Local<v8::Object>);
void protectMappedArrayBuffer(V8Session&, v8::Local<v8::Object>);
void detachMappedArrayBuffer(V8Session&, v8::Local<v8::Object>);
#if defined(FLAX_ENABLE_METAL_INTEROP)
struct WebGpuProvider;
std::shared_ptr<WebGpuProvider> loadWebGpu(V8Session&,
                                         const std::string&,
                                         bool detached);
v8::Local<v8::Object> webGpuCapability(const std::shared_ptr<WebGpuProvider>&);
void checkpointWebGpu(WebGpuProvider&);
void closeWebGpu(WebGpuProvider&);
#endif
void installWorkerBridge(V8Session&, int64_t);
void attachWorker(V8Session&, uint64_t, int64_t);
void interruptWorker(uint64_t);
uint64_t workerChannelCount();
void retireWorkerRuntime(V8Session&);
std::unique_ptr<V8Session> createDetachedRuntime();
std::unique_ptr<V8Session> createEngineRuntime(size_t*);
void setRuntimeWakeupPort(V8Session&, int64_t);
void installModuleController(V8Session&, v8::Local<v8::Object>,
                             v8::Local<v8::Object>);
JointCell* bindDartPeer(V8Session&, v8::Local<v8::Object>, Dart_Handle,
                        Dart_Handle, bool, void (*)(void*) = nullptr,
                        void* = nullptr);
void releaseDartPeer(V8Session&, JointCell*);
bool bindOwnedDartPeer(V8Session&, v8::Local<v8::Object>, Dart_Handle);
bool unlinkOwnedDartPeer(V8Session&, v8::Local<v8::Object>);
uint64_t jointCellCount(V8Session&);
void closeEngineRuntime(V8Session&);
void notifyEngineWork(V8Session&);
void shutdownJointHeap();
void notifyIdleJointHeap();
const FlaxApi* runtimeApi();
}  // namespace flax
#endif
