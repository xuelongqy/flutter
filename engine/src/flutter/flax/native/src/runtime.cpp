#if defined(FLAX_ENABLE_FFI)
struct FlaxRuntime;
bool flaxFfiExperimentInstalled(FlaxRuntime*);
void flaxFfiExperimentShutdown(FlaxRuntime*);
#endif
#include <dart_flax_api.h>

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "canvas_decoder.inc"
#include "engine.h"
#include "flax/engine_binding.h"
#include "flax/engine_execution.h"
#include "flax/engine_gc.h"
#include "flax/engine_images.h"
#include "flax/engine_modules.h"
#include "flax/engine_webgpu.h"
#include "flax/engine_workers.h"
#include "flutter/fml/build_config.h"
#include "flutter/lib/ui/ui_dart_state.h"
#include "joint_gc.h"
#include "third_party/tonic/scopes/dart_isolate_scope.h"
#include "value_id.h"

using flax::asArray;
using flax::asFunction;
using flax::asObject;
using flax::call;
using flax::get;
using flax::local;
using flax::set;
using flax::str;
using flax::str16;
using flax::V8Info;
using flax::V8Value;
struct BoundValue;
struct FlaxStartup;
void cancelStartup(FlaxRuntime*);
void sharePreparedHeap();

struct ProxyMember {
  v8::Global<v8::String> name;
  uint32_t kind;
  size_t minimum, maximum;
  v8::Global<v8::Value> base;
  bool fallback;
};

struct FlaxRuntime {
  ~FlaxRuntime();
  Dart_Isolate owner = Dart_CurrentIsolate();
  std::recursive_mutex mutex;
  size_t depth = 0;
  bool disposing = false, cold = true, detached = false;
  int64_t wakeupPort = 0;
  std::unique_ptr<flax::V8Session> js;
#if defined(FLAX_ENABLE_METAL_INTEROP)
  std::shared_ptr<flax::WebGpuProvider> webgpu;
#endif
  v8::Global<v8::Function> byteView, arrayBufferConstructor, bigIntConstructor,
      bigIntText, bufferView, memberLookup;
  std::vector<std::unique_ptr<ProxyMember>> members;
  std::unordered_map<FlaxValueId, v8::Global<v8::Value>> values;
  std::unordered_map<FlaxValueId, BoundValue*> boundValues;
  std::shared_ptr<FlaxStartup> startup;
  std::shared_ptr<flax::PreparedScript> preparedEntry;
  std::string preparedSource, preparedUrl;
};

struct BoundValue {
  FlaxRuntime* runtime;
  FlaxValueId id;
  flax::JointCell* cell = nullptr;
  static void collected(void* data) {
    auto* bound = static_cast<BoundValue*>(data);
    bound->runtime->values.erase(bound->id);
    bound->runtime->boundValues.erase(bound->id);
    delete bound;
  }
};

namespace {
flax::ValueIdAllocator<FLAX_ENGINE_ID> nextValue;
std::mutex runtimesMutex;
std::unordered_map<Dart_Isolate, std::unordered_set<FlaxRuntime*>> runtimes;

struct BridgeError : std::runtime_error {
  int32_t code;
  BridgeError(int32_t code, const char* message)
      : std::runtime_error(message), code(code) {}
};

void clearError(FlaxError* error) noexcept {
  if (!error) return;
  std::free(error->message);
  std::free(error->stack);
  *error = {};
}

uint8_t* copyBytes(const uint8_t* data, size_t length) noexcept {
  if (!length) return nullptr;
  if (!data) return nullptr;
  auto* result = static_cast<uint8_t*>(std::malloc(length));
  if (result) std::memcpy(result, data, length);
  return result;
}

void setError(FlaxError* error, int32_t code, const uint8_t* message,
              size_t messageLength, const uint8_t* stack,
              size_t stackLength) noexcept {
  if (!error) return;
  clearError(error);
  error->code = code;
  error->message = copyBytes(message, messageLength);
  error->message_length = error->message ? messageLength : 0;
  error->stack = copyBytes(stack, stackLength);
  error->stack_length = error->stack ? stackLength : 0;
}

int32_t fail(FlaxError* error, int32_t code, const std::string& message,
             const std::string& stack = {}) noexcept {
  setError(error, code, reinterpret_cast<const uint8_t*>(message.data()),
           message.size(), reinterpret_cast<const uint8_t*>(stack.data()),
           stack.size());
  return code;
}

template <typename Action>
int32_t protect(FlaxError* error, Action action) noexcept {
  clearError(error);
  try {
    action();
    return FLAX_OK;
  } catch (const flax::V8Error& e) {
    return fail(error, FLAX_JS_ERROR, e.message, e.stack);
  } catch (const BridgeError& e) {
    return fail(error, e.code, e.what());
  } catch (const std::exception& e) {
    return fail(error, FLAX_NATIVE_ERROR, e.what());
  } catch (...) {
    return fail(error, FLAX_NATIVE_ERROR, "Unknown native exception");
  }
}

struct Entry {
  FlaxRuntime& runtime;
  std::unique_lock<std::recursive_mutex> lock;
  std::unique_ptr<flax::V8Scope> scope;
  std::optional<v8::TryCatch> errors;
  explicit Entry(FlaxRuntime* runtime, bool allow_preparation = false)
      : runtime(*runtime), lock(runtime->mutex, std::try_to_lock) {
    if (!lock.owns_lock()) {
      throw BridgeError(FLAX_STATE_ERROR, "Concurrent runtime access");
    }
    if (runtime->disposing) {
      throw BridgeError(FLAX_STATE_ERROR, "Runtime is disposing");
    }
    if (runtime->owner != Dart_CurrentIsolate())
      throw BridgeError(FLAX_STATE_ERROR,
                        "Runtime belongs to another Dart isolate");
    if (!allow_preparation) {
      if (runtime->startup)
        throw BridgeError(FLAX_STATE_ERROR, "Runtime is preparing JavaScript");
      if (!runtime->detached) flax::JointHeap::CheckPreparation();
      runtime->cold = false;
    }
    // Preparation polling/cancellation must never wait on the worker's Locker.
    if (!allow_preparation) {
      auto* isolate = runtime->js->isolate;
      // Host callbacks already run in this Context. Reuse their HandleScope so
      // returned Local values remain valid until V8 consumes the ReturnValue.
      if (v8::Isolate::GetCurrent() != isolate || !isolate->InContext() ||
          isolate->GetCurrentContext() != runtime->js->getContextLocal())
        scope = std::make_unique<flax::V8Scope>(runtime->js.get());
      errors.emplace(isolate);
    }
    ++runtime->depth;
  }
  ~Entry() {
    if (errors && errors->HasCaught()) errors->ReThrow();
    if (--runtime.depth == 0) flax::notifyEngineWork(*runtime.js);
  }
};

template <typename Action>
int32_t enter(FlaxRuntime* runtime, FlaxError* error, Action action,
              bool allow_preparation = false) noexcept {
  return protect(error, [&] {
    if (!runtime) throw BridgeError(FLAX_STATE_ERROR, "Null runtime");
    Entry entry(runtime, allow_preparation);
    try {
      action();
    } catch (const flax::V8PendingException&) {
      if (entry.errors) throw flax::captureError(*entry.errors);
      throw flax::V8Error("JavaScript preparation failed");
    }
  });
}

std::string text(const uint8_t* data, size_t length) {
  if (!length) return {};
  if (!data) throw BridgeError(FLAX_ARGUMENT_ERROR, "Null string buffer");
  return {reinterpret_cast<const char*>(data), length};
}

V8Value value(FlaxRuntime* runtime, FlaxValueId id) {
  auto found = runtime->values.find(id);
  if (found == runtime->values.end())
    throw BridgeError(FLAX_STATE_ERROR,
                      "Released value or foreign runtime value");
  auto result = found->second.Get(runtime->js->isolate);
  if (result.IsEmpty())
    throw BridgeError(FLAX_STATE_ERROR, "JS peer has been collected");
  return result;
}
FlaxValueId keep(FlaxRuntime* runtime, V8Value value) {
  const auto id = nextValue.next();
  runtime->values.emplace(id,
                          v8::Global<v8::Value>(runtime->js->isolate, value));
  return id;
}
v8::Local<v8::Object> object(FlaxRuntime* runtime, FlaxValueId id) {
  auto result = value(runtime, id);
  if (!result->IsObject())
    throw BridgeError(FLAX_ARGUMENT_ERROR, "Expected an object");
  return result.As<v8::Object>();
}

const char16_t* utf16(const uint16_t* data, size_t length) {
  if (!length) return u"";
  if (!data) throw BridgeError(FLAX_ARGUMENT_ERROR, "Null UTF-16 buffer");
  return reinterpret_cast<const char16_t*>(data);
}

v8::Local<v8::String> propertyName(FlaxRuntime* runtime, const uint16_t* name,
                                   size_t length) {
  return str16(*runtime->js, utf16(name, length), length);
}
void clearRuntime(FlaxRuntime* runtime) {
  if (!runtime->js) return;
  {
    // Teardown releases persistent roots without pumping queued JS work.
    auto& js = *runtime->js;
    v8::Locker locker(js.isolate);
    v8::Isolate::Scope isolateScope(js.isolate);
    v8::HandleScope handles(js.isolate);
    v8::Context::Scope contextScope(js.getContextLocal());
    runtime->values.clear();
    runtime->preparedEntry.reset();
    runtime->byteView.Reset();
    runtime->arrayBufferConstructor.Reset();
    runtime->bigIntConstructor.Reset();
    runtime->bigIntText.Reset();
    runtime->bufferView.Reset();
    runtime->members.clear();
    runtime->memberLookup.Reset();
    flax::closeEngineRuntime(js);
#if defined(FLAX_ENABLE_METAL_INTEROP)
    if (runtime->webgpu) {
      flax::closeWebGpu(*runtime->webgpu);
      runtime->webgpu.reset();
    }
#endif
  }
  runtime->js.reset();
}

void initializeRuntime(FlaxRuntime* runtime) {
  runtime->js = runtime->detached ? flax::createDetachedRuntime()
                                  : flax::createEngineRuntime(&runtime->depth);
  auto& js = *runtime->js;
  flax::V8Scope scope(&js);
  try {
    if (runtime->wakeupPort)
      flax::setRuntimeWakeupPort(js, runtime->wakeupPort);
    auto arrayBuffer =
        asFunction(js, get(js, js.getContextLocal()->Global(), "ArrayBuffer"));
    auto bigInt =
        asFunction(js, get(js, js.getContextLocal()->Global(), "BigInt"));
    runtime->arrayBufferConstructor.Reset(js.isolate, arrayBuffer);
    runtime->bigIntConstructor.Reset(js.isolate, bigInt);
    runtime->bigIntText.Reset(
        js.isolate,
        asFunction(js, get(js, asObject(js, get(js, bigInt, "prototype")),
                           "toString")));
    runtime->bufferView.Reset(
        js.isolate, asFunction(js, flax::evaluate(js, R"JS((() => {
    const constructors = [null, Int8Array, Uint8Array, Uint8ClampedArray,
      Int16Array, Uint16Array, Int32Array, Uint32Array, BigInt64Array,
      BigUint64Array, Float32Array, Float64Array, DataView];
    const names = ['', 'Int8Array', 'Uint8Array', 'Uint8ClampedArray',
      'Int16Array', 'Uint16Array', 'Int32Array', 'Uint32Array', 'BigInt64Array',
      'BigUint64Array', 'Float32Array', 'Float64Array', 'DataView'];
    const widths = [1, 1, 1, 1, 2, 2, 4, 4, 8, 8, 4, 8, 1];
    const apply = Reflect.apply;
    const getter = (p, n) => Object.getOwnPropertyDescriptor(p, n).get;
    const typed = Object.getPrototypeOf(Uint8Array.prototype);
    const tag = getter(typed, Symbol.toStringTag);
    const tb = getter(typed, 'buffer'), to = getter(typed, 'byteOffset');
    const tl = getter(typed, 'byteLength');
    const db = getter(DataView.prototype, 'buffer');
    const dO = getter(DataView.prototype, 'byteOffset');
    const dl = getter(DataView.prototype, 'byteLength');
    const bl = getter(ArrayBuffer.prototype, 'byteLength');
    const Uint8 = Uint8Array;
    return (kind, value, offset, length) => {
      if (kind < 0 || kind >= constructors.length || kind % 1 !== 0)
        throw new TypeError('Unknown native buffer kind');
      if (offset === undefined) {
        let buffer;
        if (kind === 0) {
          buffer = value; offset = 0; length = apply(bl, value, []);
        } else if (kind === 12) {
          buffer = apply(db, value, []); offset = apply(dO, value, []);
          length = apply(dl, value, []);
        } else {
          if (apply(tag, value, []) !== names[kind])
            throw new TypeError('Expected an actual ' + names[kind]);
          buffer = apply(tb, value, []); offset = apply(to, value, []);
          length = apply(tl, value, []);
        }
        return new Uint8(buffer, offset, length);
      }
      if (kind === 0) {
        if (offset !== 0 || length !== apply(bl, value, []))
          throw new TypeError('Expected the complete ByteBuffer range');
        return value;
      }
      return new constructors[kind](value, offset, length / widths[kind]);
    };
  })())JS",
                                                  "flax:shared-buffers")));
    runtime->byteView.Reset(js.isolate,
                            asFunction(js, flax::evaluate(js, R"JS((() => {
    const getter = (p, n) => Object.getOwnPropertyDescriptor(p, n).get;
    const typed = Object.getPrototypeOf(Uint8Array.prototype);
    const tb = getter(typed, 'buffer'), to = getter(typed, 'byteOffset');
    const tl = getter(typed, 'byteLength');
    const db = getter(DataView.prototype, 'buffer');
    const dO = getter(DataView.prototype, 'byteOffset');
    const dl = getter(DataView.prototype, 'byteLength');
    const length = getter(ArrayBuffer.prototype, 'byteLength');
    const isView = ArrayBuffer.isView;
    return v => {
      if (!isView(v)) return [v, 0, length.call(v)];
      try { return [tb.call(v), to.call(v), tl.call(v)]; }
      catch (_) { return [db.call(v), dO.call(v), dl.call(v)]; }
    };
  })())JS",
                                                          "flax:bytes")));
    runtime->memberLookup.Reset(
        js.isolate, asFunction(js, flax::evaluate(js, R"JS((() => {
        const own = Object.getOwnPropertyDescriptor;
        const prototype = Object.getPrototypeOf;
        const get = Reflect.get, has = Reflect.has;
        const Error = TypeError;
        return (receiver, name, kind) => {
          if (kind === 0) {
            const value = get(receiver, name);
            if (value === undefined && !has(receiver, name)) return undefined;
            if (typeof value !== 'function') throw new Error('Missing proxy method');
            return value;
          }
          for (let object = receiver; object !== null; object = prototype(object)) {
            const descriptor = own(object, name);
            if (!descriptor) continue;
            if ('value' in descriptor) return descriptor.writable ? 1 : 0;
            return kind === 1 ? descriptor.get : descriptor.set;
          }
          return -1;
        };
      })())JS",
                                                  "flax:member-lookup")));
  } catch (const flax::V8PendingException&) {
    throw scope.error();
  }
}
int32_t create(FlaxRuntime** output, FlaxError* error) {
  return protect(error, [&] {
    sharePreparedHeap();
    flax::JointHeap::CheckPreparation();
    auto runtime = std::make_unique<FlaxRuntime>();
    initializeRuntime(runtime.get());
    std::lock_guard<std::mutex> lock(runtimesMutex);
    runtimes[runtime->owner].insert(runtime.get());
    *output = runtime.release();
  });
}

int32_t destroy(FlaxRuntime* runtime, FlaxError* error) {
  return protect(error, [&] {
    if (!runtime) return;
    {
      std::unique_lock lock(runtime->mutex, std::try_to_lock);
      if (!lock.owns_lock() || runtime->depth != 0 || runtime->disposing) {
        throw BridgeError(FLAX_STATE_ERROR, "Cannot destroy an active runtime");
      }
#if defined(FLAX_ENABLE_FFI)
      if (flaxFfiExperimentInstalled(runtime))
        throw BridgeError(FLAX_STATE_ERROR, "FFI retirement is incomplete");
#endif
      cancelStartup(runtime);
      runtime->disposing = true;
      clearRuntime(runtime);
    }
    {
      std::lock_guard<std::mutex> lock(runtimesMutex);
      auto it = runtimes.find(runtime->owner);
      if (it != runtimes.end()) {
        it->second.erase(runtime);
        if (it->second.empty()) runtimes.erase(it);
      }
    }
    delete runtime;
  });
}

int32_t evaluate(FlaxRuntime* runtime, const uint8_t* source,
                 size_t sourceLength, const uint8_t* url, size_t urlLength,
                 FlaxValueId* output, FlaxError* error) {
  return enter(runtime, error, [&] {
    auto sourceText = text(source, sourceLength),
         sourceUrl = text(url, urlLength);
    auto& js = *runtime->js;
    V8Value result;
    if (runtime->preparedEntry && runtime->preparedSource == sourceText &&
        runtime->preparedUrl == sourceUrl) {
      auto compiled = std::move(runtime->preparedEntry);
      runtime->preparedSource.clear();
      runtime->preparedUrl.clear();
      result = local(compiled->script.Get(js.isolate)
                         ->BindToCurrentContext()
                         ->Run(js.getContextLocal()));
    } else
      result = flax::evaluate(js, sourceText, sourceUrl);
    *output = keep(runtime, result);
  });
}
int32_t globalObject(FlaxRuntime* runtime, FlaxValueId* output,
                     FlaxError* error) {
  return enter(runtime, error, [&] {
    *output = keep(runtime, runtime->js->getContextLocal()->Global());
  });
}

int32_t makeValue(FlaxRuntime* runtime, int32_t kind, double number,
                  const uint16_t* data, size_t length, FlaxValueId* output,
                  FlaxError* error) {
  return enter(runtime, error, [&] {
    auto& js = *runtime->js;
    V8Value result;
    switch (kind) {
      case FLAX_UNDEFINED:
        result = v8::Undefined(js.isolate);
        break;
      case FLAX_NULL:
        result = v8::Null(js.isolate);
        break;
      case FLAX_BOOLEAN:
        result = v8::Boolean::New(js.isolate, number != 0);
        break;
      case FLAX_NUMBER:
        result = v8::Number::New(js.isolate, number);
        break;
      case FLAX_STRING:
        result = str16(js, utf16(data, length), length);
        break;
      case FLAX_BIGINT: {
        V8Value argument = str16(js, utf16(data, length), length);
        result = call(js, runtime->bigIntConstructor.Get(js.isolate),
                      v8::Undefined(js.isolate), &argument, 1);
        break;
      }
      default:
        throw BridgeError(FLAX_ARGUMENT_ERROR, "Unsupported primitive kind");
    }
    *output = keep(runtime, result);
  });
}
void describeValue(FlaxRuntime* runtime, V8Value value, FlaxValueInfo* info) {
  *info = {};
  auto& js = *runtime->js;
  if (value->IsUndefined())
    info->kind = FLAX_UNDEFINED;
  else if (value->IsNull())
    info->kind = FLAX_NULL;
  else if (value->IsBoolean()) {
    info->kind = FLAX_BOOLEAN;
    info->number = value.As<v8::Boolean>()->Value();
  } else if (value->IsNumber()) {
    info->kind = FLAX_NUMBER;
    info->number = value.As<v8::Number>()->Value();
  } else if (value->IsString() || value->IsBigInt()) {
    info->kind = value->IsBigInt() ? FLAX_BIGINT : FLAX_STRING;
    auto text = flax::utf16(
        js, value->IsBigInt() ? call(js, runtime->bigIntText.Get(js.isolate),
                                     value, nullptr, 0)
                              : value);
    info->string_data = reinterpret_cast<uint16_t*>(
        copyBytes(reinterpret_cast<const uint8_t*>(text.data()),
                  text.size() * sizeof(char16_t)));
    if (!info->string_data && !text.empty()) throw std::bad_alloc();
    info->string_length = text.size();
  } else if (value->IsObject())
    info->kind = value->IsFunction() ? FLAX_FUNCTION : FLAX_OBJECT;
  else
    throw BridgeError(FLAX_ARGUMENT_ERROR,
                      "Symbol conversion is not implemented");
}

int32_t inspect(FlaxRuntime* runtime, FlaxValueId id, FlaxValueInfo* info,
                FlaxError* error) {
  return enter(runtime, error,
               [&] { describeValue(runtime, value(runtime, id), info); });
}

// Primitives cross by value; only objects need an owned table entry and GC
// peer.
void resultValue(FlaxRuntime* runtime, V8Value result, FlaxValueId* output,
                 FlaxValueInfo* info) {
  describeValue(runtime, result, info);
  if (result->IsObject()) *output = keep(runtime, std::move(result));
}

int32_t getPropertyResult(FlaxRuntime* runtime, FlaxValueId id,
                          const uint16_t* name, size_t length,
                          FlaxValueId* output, FlaxValueInfo* info,
                          FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!output || !info)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Null property result");
    *output = 0;
    *info = {};
    resultValue(runtime,
                get(*runtime->js, object(runtime, id),
                    propertyName(runtime, name, length)),
                output, info);
  });
}

int32_t cloneValue(FlaxRuntime* runtime, FlaxValueId id, FlaxValueId* output,
                   FlaxError* error) {
  return enter(runtime, error,
               [&] { *output = keep(runtime, value(runtime, id)); });
}

int32_t releaseValue(FlaxRuntime* runtime, FlaxValueId id, FlaxError* error) {
  return enter(runtime, error, [&] {
    auto bound = runtime->boundValues.find(id);
    if (bound != runtime->boundValues.end()) {
      flax::releaseDartPeer(*runtime->js, bound->second->cell);
      return;
    }
    if (!runtime->values.erase(id))
      throw BridgeError(FLAX_STATE_ERROR, "Released or foreign value");
  });
}

int32_t getProperty(FlaxRuntime* runtime, FlaxValueId id, const uint16_t* name,
                    size_t length, FlaxValueId* output, FlaxError* error) {
  return enter(runtime, error, [&] {
    *output = keep(runtime, get(*runtime->js, object(runtime, id),
                                propertyName(runtime, name, length)));
  });
}

int32_t setProperty(FlaxRuntime* runtime, FlaxValueId id, const uint16_t* name,
                    size_t length, FlaxValueId input, FlaxError* error) {
  return enter(runtime, error, [&] {
    // A Local is rooted across setters that reenter and erase retained IDs.
    auto v = value(runtime, input);
    set(*runtime->js, object(runtime, id), propertyName(runtime, name, length),
        v);
  });
}
int32_t call(FlaxRuntime* runtime, FlaxValueId id, FlaxValueId thisValue,
             const FlaxValueId* arguments, size_t count, FlaxValueId* output,
             FlaxError* error) {
  return enter(runtime, error, [&] {
    auto& js = *runtime->js;
    auto function = asFunction(js, object(runtime, id));
    if (count && !arguments)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Null call arguments");
    std::vector<V8Value> args;
    args.reserve(count);
    for (size_t i = 0; i < count; ++i)
      args.push_back(value(runtime, arguments[i]));
    V8Value receiver = thisValue ? value(runtime, thisValue)
                                 : V8Value(v8::Undefined(js.isolate));
    *output =
        keep(runtime, call(js, function, receiver, args.data(), args.size()));
  });
}

int32_t strictEquals(FlaxRuntime* runtime, FlaxValueId left, FlaxValueId right,
                     int32_t* output, FlaxError* error) {
  return enter(runtime, error, [&] {
    *output = value(runtime, left)->StrictEquals(value(runtime, right));
  });
}

struct CallbackValues {
  FlaxRuntime* runtime;
  std::vector<FlaxValueId> ids;
  FlaxValueId result = 0;
  FlaxError error{};
  ~CallbackValues() {
    for (auto id : ids) runtime->values.erase(id);
    if (result) runtime->values.erase(result);
    clearError(&error);
  }
  FlaxValueId add(V8Value v) {
    const auto id = keep(runtime, v);
    try {
      ids.push_back(id);
    } catch (...) {
      runtime->values.erase(id);
      throw;
    }
    return id;
  }
};

int32_t registerHostPeer(FlaxRuntime* runtime, const uint16_t* name,
                         size_t length, FlaxHostCallback callback,
                         void* context, Dart_Handle target, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!callback) throw BridgeError(FLAX_ARGUMENT_ERROR, "Null host callback");
    auto& js = *runtime->js;
    auto prop = propertyName(runtime, name, length);
    auto function = flax::hostFunction(
        js, flax::utf8(js, prop), 0,
        [runtime, callback, context](const V8Info& info) -> V8Value {
          auto& js = *runtime->js;
          if (runtime->owner && runtime->owner != Dart_CurrentIsolate())
            flax::throwError(js, "Dart callbacks require the UI thread");
          CallbackValues frame{runtime};
          const size_t count = info.Length();
          frame.ids.reserve(count + 1);
          auto thisId = frame.add(info.This());
          for (size_t i = 0; i < count; ++i) frame.add(info[i]);
          auto status = callback(context, runtime, thisId, frame.ids.data() + 1,
                                 count, &frame.result, &frame.error);
          if (status != FLAX_OK) {
            auto message =
                text(frame.error.message, frame.error.message_length);
            auto stack = text(frame.error.stack, frame.error.stack_length);
            if (!stack.empty()) message += "\nDart host stack:\n" + stack;
            flax::throwError(
                js, message.empty() ? "Dart host callback failed" : message);
          }
          return value(runtime, frame.result);
        });
    if (target) flax::bindDartPeer(js, function, target, nullptr, false);
    set(js, js.getContextLocal()->Global(), prop, function);
  });
}

int32_t registerHost(FlaxRuntime* runtime, const uint16_t* name, size_t length,
                     FlaxHostCallback callback, void* context,
                     FlaxError* error) {
  return registerHostPeer(runtime, name, length, callback, context, nullptr,
                          error);
}

int32_t drainMicrotasks(FlaxRuntime* runtime, int32_t hint, int32_t* complete,
                        FlaxError* error) {
  return enter(runtime, error, [&] {
    if (hint < -1)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Invalid microtask hint");
    if (runtime->depth > 1)
      throw BridgeError(FLAX_STATE_ERROR,
                        "Cannot drain microtasks during a callback");
    const auto checkWorkerTermination = [&] {
      if (runtime->js->worker_termination_requested.load(
              std::memory_order_acquire)) {
        throw BridgeError(FLAX_STATE_ERROR, "Worker execution terminated");
      }
    };
    checkWorkerTermination();
#if defined(FLAX_ENABLE_METAL_INTEROP)
    if (runtime->webgpu) {
      flax::checkpointWebGpu(*runtime->webgpu);
      checkWorkerTermination();
    }
#endif
    runtime->js->microtasks->PerformCheckpoint(runtime->js->isolate);
    // V8 can consume the interrupt while unwinding a microtask. The Worker
    // must exit the Dart checkpoint even when V8 returns successfully.
    checkWorkerTermination();
    *complete = 1;
  });
}

v8::Local<v8::ArrayBuffer> allocateBytes(FlaxRuntime* runtime, size_t length) {
  if (length > 9007199254740991ULL)
    throw BridgeError(FLAX_ARGUMENT_ERROR,
                      "Byte length exceeds JS integer precision");
  auto& js = *runtime->js;
  V8Value argument = v8::Number::New(js.isolate, static_cast<double>(length));
  auto buffer = flax::asBuffer(
      js, local(runtime->arrayBufferConstructor.Get(js.isolate)
                    ->NewInstance(js.getContextLocal(), 1, &argument)));
  if (buffer->ByteLength() != length)
    throw BridgeError(FLAX_STATE_ERROR, "ArrayBuffer allocation size mismatch");
  return buffer;
}
int32_t makeBytes(FlaxRuntime* runtime, const uint8_t* data, size_t length,
                  FlaxValueId* output, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!data && length)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Null byte buffer");
    auto buffer = allocateBytes(runtime, length);
    if (length) std::memcpy(buffer->Data(), data, length);
    *output = keep(runtime, buffer);
  });
}
int32_t readBytes(FlaxRuntime* runtime, FlaxValueId id, uint8_t** output,
                  size_t* length, FlaxError* error) {
  return enter(runtime, error, [&] {
    *output = nullptr;
    *length = 0;
    auto& js = *runtime->js;
    V8Value argument = value(runtime, id);
    auto range = asArray(js, call(js, runtime->byteView.Get(js.isolate),
                                  v8::Undefined(js.isolate), &argument, 1));
    auto bufferValue = get(js, range, 0);
    if (!bufferValue->IsArrayBuffer())
      throw BridgeError(FLAX_ARGUMENT_ERROR,
                        "Expected an unshared ArrayBuffer");
    auto buffer = bufferValue.As<v8::ArrayBuffer>();
    if (buffer->WasDetached())
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Detached ArrayBuffer");
    auto offset =
        static_cast<size_t>(get(js, range, 1).As<v8::Number>()->Value());
    auto count =
        static_cast<size_t>(get(js, range, 2).As<v8::Number>()->Value());
    if (offset > buffer->ByteLength() || count > buffer->ByteLength() - offset)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Byte view is out of bounds");
    if (count) {
      *output =
          copyBytes(static_cast<uint8_t*>(buffer->Data()) + offset, count);
      if (!*output) throw std::bad_alloc();
    }
    *length = count;
  });
}

V8Value bindingArgument(FlaxRuntime* runtime,
                        const FlaxBindingArgument& input) {
  auto& js = *runtime->js;
  switch (input.kind) {
    case FLAX_UNDEFINED:
      return v8::Undefined(js.isolate);
    case FLAX_NULL:
      return v8::Null(js.isolate);
    case FLAX_BOOLEAN:
      if (input.number != 0 && input.number != 1)
        throw BridgeError(FLAX_ARGUMENT_ERROR, "Invalid boolean argument");
      return v8::Boolean::New(js.isolate, input.number != 0);
    case FLAX_NUMBER:
      return v8::Number::New(js.isolate, input.number);
    case FLAX_STRING:
      return str16(js, utf16(input.text, input.length), input.length);
    case FLAX_BIGINT: {
      V8Value argument =
          str16(js, utf16(input.text, input.length), input.length);
      return call(js, runtime->bigIntConstructor.Get(js.isolate),
                  v8::Undefined(js.isolate), &argument, 1);
    }
    case FLAX_OBJECT:
    case FLAX_FUNCTION: {
      auto target = object(runtime, input.id);
      if (input.kind == FLAX_FUNCTION && !target->IsFunction())
        throw BridgeError(FLAX_ARGUMENT_ERROR, "Expected a function argument");
      return target;
    }
    default:
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Invalid binding argument");
  }
}
std::vector<V8Value> bindingArguments(FlaxRuntime* runtime,
                                      const FlaxBindingArgument* input,
                                      size_t count) {
  if (count && !input)
    throw BridgeError(FLAX_ARGUMENT_ERROR, "Null binding arguments");
  std::vector<V8Value> result;
  result.reserve(count);
  for (size_t i = 0; i < count; ++i)
    result.push_back(bindingArgument(runtime, input[i]));
  return result;
}

int32_t registerMembers(FlaxRuntime* runtime, FlaxValueId layout,
                        uint64_t* first, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!first) throw BridgeError(FLAX_ARGUMENT_ERROR, "Null member output");
    auto& js = *runtime->js;
    auto input = object(runtime, layout);
    if (!input->IsArray())
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Expected a member layout array");
    auto entries = input.As<v8::Array>();
    std::vector<std::unique_ptr<ProxyMember>> prepared;
    for (size_t i = 0; i < entries->Length(); ++i) {
      auto row = get(js, entries, i);
      if (!row->IsArray())
        throw BridgeError(FLAX_ARGUMENT_ERROR, "Expected a member array");
      auto entry = row.As<v8::Array>();
      if (entry->Length() != 6)
        throw BridgeError(FLAX_ARGUMENT_ERROR, "Invalid member definition");
      auto nameValue = get(js, entry, 0);
      auto kindValue = get(js, entry, 1);
      auto minimumValue = get(js, entry, 2);
      auto maximumValue = get(js, entry, 3);
      auto base = get(js, entry, 4);
      auto fallbackValue = get(js, entry, 5);
      if (!nameValue->IsString() || !kindValue->IsNumber() ||
          !minimumValue->IsNumber() || !maximumValue->IsNumber() ||
          !fallbackValue->IsBoolean())
        throw BridgeError(FLAX_ARGUMENT_ERROR,
                          "Invalid member definition types");
      auto name = flax::utf8(js, nameValue);
      auto kind = kindValue.As<v8::Number>()->Value();
      auto minimum = minimumValue.As<v8::Number>()->Value();
      auto maximum = maximumValue.As<v8::Number>()->Value();
      auto fallback = fallbackValue.As<v8::Boolean>()->Value();
      if (name.empty() || !std::isfinite(kind) || kind < 0 || kind > 2 ||
          kind != std::floor(kind) || !std::isfinite(minimum) || minimum < 0 ||
          minimum != std::floor(minimum) || !std::isfinite(maximum) ||
          maximum != std::floor(maximum) || maximum < minimum ||
          maximum > UINT32_MAX || (kind == 1 && maximum != 0) ||
          (kind == 2 && (minimum != 1 || maximum != 1)) ||
          (!base->IsUndefined() &&
           (!fallback || !base->IsObject() || !base->IsFunction())))
        throw BridgeError(FLAX_ARGUMENT_ERROR, "Invalid member definition");
      auto member = std::make_unique<ProxyMember>();
      member->name.Reset(js.isolate, str(js, name));
      member->kind = uint32_t(kind);
      member->minimum = size_t(minimum);
      member->maximum = size_t(maximum);
      member->base.Reset(js.isolate, base);
      member->fallback = fallback;
      prepared.push_back(std::move(member));
    }

    *first = runtime->members.size();
    for (auto& entry : prepared) runtime->members.push_back(std::move(entry));
  });
}

int32_t invokeMember(FlaxRuntime* runtime, FlaxValueId receiver, uint64_t slot,
                     const FlaxBindingArgument* arguments, size_t count,
                     int32_t* handled, FlaxValueId* output, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!handled || !output || slot >= runtime->members.size())
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Invalid member slot or output");
    *handled = 0;
    *output = 0;
    auto& js = *runtime->js;
    auto* member = runtime->members[slot].get();
    if (count < member->minimum || count > member->maximum)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Invalid member argument count");
    auto args = bindingArguments(runtime, arguments, count);
    auto target = object(runtime, receiver);
    V8Value lookup[]{target, member->name.Get(js.isolate),
                     v8::Number::New(js.isolate, member->kind)};
    auto function = call(js, runtime->memberLookup.Get(js.isolate),
                         v8::Undefined(js.isolate), lookup, 3);
    auto base = member->base.Get(js.isolate);
    bool missing =
        member->kind == 0
            ? function->IsUndefined()
            : function->IsNumber() && function.As<v8::Number>()->Value() == -1;
    if (member->fallback &&
        (missing || (!base->IsUndefined() && function->StrictEquals(base))))
      return;
    bool data = member->kind != 0 && function->IsNumber() && !missing;
    if (!data && !function->IsFunction())
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Missing proxy member");
    if (data && member->kind == 2 && function.As<v8::Number>()->Value() != 1)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Readonly proxy property");
    V8Value result = v8::Undefined(js.isolate);
    if (data) {
      if (member->kind == 1)
        result = get(js, target, member->name.Get(js.isolate));
      else
        set(js, target, member->name.Get(js.isolate), args[0]);
    } else
      result = call(js, function.As<v8::Function>(), target, args.data(),
                    args.size());
    if (member->kind == 2 && result->IsObject()) {
      auto then = get(js, result.As<v8::Object>(), "then");
      if (then->IsFunction())
        flax::throwError(js, "Proxy property must be synchronous");
    }
    *output = keep(runtime, result);
    *handled = 1;
  });
}
V8Value callValue(FlaxRuntime* runtime, FlaxValueId id,
                  const FlaxBindingArgument* receiver,
                  const FlaxBindingArgument* arguments, size_t count) {
  if (!receiver) throw BridgeError(FLAX_ARGUMENT_ERROR, "Null call receiver");
  auto& js = *runtime->js;
  auto function = asFunction(js, object(runtime, id));
  auto args = bindingArguments(runtime, arguments, count);
  return call(js, function, bindingArgument(runtime, *receiver), args.data(),
              args.size());
}

int32_t bindingCall(FlaxRuntime* runtime, FlaxValueId id,
                    const FlaxBindingArgument* receiver,
                    const FlaxBindingArgument* arguments, size_t count,
                    FlaxValueId* output, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!output) throw BridgeError(FLAX_ARGUMENT_ERROR, "Null call output");
    *output = keep(runtime, callValue(runtime, id, receiver, arguments, count));
  });
}

int32_t callResult(FlaxRuntime* runtime, FlaxValueId id,
                   const FlaxBindingArgument* receiver,
                   const FlaxBindingArgument* arguments, size_t count,
                   FlaxValueId* output, FlaxValueInfo* info, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!output || !info)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Null call result");
    *output = 0;
    *info = {};
    resultValue(runtime, callValue(runtime, id, receiver, arguments, count),
                output, info);
  });
}

// Only Dart-backed stores need this index: re-importing them must return a
// Dart heap view, since external typed data cannot point into the Dart heap.
struct PinnedBytes {
  std::weak_ptr<v8::BackingStore> storage;
  void* token;
  Dart_Isolate owner;
};
thread_local std::unordered_map<void*, PinnedBytes> pinnedBytes;

void checkDart(Dart_Handle result) {
  if (Dart_IsError(result))
    throw BridgeError(FLAX_ARGUMENT_ERROR, Dart_GetError(result));
}

int32_t copyBuffer(FlaxRuntime* runtime, Dart_Handle bytes, FlaxValueId* output,
                   FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!output)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Null copied buffer output");
    if (Dart_GetTypeOfTypedData(bytes) != Dart_TypedData_kUint8)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Expected Uint8List");
    intptr_t length = 0;
    checkDart(Dart_ListLength(bytes, &length));
    auto buffer = allocateBytes(runtime, length);
    auto* destination = static_cast<uint8_t*>(buffer->Data());
    Dart_TypedData_Type type;
    void* data = nullptr;
    intptr_t acquiredLength = 0;
    checkDart(Dart_TypedDataAcquireData(bytes, &type, &data, &acquiredLength));
    const bool compatible =
        type == Dart_TypedData_kUint8 && acquiredLength == length;
    // No JS or allocating Dart calls while the borrowed Dart address is
    // acquired.
    if (compatible && length) std::memcpy(destination, data, length);
    checkDart(Dart_TypedDataReleaseData(bytes));
    if (!compatible)
      throw BridgeError(FLAX_STATE_ERROR,
                        "Uint8List range changed during copy");
    *output = keep(runtime, std::move(buffer));
  });
}

class DartBuffer final {
 public:
  explicit DartBuffer(const Dart_FlaxBuffer& buffer)
      : data_(static_cast<uint8_t*>(buffer.data)),
        size_(buffer.byte_length),
        token_(buffer.token),
        state_(flutter::UIDartState::Current()->GetWeakPtr()),
        runner_(flutter::UIDartState::Current()
                    ->GetTaskRunners()
                    .GetUITaskRunner()) {}
  ~DartBuffer() {
    // V8 may release backing stores on a GC thread. Dart roots belong to UI.
    auto token = std::shared_ptr<void>(token_, Dart_FlaxReleaseBuffer);
    runner_->PostTask(
        [token = std::move(token), data = data_, weak = state_]() mutable {
          auto found = pinnedBytes.find(data);
          if (found != pinnedBytes.end() && found->second.token == token.get())
            pinnedBytes.erase(found);
          auto state = weak.lock();
          if (state && !state->IsShuttingDown()) {
            tonic::DartState::Scope scope(state);
            token.reset();
          } else {
            // VM shutdown has already retired the persistent root.
            token.reset();
          }
        });
  }
  size_t size() const { return size_; }
  uint8_t* data() { return data_; }

 private:
  uint8_t* data_;
  size_t size_;
  void* token_;
  std::weak_ptr<tonic::DartState> state_;
  fml::RefPtr<fml::TaskRunner> runner_;
};

int32_t shareBuffer(FlaxRuntime* runtime, Dart_Handle bytes, uint32_t kind,
                    FlaxValueId* output, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (runtime->detached)
      throw BridgeError(FLAX_STATE_ERROR,
                        "Workers cannot share Dart-owned buffers");
    if (!output)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Null shared buffer output");
    Dart_FlaxBuffer buffer{};
    checkDart(Dart_FlaxPinUint8List(bytes, &buffer));
    std::unique_ptr<void, void (*)(void*)> pin(buffer.token,
                                               Dart_FlaxReleaseBuffer);
    auto& saved = pinnedBytes[buffer.data];
    auto storage =
        saved.owner == runtime->owner ? saved.storage.lock() : nullptr;
    if (storage &&
        storage->ByteLength() != static_cast<size_t>(buffer.byte_length))
      storage.reset();
    if (!storage) {
      auto owner = std::make_unique<DartBuffer>(buffer);
      pin.release();
      storage = v8::ArrayBuffer::NewBackingStore(
          owner->data(), owner->size(),
          [](void*, size_t, void* data) {
            delete static_cast<DartBuffer*>(data);
          },
          owner.get());
      if (!storage) throw std::bad_alloc();
      owner.release();
      saved = {storage, buffer.token, runtime->owner};
    }
    auto& js = *runtime->js;
    auto arrayBuffer = v8::ArrayBuffer::New(js.isolate, storage);
    V8Value args[]{v8::Number::New(js.isolate, kind), arrayBuffer,
                   v8::Number::New(js.isolate, buffer.offset),
                   v8::Number::New(js.isolate, buffer.length)};
    *output = keep(runtime, call(js, runtime->bufferView.Get(js.isolate),
                                 v8::Undefined(js.isolate), args, 4));
  });
}

Dart_Handle readBuffer(FlaxRuntime* runtime, FlaxValueId id, uint32_t kind,
                       FlaxError* error) {
  Dart_Handle result = Dart_Null();
  enter(runtime, error, [&] {
    if (runtime->detached)
      throw BridgeError(FLAX_STATE_ERROR,
                        "Workers cannot share buffers with Dart");
    flax::Uint8View view;
    v8::TryCatch byteErrors(runtime->js->isolate);
    try {
      auto& js = *runtime->js;
      V8Value args[]{v8::Number::New(js.isolate, kind), object(runtime, id)};
      auto bytes = call(js, runtime->bufferView.Get(js.isolate),
                        v8::Undefined(js.isolate), args, 2);
      view = flax::readUint8Array(js, asObject(js, bytes));
    } catch (const flax::V8PendingException&) {
      throw BridgeError(FLAX_ARGUMENT_ERROR,
                        flax::captureError(byteErrors).message.c_str());
    } catch (const std::invalid_argument& exception) {
      throw BridgeError(FLAX_ARGUMENT_ERROR, exception.what());
    }
    auto found = pinnedBytes.find(static_cast<uint8_t*>(view.storage->Data()));
    if (found != pinnedBytes.end() && found->second.owner == runtime->owner) {
      if (auto saved = found->second.storage.lock();
          saved && saved->ByteLength() == view.storage->ByteLength()) {
        result = Dart_FlaxUint8ListView(found->second.token, view.offset,
                                        view.length);
        checkDart(result);
        return;
      }
    }
    auto storage =
        std::make_unique<std::shared_ptr<v8::BackingStore>>(view.storage);
    auto* data = static_cast<uint8_t*>(view.storage->Data());
    result = Dart_NewExternalTypedDataWithFinalizer(
        Dart_TypedData_kUint8, data ? data + view.offset : nullptr, view.length,
        storage.get(), view.storage->ByteLength(), [](void*, void* peer) {
          delete static_cast<std::shared_ptr<v8::BackingStore>*>(peer);
        });
    checkDart(result);
    storage.release();
  });
  return result;
}

Dart_Handle instanceType(FlaxRuntime* runtime, Dart_Handle value,
                         FlaxError* error) {
  Dart_Handle result = Dart_Null();
  enter(runtime, error, [&] {
    result = Dart_InstanceGetType(value);
    checkDart(result);
  });
  return error && error->code != FLAX_OK ? Dart_Null() : result;
}

Dart_Handle typeParts(FlaxRuntime* runtime, Dart_Handle type,
                      FlaxError* error) {
  Dart_Handle result = Dart_Null();
  enter(runtime, error, [&] {
    result = Dart_FlaxTypeParts(type);
    checkDart(result);
  });
  return error && error->code != FLAX_OK ? Dart_Null() : result;
}

Dart_Handle nullableType(FlaxRuntime* runtime, Dart_Handle type,
                         FlaxError* error) {
  Dart_Handle result = Dart_Null();
  enter(runtime, error, [&] {
    result = Dart_FlaxNullableType(type);
    checkDart(result);
  });
  return error && error->code != FLAX_OK ? Dart_Null() : result;
}

Dart_Handle instantiate(FlaxRuntime* runtime, Dart_Handle closure,
                        Dart_Handle types, FlaxError* error) {
  Dart_Handle result = Dart_Null();
  enter(runtime, error, [&] {
    result = Dart_FlaxInstantiate(closure, types);
    checkDart(result);
  });
  return error && error->code != FLAX_OK ? Dart_Null() : result;
}

Dart_Handle recordFields(FlaxRuntime* runtime, Dart_Handle value,
                         FlaxError* error) {
  Dart_Handle result = Dart_Null();
  enter(runtime, error, [&] {
    result = Dart_FlaxRecordFields(value);
    checkDart(result);
  });
  return error && error->code != FLAX_OK ? Dart_Null() : result;
}

Dart_Handle newRecord(FlaxRuntime* runtime, Dart_Handle type, Dart_Handle names,
                      Dart_Handle fields, FlaxError* error) {
  Dart_Handle result = Dart_Null();
  enter(runtime, error, [&] {
    result = Dart_FlaxNewRecord(type, names, fields);
    checkDart(result);
  });
  return error && error->code != FLAX_OK ? Dart_Null() : result;
}

const FlaxEngineBindingApi bindingApi{FLAX_ENGINE_BINDING_VERSION,
                                      sizeof(FlaxEngineBindingApi),
                                      registerMembers,
                                      invokeMember,
                                      bindingCall,
                                      shareBuffer,
                                      readBuffer,
                                      copyBuffer,
                                      instanceType,
                                      typeParts,
                                      nullableType,
                                      instantiate,
                                      recordFields,
                                      newRecord};

const FlaxApi api{
    FLAX_ABI_VERSION, sizeof(FlaxApi), create,    destroy,      evaluate,
    globalObject,     makeValue,       inspect,   cloneValue,   releaseValue,
    getProperty,      setProperty,     call,      strictEquals, registerHost,
    drainMicrotasks,  makeBytes,       readBytes, std::free,    clearError,
    setError};

int32_t bindValue(FlaxRuntime* runtime, FlaxValueId id, Dart_Handle origin,
                  FlaxError* error) {
  return enter(runtime, error, [&] {
    auto found = runtime->values.find(id);
    auto saved = value(runtime, id);
    if (!saved->IsObject() || !origin || Dart_IsNull(origin) ||
        runtime->boundValues.count(id))
      throw BridgeError(FLAX_ARGUMENT_ERROR,
                        "Expected an unbound object ID and Dart owner");
    auto bound = std::make_unique<BoundValue>();
    bound->runtime = runtime;
    bound->id = id;
    bound->cell =
        flax::bindDartPeer(*runtime->js, saved.As<v8::Object>(), nullptr,
                           origin, true, BoundValue::collected, bound.get());
    try {
      runtime->boundValues.emplace(id, bound.get());
    } catch (...) {
      flax::releaseDartPeer(*runtime->js, bound->cell);
      bound.release();
      throw;
    }
    // Only this retained handle becomes conditional. Independent retain calls
    // remain strong roots and JointPeer traces the conditional object's edge.
    found->second.SetWeak();
    bound.release();
  });
}

int32_t bindPeer(FlaxRuntime* runtime, FlaxValueId id, Dart_Handle target,
                 Dart_Handle origin, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!target || Dart_IsNull(target))
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Expected a Dart peer");
    auto object = ::object(runtime, id);
    flax::bindDartPeer(*runtime->js, object, target, origin, false);
  });
}

uint64_t cellCount(FlaxRuntime* runtime) {
  return runtime && runtime->js ? flax::jointCellCount(*runtime->js) : 0;
}

const FlaxEngineGcApi gcApi{FLAX_ENGINE_GC_VERSION,
                            sizeof(FlaxEngineGcApi),
                            FLAX_FLUTTER_REVISION,
                            FLAX_DART_REVISION,
                            bindValue,
                            bindPeer,
                            registerHostPeer,
                            cellCount};
}  // namespace

FlaxRuntime::~FlaxRuntime() {
  cancelStartup(this);
  clearRuntime(this);
}

namespace flax {
const FlaxApi* runtimeApi() { return &api; }
}  // namespace flax

extern "C" __attribute__((visibility("default"))) const FlaxEngineGcApi*
flax_engine_get_gc_api(uint32_t version) {
  return version == FLAX_ENGINE_GC_VERSION ? &gcApi : nullptr;
}

extern "C" __attribute__((visibility("default"))) int32_t
flax_engine_bind_owned_peer(FlaxRuntime* runtime, FlaxValueId id,
                            Dart_Handle target, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!target || Dart_IsNull(target) ||
        !flax::bindOwnedDartPeer(*runtime->js, object(runtime, id), target)) {
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Expected a fresh local JS view");
    }
  });
}

extern "C" __attribute__((visibility("default"))) int32_t
flax_engine_unlink_owned_peer(FlaxRuntime* runtime, FlaxValueId id,
                              FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!flax::unlinkOwnedDartPeer(*runtime->js, object(runtime, id))) {
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Expected a local owned JS view");
    }
  });
}

extern "C" __attribute__((visibility("default"))) const FlaxEngineBindingApi*
flax_engine_get_binding_api(uint32_t version) {
  return version == FLAX_ENGINE_BINDING_VERSION ? &bindingApi : nullptr;
}

extern "C" void flax_engine_shutdown_current_isolate() {
  std::vector<FlaxRuntime*> live;
  {
    std::lock_guard<std::mutex> lock(runtimesMutex);
    auto it = runtimes.find(Dart_CurrentIsolate());
    if (it != runtimes.end()) live.assign(it->second.begin(), it->second.end());
  }
  for (auto* runtime : live) cancelStartup(runtime);
#if defined(FLAX_ENABLE_FFI)
  for (auto* runtime : live) flaxFfiExperimentShutdown(runtime);
#endif
  flax::shutdownJointHeap();
  for (auto* runtime : live) {
    FlaxError error{};
    if (destroy(runtime, &error) != FLAX_OK) std::abort();
  }
}

extern "C" void flax_engine_notify_idle_current_isolate() {
  flax::notifyIdleJointHeap();
}

namespace flax {
void protectMappedArrayBuffer(flax::V8Session&, v8::Local<v8::Object>);
void detachMappedArrayBuffer(flax::V8Session&, v8::Local<v8::Object>);
}  // namespace flax

#if defined(FLAX_ENABLE_FFI)
#include "ffi/runtime.inc"
#endif

int32_t inspectArguments(FlaxRuntime* runtime, FlaxValueId receiver,
                         const FlaxValueId* arguments, size_t count,
                         FlaxValueInfo* infos, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!infos || (count && !arguments))
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Null host argument descriptions");
    for (size_t i = 0; i <= count; ++i) infos[i] = {};
    try {
      describeValue(runtime, value(runtime, receiver), infos);
      for (size_t i = 0; i < count; ++i)
        describeValue(runtime, value(runtime, arguments[i]), infos + i + 1);
    } catch (...) {
      for (size_t i = 0; i <= count; ++i) {
        free(infos[i].string_data);
        infos[i] = {};
      }
      throw;
    }
  });
}

#include "startup.inc"

extern "C" __attribute__((visibility("default")))
const FlaxEngineExecutionApi* flax_get_engine_execution_api(uint32_t version) {
  static const FlaxEngineExecutionApi results{FLAX_ENGINE_EXECUTION_VERSION,
                                              sizeof(FlaxEngineExecutionApi),
                                              callResult,
                                              getPropertyResult,
                                              inspectArguments,
                                              prepareStartup,
                                              pollStartup,
                                              cancelStartupEntry};
  return version == results.version ? &results : nullptr;
}

namespace {
int32_t installModules(FlaxRuntime* runtime, FlaxValueId importer,
                       FlaxValueId* controller, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!controller)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Null module controller output");
    *controller = 0;
    auto callback = object(runtime, importer);
    if (!callback->IsFunction())
      throw BridgeError(FLAX_ARGUMENT_ERROR,
                        "Expected a module import function");
    auto result = v8::Object::New(runtime->js->isolate);
    flax::installModuleController(*runtime->js, callback, result);
    runtime->preparedEntry.reset();
    runtime->preparedSource.clear();
    runtime->preparedUrl.clear();
    *controller = keep(runtime, std::move(result));
  });
}
int32_t setWakeupPort(FlaxRuntime* runtime, int64_t port, FlaxError* error) {
  // Port registration preserves the cold context used by pure startup
  // preparation.
  return enter(
      runtime, error,
      [&] {
        if (runtime->startup)
          throw BridgeError(FLAX_STATE_ERROR,
                            "Runtime is preparing JavaScript");
        if (port <= 0)
          throw BridgeError(FLAX_ARGUMENT_ERROR, "Invalid wakeup port");
        runtime->wakeupPort = port;
        flax::setRuntimeWakeupPort(*runtime->js, port);
      },
      true);
}
const FlaxEngineModulesApi modulesApi{
    FLAX_ENGINE_MODULES_VERSION, sizeof(FlaxEngineModulesApi),
    FLAX_MODULE_JAVASCRIPT | FLAX_MODULE_JSON
#ifdef V8_ENABLE_WEBASSEMBLY
        | FLAX_MODULE_WASM | FLAX_MODULE_SOURCE_IMPORTS
#endif
    ,
    installModules, setWakeupPort};
}  // namespace

extern "C" __attribute__((visibility("default"))) const FlaxEngineModulesApi*
flax_engine_get_modules_api(uint32_t version) {
  return version == FLAX_ENGINE_MODULES_VERSION ? &modulesApi : nullptr;
}

namespace {
int32_t createWorkerRuntime(FlaxRuntime** output, FlaxError* error) {
  return protect(error, [&] {
    auto runtime = std::make_unique<FlaxRuntime>();
    runtime->detached = true;
    initializeRuntime(runtime.get());
    std::lock_guard lock(runtimesMutex);
    runtimes[runtime->owner].insert(runtime.get());
    *output = runtime.release();
  });
}
int32_t installWorkerBridge(FlaxRuntime* runtime, int64_t port,
                            FlaxError* error) {
  return enter(runtime, error,
               [&] { flax::installWorkerBridge(*runtime->js, port); });
}
int32_t attachWorker(FlaxRuntime* runtime, uint64_t channel, int64_t port,
                     FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!runtime->detached)
      throw std::invalid_argument("Expected detached worker runtime");
    flax::attachWorker(*runtime->js, channel, port);
  });
}
}  // namespace
extern "C" __attribute__((visibility("default"))) const FlaxEngineWorkersApi*
flax_engine_get_workers_api(uint32_t version) {
  static const FlaxEngineWorkersApi api{
      FLAX_ENGINE_WORKERS_VERSION,
      sizeof(FlaxEngineWorkersApi),
      createWorkerRuntime,
      installWorkerBridge,
      attachWorker,
      flax::interruptWorker,
      [](FlaxRuntime* runtime, FlaxError* error) {
        return enter(runtime, error, [&] {
          if (!runtime->detached)
            throw std::invalid_argument("Expected detached worker runtime");
          flax::retireWorkerRuntime(*runtime->js);
        });
      },
      [](uint64_t* channels, uint64_t* detached) {
        *channels = flax::workerChannelCount();
        *detached = 0;
        std::lock_guard lock(runtimesMutex);
        for (auto& [owner, live] : runtimes)
          for (auto* runtime : live)
            if (runtime->detached) ++*detached;
      }};
  return version == api.version ? &api : nullptr;
}

#if defined(FLAX_ENABLE_METAL_INTEROP)
extern "C" __attribute__((visibility("default"))) uint32_t
flax_webgpu_interop_version() {
  return FLAX_ENGINE_WEBGPU_INTEROP_VERSION;
}
extern "C" __attribute__((visibility("default"))) uint32_t
flax_webgpu_renderer_supported() {
  try {
    auto* state = flutter::UIDartState::Current();
    return state && state->IsRootIsolate() && state->IsImpellerEnabled() &&
                   state->GetRuntimeStageBackend() ==
                       impeller::RuntimeStageBackend::kMetal
               ? 1
               : 0;
  } catch (...) {
    return 0;
  }
}

extern "C" __attribute__((visibility("default"))) int32_t
flax_engine_install_webgpu(FlaxRuntime* runtime,
                           const uint8_t* path,
                           size_t path_length,
                           FlaxValueId* output,
                           FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!output)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Null WebGPU capability output");
    *output = 0;
    if (!runtime->detached && !flax_webgpu_renderer_supported()) {
      throw BridgeError(
          FLAX_STATE_ERROR,
          "WebGPU requires the current UI isolate to use Impeller Metal");
    }
    if (runtime->webgpu)
      throw BridgeError(FLAX_STATE_ERROR, "WebGPU is already installed");
    auto image_path = text(path, path_length);
    if (image_path.empty() || image_path.find('\0') != std::string::npos)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Invalid bundled WebGPU image path");
    if (!runtime->js->wakeup || !runtime->js->wakeup->port.load())
      throw BridgeError(FLAX_STATE_ERROR, "WebGPU requires a runtime wakeup port");
    auto provider =
        flax::loadWebGpu(*runtime->js, image_path, runtime->detached);
    *output = keep(runtime, flax::webGpuCapability(provider));
    runtime->webgpu = std::move(provider);
  });
}
#endif
