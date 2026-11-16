#include "engine.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "flax/webgpu_native.h"

namespace flax {
namespace {

constexpr std::string_view kNativePrefix = "flax_webgpu_";
constexpr size_t kMaxArguments = 16;
constexpr size_t kFinalizationsPerCheckpoint = 128;
constexpr double kMaxSafeInteger = 9007199254740991.0;

using Operation = FlaxWebGpuOperation;
using Value = FlaxWebGpuValue;

struct WebGpuImage {
  ~WebGpuImage() {
    if (handle)
      dlclose(handle);
  }
  void* handle = nullptr;
};

void setWebGpuProperty(V8Session& js,
                       v8::Local<v8::Object> object,
                       const std::string& name,
                       V8Value value) {
  check(object->DefineOwnProperty(js.getContextLocal(), str(js, name), value,
                                  v8::None));
}

uint64_t unsignedInteger(V8Value value, double maximum = kMaxSafeInteger) {
  if (value->IsNumber()) {
    const double number = value.As<v8::Number>()->Value();
    if (number >= 0 && number <= maximum && std::trunc(number) == number)
      return static_cast<uint64_t>(number);
  }
  throw std::invalid_argument("Expected an unsigned WebGPU integer");
}

int64_t signedInteger(V8Value value, double minimum, double maximum) {
  if (value->IsNumber()) {
    const double number = value.As<v8::Number>()->Value();
    if (number >= minimum && number <= maximum && std::trunc(number) == number)
      return static_cast<int64_t>(number);
  }
  throw std::invalid_argument("Expected a signed WebGPU integer");
}

void* webGpuPointer(V8Value value, bool required = false) {
  if (value->IsBigInt()) {
    bool exact;
    const auto address = value.As<v8::BigInt>()->Uint64Value(&exact);
    if (exact && address <= UINTPTR_MAX && (!required || address))
      return reinterpret_cast<void*>(static_cast<uintptr_t>(address));
  } else if (!required && value->IsNullOrUndefined()) {
    return nullptr;
  }
  throw std::invalid_argument("Invalid WebGPU address");
}

v8::Local<v8::BigInt> webGpuAddress(V8Session& js, const void* address) {
  return v8::BigInt::NewFromUnsigned(js.isolate,
                                     reinterpret_cast<uintptr_t>(address));
}

void checkRange(const void* address, size_t length) {
  if ((!address && length) ||
      length > UINTPTR_MAX - reinterpret_cast<uintptr_t>(address))
    throw std::invalid_argument("Invalid WebGPU byte storage");
}

// Keep borrowed V8 storage and string data alive for the entire typed call.
struct WebGpuArguments {
  std::vector<std::shared_ptr<v8::BackingStore>> buffers;
  std::vector<std::string> strings;
};

void* bufferAddress(V8Value value, WebGpuArguments& arguments) {
  size_t offset = 0, length = 0;
  V8Value buffer = value;
  const bool view = value->IsArrayBufferView();
  if (view) {
    auto source = value.As<v8::ArrayBufferView>();
    buffer = source->Buffer();
    offset = source->ByteOffset();
    length = source->ByteLength();
  }
  std::shared_ptr<v8::BackingStore> backing;
  if (buffer->IsSharedArrayBuffer()) {
    auto shared = buffer.As<v8::SharedArrayBuffer>();
    backing = shared->GetBackingStore();
    if (!view)
      length = shared->ByteLength();
  } else if (buffer->IsArrayBuffer()) {
    auto array = buffer.As<v8::ArrayBuffer>();
    if (array->WasDetached())
      throw std::invalid_argument("Detached WebGPU byte source");
    backing = array->GetBackingStore();
    if (!view)
      length = array->ByteLength();
  } else {
    throw std::invalid_argument("Expected WebGPU byte storage");
  }
  if (offset > backing->ByteLength() || length > backing->ByteLength() - offset)
    throw std::invalid_argument("WebGPU byte source is out of bounds");
  auto* base = static_cast<uint8_t*>(backing->Data());
  arguments.buffers.push_back(std::move(backing));
  return offset ? base + offset : base;
}

Value nativeArgument(V8Session& js,
                     FlaxWebGpuType type,
                     V8Value value,
                     size_t count,
                     WebGpuArguments& arguments) {
  switch (type) {
    case kFlaxWebGpuPointer:
      return {.pointer = value->IsObject() ? bufferAddress(value, arguments)
                                           : webGpuPointer(value)};
    case kFlaxWebGpuU32:
      return {.u64 = unsignedInteger(value, UINT32_MAX)};
    case kFlaxWebGpuI32:
      return {.i64 = signedInteger(value, INT32_MIN, INT32_MAX)};
    case kFlaxWebGpuU64:
      if (value->IsBigInt()) {
        bool exact;
        const auto number = value.As<v8::BigInt>()->Uint64Value(&exact);
        if (!exact)
          throw std::invalid_argument("WebGPU uint64 out of range");
        return {.u64 = number};
      }
      return {.u64 = unsignedInteger(value)};
    case kFlaxWebGpuI64:
      if (value->IsBigInt()) {
        bool exact;
        const auto number = value.As<v8::BigInt>()->Int64Value(&exact);
        if (!exact)
          throw std::invalid_argument("WebGPU int64 out of range");
        return {.i64 = number};
      }
      return {.i64 = signedInteger(value, -kMaxSafeInteger, kMaxSafeInteger)};
    case kFlaxWebGpuF32:
    case kFlaxWebGpuF64:
      if (!value->IsNumber())
        throw std::invalid_argument("Expected a WebGPU number");
      return {.number = value.As<v8::Number>()->Value()};
    case kFlaxWebGpuCString:
    case kFlaxWebGpuString: {
      if (type == kFlaxWebGpuCString && value->IsNullOrUndefined())
        return {.cstring = nullptr};
      if (arguments.strings.empty())
        arguments.strings.reserve(count);
      const auto& string = arguments.strings.emplace_back(utf8(js, value));
      if (type == kFlaxWebGpuCString)
        return {.cstring = string.c_str()};
      return {.string = {string.data(), string.size()}};
    }
    case kFlaxWebGpuVoid:
      break;
  }
  throw std::invalid_argument("Invalid WebGPU argument type");
}

V8Value jsResult(V8Session& js, FlaxWebGpuType type, Value value) {
  switch (type) {
    case kFlaxWebGpuVoid:
      return v8::Undefined(js.isolate);
    case kFlaxWebGpuPointer:
      return webGpuAddress(js, value.pointer);
    case kFlaxWebGpuU32:
      return v8::Integer::NewFromUnsigned(js.isolate, value.u64);
    case kFlaxWebGpuI32:
      return v8::Integer::New(js.isolate, value.i64);
    case kFlaxWebGpuU64:
      return v8::BigInt::NewFromUnsigned(js.isolate, value.u64);
    case kFlaxWebGpuI64:
      return v8::BigInt::New(js.isolate, value.i64);
    case kFlaxWebGpuF32:
    case kFlaxWebGpuF64:
      return v8::Number::New(js.isolate, value.number);
    case kFlaxWebGpuCString:
      if (!value.cstring)
        return v8::Null(js.isolate);
      return local(v8::String::NewFromUtf8(js.isolate, value.cstring));
    case kFlaxWebGpuString:
      break;
  }
  throw std::invalid_argument("Invalid WebGPU result type");
}

void releaseNative(const Operation& operation, void* handle) {
  const Value argument{.pointer = handle};
  operation.invoke(&argument);
}

struct WebGpuFinalization {
  WebGpuProvider* owner;
  const Operation& cleanup;
  void* handle;
  v8::Global<v8::Object> target;
  WebGpuFinalization* collected_next = nullptr;
};

}  // namespace

struct WebGpuProvider {
  V8Session& js;
  const std::shared_ptr<RuntimeWakeup> wakeup;
  const bool detached;
  std::shared_ptr<WebGpuImage> image;
  const FlaxWebGpuNativeApi& api;
  std::unordered_map<std::string_view, const Operation*> operations;
  const Operation* stop_context = nullptr;
  const Operation* release_context = nullptr;
  const Operation* release_mapping = nullptr;
  void* context = nullptr;
  v8::Global<v8::Function> observer;
  v8::Global<v8::Private> finalization_key;
  std::unordered_map<WebGpuFinalization*, std::unique_ptr<WebGpuFinalization>>
      finalizations;
  WebGpuFinalization* collected = nullptr;
  std::unordered_map<void*, v8::Global<v8::ArrayBuffer>> allocations;
  std::atomic<bool> notification_pending{false};
  bool closed = false;

  WebGpuProvider(V8Session& js,
                 std::shared_ptr<WebGpuImage> image,
                 const FlaxWebGpuNativeApi& api,
                 bool detached)
      : js(js),
        wakeup(js.wakeup),
        detached(detached),
        image(std::move(image)),
        api(api) {
    operations.reserve(api.operation_count);
    for (size_t i = 0; i < api.operation_count; ++i) {
      const auto& operation = api.operations[i];
      if (!operation.name || !operation.invoke ||
          operation.argument_count > kMaxArguments ||
          (operation.argument_count && !operation.arguments) ||
          operation.result >= kFlaxWebGpuString) {
        throw std::runtime_error("Invalid operation in WebGPU native table");
      }
      const std::string_view name(operation.name);
      if ((!name.starts_with(kNativePrefix) && !name.starts_with("wgpu")) ||
          !operations.emplace(name, &operation).second) {
        throw std::runtime_error("Invalid WebGPU native operation name");
      }
      for (size_t index = 0; index < operation.argument_count; ++index) {
        auto type = operation.arguments[index];
        if (type <= kFlaxWebGpuVoid || type > kFlaxWebGpuString)
          throw std::runtime_error("Invalid WebGPU native parameter");
      }
    }
    stop_context =
        &operation("flax_webgpu_stop", kFlaxWebGpuVoid, {kFlaxWebGpuPointer});
    release_context = &operation("flax_webgpu_release_context", kFlaxWebGpuVoid,
                                 {kFlaxWebGpuPointer});
    release_mapping = &operation("flax_webgpu_mapped_release", kFlaxWebGpuVoid,
                                 {kFlaxWebGpuPointer});
    finalization_key.Reset(js.isolate, v8::Private::New(js.isolate));
  }

  const Operation& operation(std::string_view name,
                             FlaxWebGpuType result,
                             std::initializer_list<FlaxWebGpuType> args) const {
    auto found = operations.find(name);
    if (found == operations.end() || found->second->result != result ||
        found->second->argument_count != args.size() ||
        !std::equal(args.begin(), args.end(), found->second->arguments)) {
      throw std::runtime_error("Missing or incompatible WebGPU operation " +
                               std::string(name));
    }
    return *found->second;
  }

  void requireOpen() const {
    if (closed)
      throw std::runtime_error("The WebGPU session is closed");
  }

  static void wake(void* userdata) {
    auto& owner = *static_cast<WebGpuProvider*>(userdata);
    owner.notification_pending.store(true, std::memory_order_release);
    owner.wakeup->notify();
  }

  void releaseContext() {
    if (!context)
      return;
    // release_context stops and joins the producer before returning.
    releaseNative(*release_context, context);
    context = nullptr;
    observer.Reset();
    notification_pending.store(false, std::memory_order_release);
  }

  V8Value invoke(const Operation& operation, const V8Info& info) {
    if (static_cast<size_t>(info.Length()) != operation.argument_count)
      throw std::invalid_argument("Invalid WebGPU native argument count");
    if (&operation == stop_context || &operation == release_context) {
      if (webGpuPointer(info[0], true) != context)
        throw std::invalid_argument("Foreign WebGPU context");
      if (&operation == stop_context)
        releaseNative(*stop_context, context);
      else
        releaseContext();
      return v8::Undefined(js.isolate);
    }
    WebGpuArguments storage;
    std::array<Value, kMaxArguments> values;
    for (size_t i = 0; i < operation.argument_count; ++i)
      values[i] = nativeArgument(js, operation.arguments[i], info[i],
                                 operation.argument_count, storage);
    return jsResult(js, operation.result, operation.invoke(values.data()));
  }

  void attachFinalizer(const Operation& cleanup,
                       v8::Local<v8::Object> target,
                       void* handle) {
    auto realm = js.getContextLocal();
    auto key = finalization_key.Get(js.isolate);
    if (!local(target->GetPrivate(realm, key))->IsUndefined())
      throw std::invalid_argument("WebGPU object already has a finalizer");
    auto owner = std::make_unique<WebGpuFinalization>(
        WebGpuFinalization{this, cleanup, handle, {}, nullptr});
    auto* record = owner.get();
    finalizations.emplace(record, std::move(owner));
    try {
      check(target->SetPrivate(
          realm, key,
          v8::External::New(js.isolate, record,
                            v8::kExternalPointerTypeTagDefault)));
    } catch (...) {
      finalizations.erase(record);
      throw;
    }
    record->target.Reset(js.isolate, target);
    record->target.SetWeak(
        record,
        [](const v8::WeakCallbackInfo<WebGpuFinalization>& info) {
          auto* record = info.GetParameter();
          record->target.Reset();
          auto& owner = *record->owner;
          record->collected_next = owner.collected;
          owner.collected = record;
          owner.wakeup->notify();
        },
        v8::WeakCallbackType::kParameter);
  }

  void detachFinalizer(const Operation& cleanup, v8::Local<v8::Object> target) {
    auto realm = js.getContextLocal();
    auto key = finalization_key.Get(js.isolate);
    auto value = local(target->GetPrivate(realm, key));
    if (!value->IsExternal())
      throw std::invalid_argument("WebGPU finalizer is not attached");
    auto* record = static_cast<WebGpuFinalization*>(
        value.As<v8::External>()->Value(v8::kExternalPointerTypeTagDefault));
    if (&record->cleanup != &cleanup)
      throw std::invalid_argument("Unexpected WebGPU finalizer");
    check(target->DeletePrivate(realm, key));
    finalizations.erase(record);
  }

  void collectFinalizers() {
    for (size_t i = 0; collected && i < kFinalizationsPerCheckpoint; ++i) {
      auto* record = collected;
      collected = record->collected_next;
      releaseNative(record->cleanup, record->handle);
      finalizations.erase(record);
    }
    if (collected)
      wakeup->notify();
  }

  void close() {
    if (closed)
      return;
    // Validate detachment while the mappings and producer are still owned.
    for (const auto& [_, record] : finalizations) {
      if (&record->cleanup == release_mapping && !record->target.IsEmpty()) {
        v8::HandleScope handles(js.isolate);
        detachMappedArrayBuffer(js, record->target.Get(js.isolate));
      }
    }
    closed = true;
    collected = nullptr;
    for (auto it = finalizations.begin(); it != finalizations.end();) {
      const auto& record = *it->second;
      if (&record.cleanup != release_mapping) {
        ++it;
        continue;
      }
      releaseNative(record.cleanup, record.handle);
      it = finalizations.erase(it);
    }
    if (context)
      releaseNative(*stop_context, context);
    observer.Reset();
    for (const auto& [_, record] : finalizations)
      releaseNative(record->cleanup, record->handle);
    finalizations.clear();
    releaseContext();
    for (const auto& [_, buffer] : allocations) {
      // Private descriptor buffers never leave their arena.
      const auto detached =
          buffer.Get(js.isolate)->Detach(v8::Undefined(js.isolate));
      (void)detached;
    }
    allocations.clear();
    operations.clear();
    image.reset();
  }

  // Dawn retains the supplied byte storage only until the synchronous call
  // returns. The private arena detaches its views when the descriptor expires.
  V8Value allocate(const V8Info& info) {
    const size_t length = unsignedInteger(info[0]);
    const size_t alignment = unsignedInteger(info[1]);
    if (!length || !alignment || (alignment & (alignment - 1)))
      throw std::invalid_argument("Invalid WebGPU descriptor allocation");
    void* address;
    if (posix_memalign(&address, std::max(alignment, sizeof(void*)), length))
      throw std::bad_alloc();
    std::memset(address, 0, length);
    auto backing = v8::ArrayBuffer::NewBackingStore(
        address, length, [](void* data, size_t, void*) { std::free(data); },
        nullptr);
    auto buffer = v8::ArrayBuffer::New(js.isolate, std::move(backing));
    auto result = v8::Object::New(js.isolate);
    setWebGpuProperty(js, result, "pointer", webGpuAddress(js, address));
    setWebGpuProperty(js, result, "bytes",
                      v8::Uint8Array::New(buffer, 0, length));
    allocations.emplace(address,
                        v8::Global<v8::ArrayBuffer>(js.isolate, buffer));
    return result;
  }

  void free(V8Value address) {
    auto found = allocations.find(webGpuPointer(address, true));
    if (found == allocations.end())
      throw std::invalid_argument("WebGPU descriptor allocation is not live");
    check(found->second.Get(js.isolate)->Detach(v8::Undefined(js.isolate)));
    allocations.erase(found);
  }

  V8Value mappedBuffer(const V8Info& info) {
    auto* mapping = webGpuPointer(info[0], true);
    const size_t length = unsignedInteger(info[1]);
    auto* data = api.mapped_data(mapping);
    checkRange(data, length);
    auto buffer =
        length ? v8::ArrayBuffer::New(
                     js.isolate,
                     v8::ArrayBuffer::NewBackingStore(
                         data, length, v8::BackingStore::EmptyDeleter, nullptr))
               : v8::ArrayBuffer::New(js.isolate, 0);
    protectMappedArrayBuffer(js, buffer);
    return buffer;
  }

  V8Value copyEncodedImage(V8Value value) {
    size_t length = 0;
    const auto* data =
        api.encoded_image_bytes(webGpuPointer(value, true), &length);
    checkRange(data, length);
    auto buffer = v8::ArrayBuffer::New(js.isolate, length);
    if (length)
      std::memcpy(buffer->Data(), data, length);
    return buffer;
  }

  V8Value ownedArrayBuffer(const V8Info& info) {
    const auto kind = utf8(js, info[0]);
    const char* release;
    if (kind == "canvas")
      release = "flax_webgpu_canvas_token_release";
    else if (kind == "videoFrame")
      release = "flax_webgpu_video_frame_transfer_release";
    else
      throw std::invalid_argument("Unknown WebGPU transfer kind");
    auto* token = webGpuPointer(info[1], true);
    checkRange(token, 1);
    const auto& cleanup =
        operation(release, kFlaxWebGpuVoid, {kFlaxWebGpuPointer});
    struct Lease {
      std::shared_ptr<WebGpuImage> image;
      const Operation& cleanup;
    };
    auto lease = std::make_unique<Lease>(Lease{image, cleanup});
    auto backing = v8::ArrayBuffer::NewBackingStore(
        token, 1,
        [](void* token, size_t, void* userdata) {
          const auto owner =
              std::unique_ptr<Lease>(static_cast<Lease*>(userdata));
          releaseNative(owner->cleanup, token);
        },
        lease.get());
    lease.release();
    return v8::ArrayBuffer::New(js.isolate, std::move(backing));
  }
};

namespace {

#include "webgpu_commands.inc"

}  // namespace

std::shared_ptr<WebGpuProvider> loadWebGpu(V8Session& js,
                                           const std::string& path,
                                           bool detached) {
  auto image = std::make_shared<WebGpuImage>();
  image->handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!image->handle) {
    const char* failure = dlerror();
    throw std::runtime_error("Cannot open bundled WebGPU image: " +
                             std::string(failure ? failure : path.c_str()));
  }
  const auto getter = reinterpret_cast<decltype(&flax_webgpu_get_native_api)>(
      dlsym(image->handle, "flax_webgpu_get_native_api"));
  const auto* api = getter ? getter(FLAX_WEBGPU_NATIVE_VERSION) : nullptr;
  if (!api || api->version != FLAX_WEBGPU_NATIVE_VERSION ||
      api->size < sizeof(FlaxWebGpuNativeApi) || !api->operations ||
      !api->operation_count || api->operation_count > 1024 || !api->signal ||
      !api->mapped_data || !api->encoded_image_bytes || !api->begin_pass ||
      !api->query_begin_pass || !api->create_context)
    throw std::runtime_error("Incompatible bundled WebGPU image");
  return std::make_shared<WebGpuProvider>(js, std::move(image), *api, detached);
}

v8::Local<v8::Object> webGpuCapability(
    const std::shared_ptr<WebGpuProvider>& provider) {
  auto& js = provider->js;
  auto capability = v8::Object::New(js.isolate);
  auto native = v8::Object::New(js.isolate);
  auto procs = v8::Object::New(js.isolate);
  check(native->SetPrototype(js.getContextLocal(), v8::Null(js.isolate)));
  check(procs->SetPrototype(js.getContextLocal(), v8::Null(js.isolate)));
  setWebGpuProperty(
      js, native, "create",
      hostFunction(js, "create", 0, [provider](const V8Info& info) {
        provider->requireOpen();
        if (info.Length())
          throw std::invalid_argument("Invalid WebGPU native argument count");
        if (provider->context)
          throw std::runtime_error("WebGPU context already exists");
        // The runtime serializes the detached Dart isolate's turns even when
        // the VM resumes it on a different thread.
        provider->context = provider->api.create_context(provider->detached);
        return webGpuAddress(provider->js, provider->context);
      }));
  for (const auto& [name, operation] : provider->operations) {
    const bool glue = name.starts_with(kNativePrefix);
    std::string method(glue ? name.substr(kNativePrefix.size()) : name);
    setWebGpuProperty(js, glue ? native : procs, method,
                      hostFunction(js, method, operation->argument_count,
                                   [provider, operation](const V8Info& info) {
                                     provider->requireOpen();
                                     return provider->invoke(*operation, info);
                                   }));
  }
  setWebGpuProperty(js, capability, "native", native);
  setWebGpuProperty(js, capability, "procs", procs);
  auto add = [&](const char* name, int arity, auto callback) {
    setWebGpuProperty(
        js, capability, name,
        hostFunction(js, name, arity, [provider, callback](const V8Info& info) {
          provider->requireOpen();
          return callback(*provider, info);
        }));
  };
  add("allocate", 2, [](WebGpuProvider& owner, const V8Info& info) {
    return owner.allocate(info);
  });
  add("free", 1, [](WebGpuProvider& owner, const V8Info& info) {
    owner.free(info[0]);
    return v8::Undefined(owner.js.isolate);
  });
  add("mappedBuffer", 2, [](WebGpuProvider& owner, const V8Info& info) {
    return owner.mappedBuffer(info);
  });
  add("detachMappedArrayBuffer", 1,
      [](WebGpuProvider& owner, const V8Info& info) {
        detachMappedArrayBuffer(owner.js, asObject(owner.js, info[0]));
        return v8::Undefined(owner.js.isolate);
      });
  add("copyEncodedImage", 1, [](WebGpuProvider& owner, const V8Info& info) {
    return owner.copyEncodedImage(info[0]);
  });
  add("ownedArrayBuffer", 2, [](WebGpuProvider& owner, const V8Info& info) {
    return owner.ownedArrayBuffer(info);
  });
  add("observe", 2, [](WebGpuProvider& owner, const V8Info& info) {
    if (webGpuPointer(info[0], true) != owner.context ||
        !owner.observer.IsEmpty())
      throw std::invalid_argument("Invalid WebGPU observer attachment");
    owner.observer.Reset(owner.js.isolate, asFunction(owner.js, info[1]));
    owner.api.signal(owner.context, WebGpuProvider::wake, &owner);
    return v8::Undefined(owner.js.isolate);
  });
  add("finalizer", 1, [provider](WebGpuProvider& owner, const V8Info& info) {
    auto& js = owner.js;
    const auto name = utf8(js, info[0]);
    const bool releases_dawn_resource =
        name.starts_with("wgpu") && name.ends_with("Release");
    if (!releases_dawn_resource && name != "flax_webgpu_release_device" &&
        name != "flax_webgpu_mapped_release" &&
        name != "flax_webgpu_canvas_release" &&
        name != "flax_webgpu_canvas_display_release" &&
        name != "flax_webgpu_video_frame_release")
      throw std::invalid_argument("Invalid WebGPU finalizer operation");
    const auto& cleanup =
        owner.operation(name, kFlaxWebGpuVoid, {kFlaxWebGpuPointer});
    auto finalizer = v8::Object::New(js.isolate);
    setWebGpuProperty(
        js, finalizer, "attach",
        hostFunction(js, "attach", 2, [provider, &cleanup](const V8Info& info) {
          provider->requireOpen();
          provider->attachFinalizer(cleanup, asObject(provider->js, info[0]),
                                    webGpuPointer(info[1], true));
          return v8::Undefined(provider->js.isolate);
        }));
    setWebGpuProperty(
        js, finalizer, "detach",
        hostFunction(js, "detach", 1, [provider, &cleanup](const V8Info& info) {
          provider->requireOpen();
          provider->detachFinalizer(cleanup, asObject(provider->js, info[0]));
          return v8::Undefined(provider->js.isolate);
        }));
    return finalizer;
  });
  add("installCommands", 4, [provider](WebGpuProvider&, const V8Info& info) {
    return installNativeWebGpuCommands(provider, info);
  });
  setWebGpuProperty(js, capability, "close",
                    hostFunction(js, "close", 0, [provider](const V8Info&) {
                      provider->close();
                      return v8::Undefined(provider->js.isolate);
                    }));
  return capability;
}

void checkpointWebGpu(WebGpuProvider& provider) {
  if (provider.closed)
    return;
  provider.collectFinalizers();
  if (provider.notification_pending.exchange(false,
                                             std::memory_order_acquire) &&
      !provider.observer.IsEmpty()) {
    auto& js = provider.js;
    call(js, provider.observer.Get(js.isolate), v8::Undefined(js.isolate),
         nullptr, 0);
  }
}

void closeWebGpu(WebGpuProvider& provider) {
  provider.close();
}

}  // namespace flax
