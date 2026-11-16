// Shared JS -> C ABI implementation. Included after the engine-owned runtime.
#include <dart_flax_api.h>
#include <dart_native_api.h>
#include <dlfcn.h>
#include <ffi.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <thread>
#include <type_traits>

#include "callback_v8.inc"
#include "flax/engine_ffi.h"

namespace ffi_dlopen {
std::atomic<uint64_t> liveLibraries{0}, liveBindings{0}, livePointers{0},
    calls{0};
std::atomic<uint64_t> liveMemories{0}, liveViews{0}, liveCallbacks{0},
    liveFinalizers{0}, liveFinalizerPeers{0}, liveAsyncCalls{0};
#if defined(FLAX_FFI_TESTING)
std::atomic<uint64_t> postedWakeups{0}, largestCleanupBatch{0};
#endif
#include "types.inc"
#include "values.inc"

struct SharedImage {
  ~SharedImage();
  std::string key;
  void* handle = nullptr;
};
std::mutex imagesMutex;
std::unordered_map<std::string, std::weak_ptr<SharedImage>> images;
SharedImage::~SharedImage() {
  {
    std::lock_guard<std::mutex> lock(imagesMutex);
    auto found = images.find(key);
    if (found != images.end() && found->second.expired()) images.erase(found);
  }
  if (handle) ::dlclose(handle);
}
// Each Session pins its own references without counting other Sessions' pins.
struct Image {
  std::shared_ptr<SharedImage> shared;
};
struct Callback;
struct BindingPeer;
struct Finalization;
struct Message;
struct AsyncCall;
struct State;
struct Library {
  Library() { ++liveLibraries; }
  ~Library();
  std::weak_ptr<State> state;
  std::shared_ptr<Image> image;
  void* lookup = RTLD_DEFAULT;
  bool closed = false;
  size_t active = 0;
};
struct State : std::enable_shared_from_this<State> {
  std::atomic<bool> closed{false};
  std::atomic<bool> retiring{false};
  std::atomic<bool> closing{false};
  FlaxRuntime* runtime = nullptr;
  flax::V8Session* js = nullptr;
  std::thread::id owner = std::this_thread::get_id();
  std::vector<std::weak_ptr<Library>> libraries;
  std::vector<std::shared_ptr<Image>> ownedImages;
  std::shared_ptr<Library> addressLibrary = std::make_shared<Library>();
  v8::Global<v8::Function> byteView, uint8View, attachFinalizer,
      detachFinalizer;
  std::unordered_map<void*, std::shared_ptr<Callback>> callbacks;
  std::unordered_map<const BindingPeer*, std::weak_ptr<BindingPeer>> bindings;
  std::unordered_map<uint64_t, std::shared_ptr<Finalization>> finalizers;
  std::mutex queueMutex;
  std::deque<std::shared_ptr<Message>> messages;
  std::deque<uint64_t> readyFinalizers;
  std::vector<std::shared_ptr<AsyncCall>> asyncCalls;
  size_t ownerCalls =
      0;  // Guarded with queueMutex, like synchronous deliveries.
  uint64_t nextCall = 1;
  std::string callbackError;
  std::string foreignCallbackError;  // Guarded by queueMutex.
  std::atomic<Dart_Port> port{ILLEGAL_PORT};
  std::atomic<bool> wakePending{false}, metadataDirty{false};
  bool sweeping = false;
  uint64_t nextFinalizer = 1;
  void wake();
  void metadataChanged() {
    metadataDirty = true;
    wake();
  }
  void sweep(size_t limit = 128, bool finishAll = false,
             bool detachPeers = true);
  void checkpoint();
  void drain(flax::V8Session& js);
  void close();
  bool retire(bool reportCallbackErrors);
  void completeCalls(flax::V8Session& js);
  void cancelDeliveries(Library* library = nullptr, Callback* target = nullptr);
};
Library::~Library() {
  image.reset();
  if (auto owner = state.lock()) owner->metadataChanged();
  --liveLibraries;
}
thread_local std::string* asyncError = nullptr;
struct OwnerCall {
  State& state;
  explicit OwnerCall(State& state) : state(state) {
    std::lock_guard<std::mutex> lock(state.queueMutex);
    ++state.ownerCalls;
  }
  ~OwnerCall() {
    std::lock_guard<std::mutex> lock(state.queueMutex);
    --state.ownerCalls;
  }
};
std::mutex statesMutex;
std::unordered_map<FlaxRuntime*, std::shared_ptr<State>> states;

std::string text(flax::V8Session& js, flax::V8Value value) {
  if (!value->IsString())
    fail(js, "Expected an FFI string", "ERR_INVALID_ARG_TYPE");
  auto result = flax::utf8(js, value);
  if (result.find('\0') != std::string::npos)
    fail(js, "FFI names and paths must be nonempty and contain no NUL");
  return result;
}
void* pointer(flax::V8Session& js, flax::V8Value value, bool raw = false) {
  if (!raw && value->IsNullOrUndefined()) return nullptr;
  if (!value->IsBigInt())
    fail(js, "Expected a bigint pointer or null",
         raw ? "ERR_INVALID_ARG_TYPE" : "ERR_INVALID_ARG_VALUE");
  bool exact;
  const auto address = value.As<v8::BigInt>()->Uint64Value(&exact);
  if (!exact || address > UINTPTR_MAX)
    fail(js, "FFI pointer address out of range");
  return reinterpret_cast<void*>(static_cast<uintptr_t>(address));
}
flax::V8Value wrapPointer(flax::V8Session& js, const void* address) {
  return v8::BigInt::NewFromUnsigned(js.isolate,
                                     reinterpret_cast<uintptr_t>(address));
}
void range(flax::V8Session& js, const void* address, size_t length) {
  if (!address && length)
    fail(js, "Null pointer has no accessible bytes", "ERR_FFI_INVALID_POINTER");
  if (length > UINTPTR_MAX - reinterpret_cast<uintptr_t>(address))
    fail(js, "FFI pointer range overflows address space");
}
template <typename T>
T integer(flax::V8Session& js, flax::V8Value value) {
  if (!value->IsNumber()) fail(js, "Expected an FFI integer");
  const auto number = value.As<v8::Number>()->Value();
  if (!std::isfinite(number) || std::floor(number) != number ||
      number < static_cast<double>(std::numeric_limits<T>::min()) ||
      number > static_cast<double>(std::numeric_limits<T>::max()))
    fail(js, "FFI integer out of range");
  return static_cast<T>(number);
}
struct Slot {
  // Most C ABI values fit here; aggregates retain aligned heap storage.
  alignas(std::max_align_t)
      uint8_t local[std::max(sizeof(ffi_arg), sizeof(std::max_align_t))]{};
  std::vector<std::max_align_t> words;
  std::vector<uint8_t> string;
  flax::Uint8View source{};
  explicit Slot(size_t size = sizeof(ffi_arg)) { resize(size); }
  void resize(size_t size) {
    if (size > sizeof(local))
      words.resize((size + sizeof(std::max_align_t) - 1) /
                   sizeof(std::max_align_t));
  }
  void* data() {
    return words.empty() ? static_cast<void*>(local) : words.data();
  }
};
template <class T>
T load(const void* source) {
  T value;
  std::memcpy(&value, source, sizeof(T));
  return value;
}
template <class T>
void store(void* destination, T value) {
  std::memcpy(destination, &value, sizeof(T));
}
void scalarInput(flax::V8Session& js, const NativeType& type,
                 flax::V8Value value, void* out) {
  switch (type.kind) {
    case Type::Bool:
      if (!value->IsBoolean()) fail(js, "Expected an FFI boolean");
      store(out, static_cast<uint8_t>(value.As<v8::Boolean>()->Value()));
      return;
    case Type::I8:
      store(out, integer<int8_t>(js, value));
      return;
    case Type::U8:
      store(out, integer<uint8_t>(js, value));
      return;
    case Type::I16:
      store(out, integer<int16_t>(js, value));
      return;
    case Type::U16:
      store(out, integer<uint16_t>(js, value));
      return;
    case Type::I32:
      store(out, integer<int32_t>(js, value));
      return;
    case Type::U32:
      store(out, integer<uint32_t>(js, value));
      return;
    case Type::I64:
    case Type::U64: {
      if (value->IsBigInt()) {
        bool exact;
        if (type.kind == Type::I64) {
          const auto number = value.As<v8::BigInt>()->Int64Value(&exact);
          if (exact) {
            store(out, number);
            return;
          }
        } else {
          const auto number = value.As<v8::BigInt>()->Uint64Value(&exact);
          if (exact) {
            store(out, number);
            return;
          }
        }
      } else if (value->IsNumber()) {
        const double number = value.As<v8::Number>()->Value();
        if (std::isfinite(number) && std::floor(number) == number &&
            std::abs(number) <= 9007199254740991.0) {
          if (type.kind == Type::I64) {
            store(out, static_cast<int64_t>(number));
            return;
          }
          if (number >= 0) {
            store(out, static_cast<uint64_t>(number));
            return;
          }
        }
      }
      fail(js, "FFI 64-bit integer out of range or not exact");
    }
    case Type::F32:
    case Type::F64:
      if (!value->IsNumber()) fail(js, "Expected an FFI number");
      if (type.kind == Type::F32)
        store(out, static_cast<float>(value.As<v8::Number>()->Value()));
      else
        store(out, value.As<v8::Number>()->Value());
      return;
    case Type::Pointer:
      store(out, pointer(js, value));
      return;
    default:
      fail(js, "Expected a scalar native value");
  }
}
flax::V8Value output(flax::V8Session& js, const NativeType& type,
                     const void* data);
std::vector<uint8_t> encode(const std::u16string&, const std::string&);
flax::Uint8View sourceBytes(FlaxRuntime*, flax::V8Session&, State&,
                            flax::V8Value, int);
void input(flax::V8Session& js, State& state, const NativeType& type,
           flax::V8Value value, Slot& slot) {
  if (type.kind == Type::Aggregate) {
    auto source = value;
    if (value->IsObject()) {
      auto object = value.As<v8::Object>();
      auto hasBytes =
          object->Has(js.getContextLocal(), flax::str(js, "$bytes"));
      if (hasBytes.IsNothing()) throw flax::V8PendingException{};
      if (hasBytes.FromJust()) source = flax::get(js, object, "$bytes");
    }
    slot.source = sourceBytes(state.runtime, js, state, source, 0);
    if (slot.source.length < type.size())
      fail(js, "Aggregate byte storage is too small");
    if (type.size())
      std::memcpy(slot.data(),
                  static_cast<uint8_t*>(slot.source.storage->Data()) +
                      slot.source.offset,
                  type.size());
  } else if (type.kind == Type::Pointer && value->IsString()) {
    slot.string = encode(flax::utf16(js, value), "utf8");
    store(slot.data(), static_cast<void*>(slot.string.data()));
  } else if (type.kind == Type::Pointer && value->IsObject()) {
    slot.source = sourceBytes(state.runtime, js, state, value, 3);
    auto* base = static_cast<uint8_t*>(slot.source.storage->Data());
    store(slot.data(),
          static_cast<void*>(slot.source.offset ? base + slot.source.offset
                                                : base));
  } else
    scalarInput(js, type, value, slot.data());
}

#include "memory.inc"

struct Binding {
  uint8_t numericMode = 0;
  bool variadic = false;
  Binding() { ++liveBindings; }
  ~Binding() { --liveBindings; }
  std::string name;
  std::shared_ptr<Library> library;
  std::vector<TypeRef> arguments;
  std::vector<ffi_type*> argumentTypes;
  TypeRef result;
  ffi_cif cif{};
  void* address = nullptr;
};
struct BindingPeer {
  BindingPeer(std::shared_ptr<Binding> binding, std::weak_ptr<State> state)
      : binding(std::move(binding)), state(std::move(state)) {}
  ~BindingPeer() {
    binding.reset();
    if (auto owner = state.lock()) owner->metadataChanged();
  }
  std::shared_ptr<Binding> binding;
  std::weak_ptr<State> state;
};
void checkOpen(flax::V8Session& js, const State& state,
               const Library& library) {
  if (state.closed || state.retiring || library.closed)
    fail(js, "FFI library is closed", "ERR_FFI_LIBRARY_CLOSED");
}
std::shared_ptr<Binding> prepare(flax::V8Session& js,
                                 const std::shared_ptr<Library>& library,
                                 flax::V8Value definition) {
  if (!definition->IsObject() || flax::asObject(js, definition)->IsArray())
    fail(js, "Expected an FFI signature");
  auto binding = std::make_shared<Binding>();
  binding->library = library;
  auto signature = flax::asObject(js, definition);
  auto types = flax::asArray(
      js, flax::asObject(js, flax::get(js, signature, "arguments")));
  for (size_t i = 0, count = types->Length(); i < count; ++i) {
    auto type = parseType(js, flax::get(js, types, i), false);
    if (type->flexible || type->shape == "array")
      fail(js, "C array parameters must use pointer types");
    binding->arguments.push_back(type);
    binding->argumentTypes.push_back(type->abi);
  }
  binding->result = parseType(js, flax::get(js, signature, "return"), true);
  if (binding->result->flexible || binding->result->shape == "array")
    fail(js, "C functions cannot return arrays");
  auto fixed = flax::get(js, signature, "fixedArguments");
  ffi_status status;
  if (!fixed->IsUndefined()) {
    binding->variadic = true;
    const auto count = checkedSize(js, fixed);
    if (count > binding->arguments.size())
      fail(js, "Invalid fixed variadic argument count");
    for (size_t i = count; i < binding->arguments.size(); ++i) {
      auto kind = binding->arguments[i]->kind;
      if (kind == Type::Bool || kind == Type::F32 || kind == Type::I8 ||
          kind == Type::U8 || kind == Type::I16 || kind == Type::U16)
        fail(js,
             "Variadic types require C default promotions to int32 or double");
    }
    status = ffi_prep_cif_var(
        &binding->cif, FFI_DEFAULT_ABI, count, binding->argumentTypes.size(),
        binding->result->abi, binding->argumentTypes.data());
  } else
    status = ffi_prep_cif(&binding->cif, FFI_DEFAULT_ABI,
                          binding->argumentTypes.size(), binding->result->abi,
                          binding->argumentTypes.data());
  if (status != FFI_OK)
    fail(js, "Unsupported native ABI signature", "ERR_FFI_CALL_FAILED");
  return binding;
}
flax::V8Value invokePrepared(FlaxRuntime* runtime, flax::V8Session& js,
                             State& state, Binding& binding, Slot& result,
                             void** addresses, bool captureErrno) {
  checkOpen(js, state, *binding.library);
  auto savedError = std::move(state.callbackError);
  state.callbackError.clear();
  ++binding.library->active;
  ++calls;
  OwnerCall ownerCall(state);
  state.cancelDeliveries();
  if (captureErrno) errno = 0;
  if (binding.numericMode == 1) {
    using Draw = void (*)(void*, uint32_t, uint32_t, uint32_t, uint32_t);
    reinterpret_cast<Draw>(binding.address)(
        load<void*>(addresses[0]), load<uint32_t>(addresses[1]),
        load<uint32_t>(addresses[2]), load<uint32_t>(addresses[3]),
        load<uint32_t>(addresses[4]));
  } else if (binding.numericMode == 2) {
    using DrawIndexed =
        void (*)(void*, uint32_t, uint32_t, uint32_t, int32_t, uint32_t);
    reinterpret_cast<DrawIndexed>(binding.address)(
        load<void*>(addresses[0]), load<uint32_t>(addresses[1]),
        load<uint32_t>(addresses[2]), load<uint32_t>(addresses[3]),
        load<int32_t>(addresses[4]), load<uint32_t>(addresses[5]));
  } else {
    ffi_call(&binding.cif, FFI_FN(binding.address), result.data(), addresses);
  }
  const int nativeError = errno;
  {
    std::lock_guard<std::mutex> lock(state.queueMutex);
    if (state.callbackError.empty())
      state.callbackError = std::move(state.foreignCallbackError);
    state.foreignCallbackError.clear();
  }
  --binding.library->active;
  auto callbackError = std::move(state.callbackError);
  state.callbackError = std::move(savedError);
  if (!callbackError.empty())
    fail(js, callbackError, "ERR_FFI_CALLBACK_FAILED");
  if (!runtime) state.drain(js);
  auto value = output(js, *binding.result, result.data());
  if (!captureErrno) return value;
  auto captured = v8::Object::New(js.isolate);
  setValue(js, captured, "value", std::move(value));
  setValue(js, captured, "errno", nativeError);
  return captured;
}
flax::V8Value invoke(FlaxRuntime* runtime, flax::V8Session& js, State& state,
                     Binding& binding, const flax::V8Value* args, size_t count,
                     bool captureErrno = false) {
  checkOpen(js, state, *binding.library);
  if (count != binding.arguments.size())
    fail(js, "Invalid FFI argument count for " + binding.name);
  if (!runtime) state.sweep();
  // Store ordinary call arguments on the stack; large signatures still grow.
  std::array<Slot, 8> localSlots;
  std::array<void*, 8> localAddresses;
  std::vector<Slot> heapSlots;
  std::vector<void*> heapAddresses;
  Slot* slots = localSlots.data();
  void** addresses = localAddresses.data();
  if (count > localSlots.size()) {
    heapSlots.resize(count);
    heapAddresses.resize(count);
    slots = heapSlots.data();
    addresses = heapAddresses.data();
  }
  for (size_t i = 0; i < count; ++i) {
    slots[i].resize(binding.arguments[i]->size());
    input(js, state, *binding.arguments[i], args[i], slots[i]);
    addresses[i] = slots[i].data();
  }
  Slot result(binding.result->size());
  return invokePrepared(runtime, js, state, binding, result, addresses,
                        captureErrno);
}
// Preserve the existing primitive-void and Uint8Array borrow paths. Unsupported
// inputs fall through before native side effects; all fallback values are still
// V8 Locals.
std::optional<flax::V8Value> invokePrimitive(FlaxRuntime* runtime,
                                             flax::V8Session& js, State& state,
                                             Binding& binding,
                                             const flax::V8Info& args) {
  if (binding.result->kind != Type::Void || binding.variadic ||
      binding.arguments.size() > 6 ||
      binding.arguments.size() != static_cast<size_t>(args.Length()))
    return {};
  uint64_t values[6]{};
  std::shared_ptr<v8::BackingStore> borrowed;
  for (size_t i = 0; i < binding.arguments.size(); ++i) {
    auto value = args[i];
    auto kind = binding.arguments[i]->kind;
    if (kind == Type::Pointer) {
      if (value->IsNullOrUndefined()) continue;
      if (value->IsBigInt()) {
        bool exact;
        values[i] = value.As<v8::BigInt>()->Uint64Value(&exact);
        if (!exact || values[i] > UINTPTR_MAX) return {};
      } else if (i == 3 && binding.arguments.size() == 5 &&
                 value->IsUint8Array() &&
                 binding.arguments[0]->kind == Type::Pointer &&
                 binding.arguments[1]->kind == Type::Pointer &&
                 binding.arguments[2]->kind == Type::U64 &&
                 binding.arguments[4]->kind == Type::U64) {
        auto array = value.As<v8::Uint8Array>();
        auto buffer = array->Buffer();
        if (!buffer->IsArrayBuffer() || buffer->WasDetached() ||
            !buffer->IsDetachable())
          return {};
        auto key = v8::Private::ForApi(js.isolate,
                                       flax::str(js, "flax.webgpu.mapping"));
        if (buffer->HasPrivate(js.getContextLocal(), key).FromMaybe(true))
          return {};
        borrowed = buffer->GetBackingStore();
        const size_t offset = array->ByteOffset(), length = array->ByteLength();
        if (borrowed->IsShared() || borrowed->IsResizableByUserJavaScript() ||
            borrowed->IsImmutable() || offset > borrowed->ByteLength() ||
            length > borrowed->ByteLength() - offset)
          return {};
        auto* base = static_cast<uint8_t*>(borrowed->Data());
        values[i] = reinterpret_cast<uintptr_t>(offset ? base + offset : base);
      } else
        return {};
    } else if ((kind == Type::U64 || kind == Type::I64) && value->IsBigInt()) {
      bool exact;
      values[i] = kind == Type::U64
                      ? value.As<v8::BigInt>()->Uint64Value(&exact)
                      : static_cast<uint64_t>(
                            value.As<v8::BigInt>()->Int64Value(&exact));
      if (!exact) return {};
    } else if ((kind == Type::U32 || kind == Type::I32 || kind == Type::U64 ||
                kind == Type::I64) &&
               value->IsNumber()) {
      const double number = value.As<v8::Number>()->Value();
      const double minimum = kind == Type::I32   ? INT32_MIN
                             : kind == Type::I64 ? -9007199254740991.0
                                                 : 0.0;
      const double maximum = kind == Type::I32   ? INT32_MAX
                             : kind == Type::U32 ? UINT32_MAX
                                                 : 9007199254740991.0;
      if (!std::isfinite(number) || std::floor(number) != number ||
          number < minimum || number > maximum)
        return {};
      values[i] = kind == Type::I32 || kind == Type::I64
                      ? static_cast<uint64_t>(static_cast<int64_t>(number))
                      : static_cast<uint64_t>(number);
    } else
      return {};
  }
  void* addresses[6];
  for (size_t i = 0; i < binding.arguments.size(); ++i)
    addresses[i] = values + i;
  Slot result;
  return invokePrepared(runtime, js, state, binding, result, addresses, false);
}
const char bindingPeerType = 0;
v8::Local<v8::Function> callable(FlaxRuntime* runtime, flax::V8Session& js,
                                 const std::shared_ptr<State>& state,
                                 const std::shared_ptr<Binding>& binding) {
  auto matches = [&](std::initializer_list<Type> kinds) {
    if (binding->result->kind != Type::Void || binding->variadic ||
        binding->arguments.size() != kinds.size())
      return false;
    size_t i = 0;
    for (auto kind : kinds)
      if (binding->arguments[i++]->kind != kind) return false;
    return true;
  };
  if (matches({Type::Pointer, Type::U32, Type::U32, Type::U32, Type::U32}))
    binding->numericMode = 1;
  else if (matches({Type::Pointer, Type::U32, Type::U32, Type::U32, Type::I32,
                    Type::U32}))
    binding->numericMode = 2;
  auto fn = flax::hostFunction(
      js, binding->name, binding->arguments.size(),
      [runtime, state, binding,
       &js](const flax::V8Info& info) -> flax::V8Value {
        std::optional<Entry> entry;
        if (runtime) entry.emplace(runtime);
        checkOpen(js, *state, *binding->library);
        if (auto fast = invokePrimitive(runtime, js, *state, *binding, info))
          return *fast;
        const size_t count = info.Length();
        std::array<flax::V8Value, 8> localValues;
        std::vector<flax::V8Value> heapValues;
        if (count > localValues.size()) heapValues.resize(count);
        auto* values =
            count > localValues.size() ? heapValues.data() : localValues.data();
        for (size_t i = 0; i < count; ++i) values[i] = info[i];
        return invoke(runtime, js, *state, *binding, values, count);
      });
  setValue(js, fn, "pointer", wrapPointer(js, binding->address));
  auto peer = std::make_shared<BindingPeer>(binding, state);
  flax::setNativeState(js, fn, peer, &bindingPeerType);
  state->bindings[peer.get()] = peer;
  return fn;
}

std::shared_ptr<Binding> boundFunction(flax::V8Session& js, State& state,
                                       flax::V8Value value) {
  if (!value->IsFunction())
    fail(js, "Expected a function bound by this FFI installation");
  auto native = std::static_pointer_cast<BindingPeer>(
      flax::getNativeState(js, value.As<v8::Object>(), &bindingPeerType));
  auto found = state.bindings.find(native.get());
  auto peer = found == state.bindings.end() ? nullptr : found->second.lock();
  if (!peer || peer.get() != native.get())
    fail(js, "Expected a function bound by this FFI installation");
  checkOpen(js, state, *peer->binding->library);
  return peer->binding;
}
#include "webgpu_commands.inc"

flax::V8Value ownedArrayBuffer(flax::V8Session& js, State& state,
                               const flax::V8Info& args, size_t count) {
  if (count != 4)
    fail(js, "Expected address, byte length, native cleanup and cleanup token");
  auto address = pointer(js, args[0], true);
  auto length = checkedSize(js, args[1]);
  if (!address || !length)
    fail(js, "Owned ArrayBuffer requires nonempty native storage");
  range(js, address, length);
  auto cleanup = boundFunction(js, state, args[2]);
  if (cleanup->result->kind != Type::Void || cleanup->arguments.size() != 1 ||
      cleanup->arguments[0]->kind != Type::Pointer)
    fail(js,
         "Owned ArrayBuffer cleanup requires a bound void(pointer) function");
  auto token = pointer(js, args[3]);
  auto image = cleanup->library->image;
  auto storage = std::make_shared<OwnedByteView>(
      address, length, token, image ? image->shared : nullptr);
  auto result = storageBuffer(js, storage);
  storage->cleanup = reinterpret_cast<void (*)(void*)>(cleanup->address);
  return result;
}
void* symbol(flax::V8Session& js, const std::shared_ptr<Library>& library,
             const std::string& name, bool required = true) {
  ::dlerror();
  auto address = ::dlsym(library->lookup, name.c_str());
  const char* error = ::dlerror();
  if ((error || !address) && required)
    fail(js,
         "Cannot resolve FFI symbol " + name + ": " +
             (error ? error : "null address"),
         "ERR_FFI_CALL_FAILED");
  return error ? nullptr : address;
}
#include "ffi-script.inc"
void installGlobals(FlaxRuntime*, flax::V8Session&,
                    const std::shared_ptr<State>&);
#include "async.inc"
#include "callbacks.inc"

void closeLibrary(flax::V8Session& js, State& state, Library& library) {
  if (library.closed) return;
  if (library.active)
    fail(js, "Cannot close a library during an active native call",
         "ERR_INVALID_STATE");
  if (executingCallback &&
      executingCallback->binding->library.get() == &library)
    fail(js, "Cannot close a library during an active callback",
         "ERR_INVALID_STATE");
  for (auto& [address, callback] : state.callbacks)
    if (callback->binding->library.get() == &library && callback->stop &&
        executingCallback && executingCallback->state.lock().get() == &state)
      fail(js, "Cannot stop a producer from inside a native callback",
           "ERR_INVALID_STATE");
  // One producer can call several callbacks: revoke all before any stop/join.
  for (auto& [address, callback] : state.callbacks)
    if (callback->binding->library.get() == &library)
      callback->accepting = false;
  state.cancelDeliveries(&library);
  for (auto& [address, callback] : state.callbacks)
    if (callback->binding->library.get() == &library) callback->stopProducer();
  for (auto& [address, callback] : state.callbacks)
    if (callback->binding->library.get() == &library && callback->active)
      fail(js, "Cannot close a library during an active callback",
           "ERR_INVALID_STATE");
  for (auto it = state.callbacks.begin(); it != state.callbacks.end();) {
    if (it->second->binding->library.get() == &library)
      it = state.callbacks.erase(it);
    else
      ++it;
  }
  library.closed = true;
  library.image.reset();
  state.metadataDirty = true;
}
flax::V8Value open(FlaxRuntime* runtime, flax::V8Session& js,
                   const std::shared_ptr<State>& state,
                   const flax::V8Info& args, size_t count) {
  if (state->closed || state->retiring)
    fail(js, "FFI installation is closed", "ERR_INVALID_STATE");
  if ((count != 1 && count != 2) ||
      (!args[0]->IsNull() && !args[0]->IsString()))
    fail(js, "Expected DynamicLibrary(path or null)", "ERR_INVALID_ARG_TYPE");
  auto library = std::make_shared<Library>();
  library->state = state;
  if (count == 2 && !args[1]->IsUndefined()) {
    if (!args[0]->IsNull() || text(js, args[1]) != "executable")
      fail(js, "Invalid library scope");
    library->lookup = RTLD_MAIN_ONLY;
  } else if (!args[0]->IsNull()) {
    const auto path = text(js, args[0]);
    auto* resolved = ::realpath(path.c_str(), nullptr);
    const std::string key = resolved ? resolved : path;
    std::free(resolved);
    for (const auto& image : state->ownedImages)
      if (image->shared->key == key) {
        library->image = image;
        break;
      }
    if (!library->image) {
      auto image = std::make_shared<Image>();
      {
        std::lock_guard<std::mutex> lock(imagesMutex);
        auto found = images.find(key);
        if (found != images.end()) image->shared = found->second.lock();
      }
      if (!image->shared) {
        auto loaded = std::make_shared<SharedImage>();
        loaded->key = key;
        // Loading/unloading can run native constructors; never hold the cache
        // lock.
        loaded->handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!loaded->handle) {
          const char* error = ::dlerror();
          fail(js,
               "Cannot load FFI library " + path +
                   " (file does not exist or loader rejected it): " +
                   (error ? error : "unknown loader error"),
               "ERR_FFI_CALL_FAILED");
        }
        {
          std::lock_guard<std::mutex> lock(imagesMutex);
          auto& cached = images[key];
          image->shared = cached.lock();
          if (!image->shared) {
            cached = loaded;
            image->shared = loaded;
          }
        }
      }
      library->image = image;
      state->ownedImages.push_back(std::move(image));
    }
    library->lookup = library->image->shared->handle;
  }
  auto api = v8::Object::New(js.isolate);
  for (const char* name :
       {"check", "close", "getFunction", "bindFunction", "getSymbol",
        "providesSymbol", "handle", "registerCallback", "unregisterCallback",
        "refCallback", "unrefCallback"}) {
    setValue(
        js, api, name,
        flax::hostFunction(
            js, name, 0,
            [runtime, state, library, name,
             &js](const flax::V8Info& args) -> flax::V8Value {
              const size_t count = args.Length();
              std::optional<Entry> entry;
              if (runtime) entry.emplace(runtime);
              std::string operation(name);
              if (operation == "close") {
                if (count) fail(js, "close expects no arguments");
                closeLibrary(js, *state, *library);
                state->sweep();
                return v8::Undefined(js.isolate);
              }
              checkOpen(js, *state, *library);
              if (operation == "getFunction" || operation == "bindFunction") {
                if (count != 2)
                  fail(js, "Expected function name/address and signature");
                auto binding = prepare(js, library, args[1]);
                binding->name = operation == "getFunction" ? text(js, args[0])
                                                           : "nativeFunction";
                binding->address = operation == "getFunction"
                                       ? symbol(js, library, binding->name)
                                       : pointer(js, args[0]);
                if (!binding->address)
                  fail(js, "Cannot bind a null function pointer");
                checkOpen(js, *state, *library);
                return callable(runtime, js, state, binding);
              }
              if (operation == "getSymbol" || operation == "providesSymbol") {
                if (count != 1) fail(js, "getSymbol expects one name");
                auto address = symbol(js, library, text(js, args[0]),
                                      operation == "getSymbol");
                return operation == "getSymbol"
                           ? wrapPointer(js, address)
                           : jsValue(js, address != nullptr);
              }
              if (operation == "handle")
                return wrapPointer(js, library->lookup);
              if (operation.find("Callback") != std::string::npos)
                return callbackOperation(js, state, library, operation, args,
                                         count);
              if (count) fail(js, "check expects no arguments");
              return v8::Undefined(js.isolate);
            }));
  }
  state->libraries.push_back(library);
  return api;
}
void installGlobals(FlaxRuntime* runtime, flax::V8Session& js,
                    const std::shared_ptr<State>& state) {
  state->js = &js;
  installMemory(runtime, js, state);
  installCalls(js, state);
  installNativeWebGpuCommands(runtime, js, state);
  setValue(js, js.getContextLocal()->Global(), "__flaxFfiDlopen",
           flax::hostFunction(js, "DynamicLibrary", 1,
                              [runtime, state,
                               &js](const flax::V8Info& args) -> flax::V8Value {
                                const size_t count = args.Length();
                                std::optional<Entry> entry;
                                if (runtime) entry.emplace(runtime);
                                return open(runtime, js, state, args, count);
                              }));
}
void State::wake() {
  auto nativePort = port.load();
  if (nativePort != ILLEGAL_PORT && !closed && !wakePending.exchange(true)) {
    Dart_CObject message{};
    message.type = Dart_CObject_kNull;
    if (!Dart_PostCObject(nativePort, &message)) wakePending = false;
#if defined(FLAX_FFI_TESTING)
    else
      ++postedWakeups;
#endif
  }
}
void State::sweep(size_t limit, bool finishAll, bool detachPeers) {
  if (sweeping) return;
  sweeping = true;
#if defined(FLAX_FFI_TESTING)
  uint64_t completed = 0;
#endif
  try {
    for (size_t turn = 0; turn < limit; ++turn) {
      uint64_t id;
      if (finishAll) {
        if (finalizers.empty()) break;
        id = finalizers.begin()->first;
      } else {
        std::lock_guard<std::mutex> lock(queueMutex);
        if (readyFinalizers.empty()) break;
        id = readyFinalizers.front();
        readyFinalizers.pop_front();
      }
      auto found = finalizers.find(id);
      if (found == finalizers.end())
        continue;  // A successful detach consumed it.
      auto record = found->second;
      try {
        record->releasePeer(*js, detachPeers);
      } catch (...) {
        std::lock_guard<std::mutex> lock(queueMutex);
        readyFinalizers.push_front(id);
        throw;
      }
      finalizers.erase(id);
      record->finish();
#if defined(FLAX_FFI_TESTING)
      ++completed;
#endif
    }
    if (metadataDirty.exchange(false)) {
      std::erase_if(libraries,
                    [](const auto& entry) { return entry.expired(); });
      std::erase_if(bindings,
                    [](const auto& entry) { return entry.second.expired(); });
      // GC only drops references; loader handles are released on the owner
      // thread.
      std::erase_if(ownedImages,
                    [](const auto& image) { return image.use_count() == 1; });
    }
    sweeping = false;
  } catch (...) {
    sweeping = false;
    wake();
    throw;
  }
#if defined(FLAX_FFI_TESTING)
  if (limit != std::numeric_limits<size_t>::max()) {
    auto previous = largestCleanupBatch.load();
    while (previous < completed &&
           !largestCleanupBatch.compare_exchange_weak(previous, completed)) {
    }
  }
#endif
  std::lock_guard<std::mutex> lock(queueMutex);
  if (!readyFinalizers.empty() || metadataDirty) wake();
}
void State::checkpoint() {
  // Clear before draining so a concurrent producer can schedule the next turn.
  wakePending = false;
  if (runtime && runtime->detached && retiring) {
    retire(false);
    return;
  }
  try {
    if (!retiring) drain(*js);
    sweep();
  } catch (...) {
    std::lock_guard<std::mutex> lock(queueMutex);
    if (!readyFinalizers.empty() || metadataDirty) wake();
    throw;
  }
}
void State::close() {
  if (executingCallback && executingCallback->state.lock().get() == this)
    throw BridgeError(FLAX_STATE_ERROR,
                      "FFI retirement is waiting for an active callback");
  if (ownerCalls)
    throw BridgeError(FLAX_STATE_ERROR,
                      "FFI retirement is waiting for an owner call");
  if (!asyncCalls.empty()) {
    retiring = true;
    closing = true;
    cancelDeliveries();
    for (auto& [address, callback] : callbacks) callback->stopProducer();
    for (auto& call : asyncCalls) call->cancelled = true;
    for (auto& call : asyncCalls) {
      call->worker.join();
      call->discardResult();
      --call->binding->library->active;
      if (call->discard) --call->discard->library->active;
    }
    asyncCalls.clear();
  }
  for (auto& entry : libraries)
    if (auto lib = entry.lock())
      if (lib->active)
        throw BridgeError(FLAX_STATE_ERROR,
                          "FFI retirement is waiting for active calls");
  if (!retire(false))
    throw BridgeError(FLAX_STATE_ERROR,
                      "FFI retirement is waiting for active callbacks");
}
bool State::retire(bool reportCallbackErrors) {
  wakePending = false;
  closing = true;
  cancelDeliveries();
  if (sweeping || ownerCalls ||
      (executingCallback && executingCallback->state.lock().get() == this))
    return false;
  const bool detached = runtime && runtime->detached;
  if (detached) retiring = true;
  // Stop producers before waiting: an active call may itself wait for
  // stop/join.
  for (auto& [address, callback] : callbacks) callback->stopProducer();
  if (!asyncCalls.empty()) {
    if (detached) {
      for (auto& call : asyncCalls) call->cancelled = true;
      for (auto it = asyncCalls.begin(); it != asyncCalls.end();) {
        auto& call = *it;
        if (!call->done) {
          ++it;
          continue;
        }
        call->worker.join();
        call->discardResult();
        --call->binding->library->active;
        if (call->discard) --call->discard->library->active;
        it = asyncCalls.erase(it);
      }
      if (!asyncCalls.empty()) return false;
    } else {
      const auto pending = asyncCalls.size();
      completeCalls(*js);
      // Promise settlements must run before finalizers and VM destruction.
      if (asyncCalls.size() != pending) wake();
      return false;
    }
  }
  retiring = true;
  for (auto& entry : libraries)
    if (auto library = entry.lock())
      if (library->active) return false;
  for (auto& [address, callback] : callbacks)
    if (callback->active) return false;
  if (reportCallbackErrors && !detached) {
    try {
      drain(*js);
    } catch (...) {
      // Reporting must schedule another retirement turn so close can finish.
      wake();
      throw;
    }
  }
  sweep(reportCallbackErrors ? 128 : std::numeric_limits<size_t>::max(), true,
        !detached);
  if (!finalizers.empty()) {
    wake();
    return false;
  }
  closed = true;
  port = ILLEGAL_PORT;
  {
    std::lock_guard<std::mutex> lock(queueMutex);
    messages.clear();
    readyFinalizers.clear();
  }
  callbacks.clear();
  bindings.clear();
  for (auto& entry : libraries)
    if (auto lib = entry.lock()) {
      lib->closed = true;
      lib->image.reset();
    }
  libraries.clear();
  addressLibrary->closed = true;
  byteView.Reset();
  uint8View.Reset();
  attachFinalizer.Reset();
  detachFinalizer.Reset();
  // Closed factories can outlive FFI retirement until runtime destruction.
  for (auto& image : ownedImages) image->shared.reset();
  ownedImages.clear();
  return true;
}
}  // namespace ffi_dlopen

bool flaxFfiExperimentInstalled(FlaxRuntime* runtime) {
  std::lock_guard<std::mutex> lock(ffi_dlopen::statesMutex);
  return ffi_dlopen::states.count(runtime) != 0;
}
void flaxFfiExperimentShutdown(FlaxRuntime* runtime) {
  std::shared_ptr<ffi_dlopen::State> state;
  {
    std::lock_guard<std::mutex> lock(ffi_dlopen::statesMutex);
    auto found = ffi_dlopen::states.find(runtime);
    if (found == ffi_dlopen::states.end()) return;
    state = found->second;
  }
  state->close();
  std::lock_guard<std::mutex> lock(ffi_dlopen::statesMutex);
  ffi_dlopen::states.erase(runtime);
}
extern "C" __attribute__((visibility("default"))) int32_t
flax_ffi_dlopen_install(FlaxRuntime* runtime, FlaxError* error) {
  return enter(runtime, error, [&] {
    auto state = std::make_shared<ffi_dlopen::State>();
    state->runtime = runtime;
    {
      std::lock_guard<std::mutex> lock(ffi_dlopen::statesMutex);
      if (!ffi_dlopen::states.emplace(runtime, state).second)
        throw BridgeError(FLAX_STATE_ERROR, "dlopen FFI already installed");
    }
    try {
      auto& js = *runtime->js;
      ffi_dlopen::installGlobals(runtime, js, state);
    } catch (...) {
      flaxFfiExperimentShutdown(runtime);
      throw;
    }
  });
}
extern "C" __attribute__((visibility("default"))) int32_t
flax_ffi_dlopen_close(FlaxRuntime* runtime, FlaxError* error) {
  return enter(runtime, error, [&] { flaxFfiExperimentShutdown(runtime); });
}
extern "C" __attribute__((visibility("default"))) int32_t
flax_ffi_dlopen_checkpoint(FlaxRuntime* runtime, int64_t port,
                           FlaxError* error) {
  return enter(runtime, error, [&] {
    std::shared_ptr<ffi_dlopen::State> state;
    {
      std::lock_guard<std::mutex> lock(ffi_dlopen::statesMutex);
      state = ffi_dlopen::states.at(runtime);
    }
    state->port = port;
    state->checkpoint();
  });
}
namespace {
int32_t installFfi(FlaxRuntime* runtime, int64_t port, FlaxError* error) {
  const auto status = flax_ffi_dlopen_install(runtime, error);
  if (status != FLAX_OK) return status;
  std::lock_guard<std::mutex> lock(ffi_dlopen::statesMutex);
  ffi_dlopen::states.at(runtime)->port = port;
  return FLAX_OK;
}
int32_t checkpointFfi(FlaxRuntime* runtime, FlaxError* error) {
  return enter(runtime, error, [&] {
    std::shared_ptr<ffi_dlopen::State> state;
    {
      std::lock_guard<std::mutex> lock(ffi_dlopen::statesMutex);
      auto found = ffi_dlopen::states.find(runtime);
      if (found == ffi_dlopen::states.end()) return;
      state = found->second;
    }
    state->checkpoint();
  });
}
int32_t retireFfi(FlaxRuntime* runtime, uint8_t* complete, FlaxError* error) {
  return enter(runtime, error, [&] {
    if (!complete)
      throw BridgeError(FLAX_ARGUMENT_ERROR, "Expected retirement result");
    std::shared_ptr<ffi_dlopen::State> state;
    {
      std::lock_guard<std::mutex> lock(ffi_dlopen::statesMutex);
      auto found = ffi_dlopen::states.find(runtime);
      if (found == ffi_dlopen::states.end()) {
        *complete = 1;
        return;
      }
      state = found->second;
    }
    *complete = state->retire(true);
    if (*complete) {
      std::lock_guard<std::mutex> lock(ffi_dlopen::statesMutex);
      ffi_dlopen::states.erase(runtime);
    }
  });
}
const FlaxEngineFfiApi ffiApi{FLAX_ENGINE_FFI_VERSION, sizeof(FlaxEngineFfiApi),
                              installFfi, checkpointFfi, retireFfi};
}  // namespace
extern "C" __attribute__((visibility("default"))) const FlaxEngineFfiApi*
flax_engine_get_ffi_api(uint32_t version) {
  return version == FLAX_ENGINE_FFI_VERSION ? &ffiApi : nullptr;
}

#if defined(FLAX_FFI_TESTING)
#include "test-controls.inc"
#endif
