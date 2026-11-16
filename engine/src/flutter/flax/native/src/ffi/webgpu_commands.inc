// JS peers and finalizers own Dawn handles; command metadata only borrows them.
enum NativeWebGpuCommand {
  kWebGpuWriteBuffer,
  kWebGpuSetPipeline,
  kWebGpuSetBindGroup,
  kWebGpuSetVertexBuffer,
  kWebGpuSetIndexBuffer,
  kWebGpuDraw,
  kWebGpuDrawIndexed,
  kWebGpuCommandCount,
};
enum NativeWebGpuResourceKind {
  kWebGpuQueue,
  kWebGpuRenderPassEncoder,
  kWebGpuBuffer,
  kWebGpuRenderPipeline,
  kWebGpuBindGroup,
  kWebGpuCommandEncoder,
  kWebGpuTextureView,
  kWebGpuResourceCount,
};
const char nativeWebGpuPeerTag = 0;
const char* nativeWebGpuCommandNames[] = {
    "writeBuffer",    "setPipeline", "setBindGroup", "setVertexBuffer",
    "setIndexBuffer", "draw",        "drawIndexed"};
struct NativeWebGpuCommands;
struct NativeWebGpuPeer {
  std::shared_ptr<NativeWebGpuCommands> owner;
  NativeWebGpuResourceKind kind;
  void* handle;
  bool bindingReady = false;
};
// Native BufferSource reads use V8 internal slots, not mutable JS properties.
struct NativeWebGpuCommands {
  FlaxRuntime* runtime;
  flax::V8Session& js;
  std::shared_ptr<State> state;
  std::array<std::shared_ptr<Binding>, kWebGpuCommandCount> bindings;
  std::array<v8::Global<v8::Function>, kWebGpuCommandCount> originals;
  v8::Global<v8::Private> mappedKey;
  v8::Global<v8::String> uint16Name, uint32Name;
  uint32_t index16, index32;
  std::shared_ptr<Binding> beginBinding;
  v8::Global<v8::Function> beginResource;
  v8::Global<v8::Object> arrayPrototype, arrayIteratorPrototype;
  v8::Global<v8::Function> arrayValues, arrayNext;
  bool live = true;
  NativeWebGpuCommands(FlaxRuntime* runtime,
                       flax::V8Session& js,
                       std::shared_ptr<State> state)
      : runtime(runtime), js(js), state(std::move(state)) {
    uint16Name.Reset(js.isolate, flax::str(js, "uint16"));
    uint32Name.Reset(js.isolate, flax::str(js, "uint32"));
    mappedKey.Reset(
        js.isolate,
        v8::Private::ForApi(js.isolate, flax::str(js, "flax.webgpu.mapping")));
  }
};
std::shared_ptr<NativeWebGpuPeer> webGpuPeer(NativeWebGpuCommands& owner,
                                             flax::V8Value value,
                                             NativeWebGpuResourceKind kind) {
  if (!owner.live || !value->IsObject() || value->IsProxy())
    return {};
  auto peer = std::static_pointer_cast<NativeWebGpuPeer>(flax::getNativeState(
      owner.js, value.As<v8::Object>(), &nativeWebGpuPeerTag));
  return peer && peer->owner.get() == &owner && peer->kind == kind ? peer
                                                                   : nullptr;
}
bool webGpuInteger(flax::V8Value value,
                   uint64_t& result,
                   uint64_t maximum = 9007199254740991ULL) {
  if (!value->IsNumber())
    return false;
  const double number = value.As<v8::Number>()->Value();
  if (!std::isfinite(number) || number < 0 || number > maximum ||
      std::floor(number) != number)
    return false;
  result = static_cast<uint64_t>(number);
  return true;
}
bool webGpuIntegerOrDefault(const flax::V8Info& args,
                            int index,
                            uint64_t& result,
                            uint64_t fallback,
                            uint64_t maximum) {
  if (args[index]->IsUndefined()) {
    result = fallback;
    return true;
  }
  return webGpuInteger(args[index], result, maximum);
}
bool webGpuBytes(NativeWebGpuCommands& owner,
                 flax::V8Value data,
                 uint64_t at,
                 std::optional<uint64_t> count,
                 std::shared_ptr<v8::BackingStore>& storage,
                 const void*& address,
                 uint64_t& size) {
  const bool bufferInput = data->IsArrayBuffer();
  if (!bufferInput && !data->IsTypedArray())
    return false;
  v8::Local<v8::ArrayBuffer> buffer;
  size_t base = 0, bytes = 0, unit = 1;
  if (bufferInput)
    buffer = data.As<v8::ArrayBuffer>();
  else {
    if (data->IsInt8Array() || data->IsUint8Array() ||
        data->IsUint8ClampedArray())
      unit = 1;
    else if (data->IsInt16Array() || data->IsUint16Array() ||
             data->IsFloat16Array())
      unit = 2;
    else if (data->IsInt32Array() || data->IsUint32Array() ||
             data->IsFloat32Array())
      unit = 4;
    else if (data->IsFloat64Array() || data->IsBigInt64Array() ||
             data->IsBigUint64Array())
      unit = 8;
    else
      return false;
    buffer = data.As<v8::TypedArray>()->Buffer();
  }
  // TypedArray::Buffer can hold a SAB. Reject before any ArrayBuffer-only API.
  if (!buffer->IsArrayBuffer() || buffer->WasDetached() ||
      !buffer->IsDetachable() ||
      buffer
          ->HasPrivate(owner.js.getContextLocal(),
                       owner.mappedKey.Get(owner.js.isolate))
          .FromMaybe(true))
    return false;
  storage = buffer->GetBackingStore();
  if (storage->IsShared() || storage->IsResizableByUserJavaScript() ||
      storage->IsImmutable())
    return false;
  if (bufferInput)
    bytes = buffer->ByteLength();
  else {
    auto array = data.As<v8::TypedArray>();
    bytes = array->ByteLength();
    base = array->ByteOffset();
  }
  if (base > storage->ByteLength() || bytes > storage->ByteLength() - base ||
      at > bytes / unit)
    return false;
  const size_t offset = static_cast<size_t>(at) * unit;
  if (count && *count > (bytes - offset) / unit)
    return false;
  size = count ? *count * unit : bytes - offset;
  if (size % 4 != 0)
    return false;
  auto* start = static_cast<const uint8_t*>(storage->Data());
  address = base + offset ? start + base + offset : start;
  return true;
}
flax::V8Value webGpuFallback(NativeWebGpuCommands& owner,
                             NativeWebGpuCommand command,
                             const flax::V8Info& args) {
  std::vector<flax::V8Value> values;
  values.reserve(args.Length());
  for (int i = 0; i < args.Length(); ++i)
    values.push_back(args[i]);
  return local(owner.originals[command]
                   .Get(owner.js.isolate)
                   ->Call(owner.js.getContextLocal(), args.This(),
                          values.size(), values.data()));
}
flax::V8Value invokeWebGpuCommand(NativeWebGpuCommands& owner,
                                  NativeWebGpuCommand command,
                                  const flax::V8Info& args) {
  auto receiver = webGpuPeer(
      owner, args.This(),
      command == kWebGpuWriteBuffer ? kWebGpuQueue : kWebGpuRenderPassEncoder);
  if (!receiver)
    return webGpuFallback(owner, command, args);
  std::shared_ptr<NativeWebGpuPeer> resource;
  std::shared_ptr<v8::BackingStore> storage;
  uint64_t a = 0, b = 0, c = 0, d = 0, e = 0;
  int32_t signedBase = 0;
  const void* bytes = nullptr;
  bool valid = false;
  switch (command) {
    case kWebGpuWriteBuffer: {
      resource = webGpuPeer(owner, args[0], kWebGpuBuffer);
      uint64_t at = 0, count = 0;
      std::optional<uint64_t> length;
      valid = args.Length() >= 3 && resource && webGpuInteger(args[1], a) &&
              webGpuIntegerOrDefault(args, 3, at, 0, 9007199254740991ULL);
      if (!args[4]->IsUndefined()) {
        valid = valid && webGpuInteger(args[4], count);
        length = count;
      }
      valid =
          valid && webGpuBytes(owner, args[2], at, length, storage, bytes, b);
      break;
    }
    case kWebGpuSetPipeline:
      resource = webGpuPeer(owner, args[0], kWebGpuRenderPipeline);
      valid = args.Length() >= 1 && resource;
      break;
    case kWebGpuSetBindGroup:
      if (!args[1]->IsNullOrUndefined())
        resource = webGpuPeer(owner, args[1], kWebGpuBindGroup);
      valid = args.Length() >= 2 && args.Length() <= 3 &&
              args[2]->IsUndefined() && webGpuInteger(args[0], a, UINT32_MAX) &&
              (args[1]->IsNullOrUndefined() ||
               (resource && resource->bindingReady));
      break;
    case kWebGpuSetVertexBuffer:
      if (!args[1]->IsNullOrUndefined())
        resource = webGpuPeer(owner, args[1], kWebGpuBuffer);
      valid = args.Length() >= 2 && webGpuInteger(args[0], a, UINT32_MAX) &&
              (args[1]->IsNullOrUndefined() || resource) &&
              webGpuIntegerOrDefault(args, 2, b, 0, 9007199254740991ULL) &&
              webGpuIntegerOrDefault(args, 3, c, resource ? UINT64_MAX : 0,
                                     9007199254740991ULL);
      break;
    case kWebGpuSetIndexBuffer:
      resource = webGpuPeer(owner, args[0], kWebGpuBuffer);
      if (args[1]->StrictEquals(owner.uint16Name.Get(owner.js.isolate)))
        a = owner.index16;
      else if (args[1]->StrictEquals(owner.uint32Name.Get(owner.js.isolate)))
        a = owner.index32;
      else
        break;
      valid =
          args.Length() >= 2 && resource &&
          webGpuIntegerOrDefault(args, 2, b, 0, 9007199254740991ULL) &&
          webGpuIntegerOrDefault(args, 3, c, UINT64_MAX, 9007199254740991ULL);
      break;
    case kWebGpuDraw:
    case kWebGpuDrawIndexed:
      valid = args.Length() >= 1 && webGpuInteger(args[0], a, UINT32_MAX) &&
              webGpuIntegerOrDefault(args, 1, b, 1, UINT32_MAX) &&
              webGpuIntegerOrDefault(args, 2, c, 0, UINT32_MAX);
      if (command == kWebGpuDraw)
        valid = valid && webGpuIntegerOrDefault(args, 3, d, 0, UINT32_MAX);
      else {
        if (!args[3]->IsUndefined()) {
          if (!args[3]->IsNumber())
            valid = false;
          else {
            const double number = args[3].As<v8::Number>()->Value();
            if (!std::isfinite(number) || std::floor(number) != number ||
                number < INT32_MIN || number > INT32_MAX)
              valid = false;
            else
              signedBase = static_cast<int32_t>(number);
          }
        }
        valid = valid && webGpuIntegerOrDefault(args, 4, e, 0, UINT32_MAX);
      }
      break;
    case kWebGpuCommandCount:
      break;
  }
  if (!valid)
    return webGpuFallback(owner, command, args);
  std::optional<Entry> entry;
  if (owner.runtime)
    entry.emplace(owner.runtime);
  auto& state = *owner.state;
  auto& binding = *owner.bindings[command];
  checkOpen(owner.js, state, *binding.library);
  auto savedError = std::move(state.callbackError);
  state.callbackError.clear();
  ++binding.library->active;
  ++calls;
  OwnerCall ownerCall(state);
  state.cancelDeliveries();
  void* handle = resource ? resource->handle : nullptr;
  switch (command) {
    case kWebGpuWriteBuffer:
      reinterpret_cast<void (*)(void*, void*, uint64_t, const void*, uint64_t)>(
          binding.address)(receiver->handle, handle, a, bytes, b);
      break;
    case kWebGpuSetPipeline:
      reinterpret_cast<void (*)(void*, void*)>(binding.address)(
          receiver->handle, handle);
      break;
    case kWebGpuSetBindGroup:
      reinterpret_cast<void (*)(void*, uint32_t, void*, uint64_t,
                                const uint32_t*)>(binding.address)(
          receiver->handle, a, handle, 0, nullptr);
      break;
    case kWebGpuSetVertexBuffer:
      reinterpret_cast<void (*)(void*, uint32_t, void*, uint64_t, uint64_t)>(
          binding.address)(receiver->handle, a, handle, b, c);
      break;
    case kWebGpuSetIndexBuffer:
      reinterpret_cast<void (*)(void*, void*, uint32_t, uint64_t, uint64_t)>(
          binding.address)(receiver->handle, handle, a, b, c);
      break;
    case kWebGpuDraw:
      reinterpret_cast<void (*)(void*, uint32_t, uint32_t, uint32_t, uint32_t)>(
          binding.address)(receiver->handle, a, b, c, d);
      break;
    case kWebGpuDrawIndexed:
      reinterpret_cast<void (*)(void*, uint32_t, uint32_t, uint32_t, int32_t,
                                uint32_t)>(binding.address)(
          receiver->handle, a, b, c, signedBase, e);
      break;
    case kWebGpuCommandCount:
      break;
  }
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
    fail(owner.js, callbackError, "ERR_FFI_CALLBACK_FAILED");
  if (!owner.runtime)
    state.drain(owner.js);
  return v8::Undefined(owner.js.isolate);
}

// Private, one-API experiment. Preflight never performs normal input
// Get/coercion.
bool beginOrdinary(flax::V8Value value) {
  if (!value->IsObject() || value->IsProxy() || value->IsFunction() ||
      value->IsArrayBufferView() || value->IsArrayBuffer() || value->IsDate() ||
      value->IsRegExp() || value->IsMap() || value->IsSet() ||
      value->IsPromise() || value->IsNativeError() ||
      value->IsModuleNamespaceObject())
    return false;
  auto o = value.As<v8::Object>();
  return !o->IsApiWrapper() && !o->HasNamedLookupInterceptor() &&
         !o->HasIndexedLookupInterceptor() && o->InternalFieldCount() == 0;
}
bool beginOwn(flax::V8Session& js, v8::Local<v8::Object> o,
              v8::Local<v8::Name> key, flax::V8Value& result) {
  // Native AccessorInfo can run its getter during descriptor materialization.
  // Reject every own ACCESSOR before retaining the original descriptor guard.
  const auto accessor =
      o->HasRealNamedCallbackProperty(js.getContextLocal(), key);
  if (accessor.IsNothing()) throw flax::V8PendingException{};
  if (accessor.FromJust()) return false;
  v8::Local<v8::Value> descriptor;
  if (!o->GetOwnPropertyDescriptor(js.getContextLocal(), key)
           .ToLocal(&descriptor) ||
      !descriptor->IsObject())
    return false;
  auto d = descriptor.As<v8::Object>();
  if (!d->HasOwnProperty(js.getContextLocal(), flax::str(js, "value"))
           .FromMaybe(false))
    return false;
  return d->Get(js.getContextLocal(), flax::str(js, "value")).ToLocal(&result);
}
bool beginField(flax::V8Session& js, v8::Local<v8::Object> o, const char* key,
                flax::V8Value& result) {
  // Reject OWN accessors before GetRealNamedProperty, which alone can invoke
  // getters. Keep array/iterator Name-key checks in beginOwn unchanged.
  const auto context = js.getContextLocal();
  const auto name = flax::str(js, key);
  const auto own = o->HasRealNamedProperty(context, name);
  if (own.IsNothing()) throw flax::V8PendingException{};
  if (!own.FromJust()) return false;
  const auto accessor = o->HasRealNamedCallbackProperty(context, name);
  if (accessor.IsNothing()) throw flax::V8PendingException{};
  if (accessor.FromJust()) return false;
  result = flax::local(o->GetRealNamedProperty(context, name));
  return true;
}
bool beginNoIterator(flax::V8Session& js, v8::Local<v8::Object> o) {
  auto symbol = v8::Symbol::GetIterator(js.isolate);
  for (unsigned n = 0; n < 16; ++n) {
    if (!beginOrdinary(o)) return false;
    auto has = o->HasOwnProperty(js.getContextLocal(), symbol);
    if (has.IsNothing()) return false;
    if (has.FromJust()) {
      flax::V8Value value;
      return beginOwn(js, o, symbol, value) && value->IsNullOrUndefined();
    }
    auto proto = o->GetPrototype();
    if (proto->IsNull()) return true;
    if (!proto->IsObject()) return false;
    o = proto.As<v8::Object>();
  }
  return false;
}
bool beginArray(NativeWebGpuCommands& owner, flax::V8Value value,
                std::vector<flax::V8Value>& values, unsigned min,
                unsigned max) {
  if (!value->IsArray() || !beginOrdinary(value)) return false;
  auto a = value.As<v8::Array>();
  auto& js = owner.js;
  if (a->Length() < min || a->Length() > max ||
      !a->GetPrototype()->StrictEquals(owner.arrayPrototype.Get(js.isolate)))
    return false;
  auto symbol = v8::Symbol::GetIterator(js.isolate);
  flax::V8Value iterator;
  const bool own =
      a->HasOwnProperty(js.getContextLocal(), symbol).FromMaybe(true);
  if (!beginOwn(js,
                own ? a.As<v8::Object>() : owner.arrayPrototype.Get(js.isolate),
                symbol, iterator) ||
      !iterator->StrictEquals(owner.arrayValues.Get(js.isolate)))
    return false;
  flax::V8Value next;
  if (!beginOwn(js, owner.arrayIteratorPrototype.Get(js.isolate),
                flax::str(js, "next"), next) ||
      !next->StrictEquals(owner.arrayNext.Get(js.isolate)))
    return false;
  values.reserve(a->Length());
  for (uint32_t i = 0; i < a->Length(); ++i) {
    flax::V8Value item;
    if (!beginOwn(js, a, flax::str(js, std::to_string(i)), item)) return false;
    values.push_back(item);
  }
  return true;
}
void beginPut(flax::V8Session& js, v8::Local<v8::Object> o, const char* key,
              flax::V8Value v) {
  flax::check(
      o->CreateDataProperty(js.getContextLocal(), flax::str(js, key), v));
}
bool beginEnum(flax::V8Session& js, flax::V8Value value, bool load,
               uint32_t& out, bool optional = false) {
  if (optional && value->IsUndefined()) {
    out = 0;
    return true;
  }
  if (!value->IsString()) return false;
  if (value->StrictEquals(flax::str(js, load ? "load" : "store"))) {
    out = FLAX_BEGIN_LOAD_OR_STORE;
    return true;
  }
  if (value->StrictEquals(flax::str(js, load ? "clear" : "discard"))) {
    out = FLAX_BEGIN_CLEAR_OR_DISCARD;
    return true;
  }
  return false;
}
struct BeginColor {
  FlaxBeginPassColor packet{};
  v8::Local<v8::Object> canonical;
  flax::V8Value view, resolve;
};
flax::V8Value tryBeginRenderPass(NativeWebGpuCommands& owner,
                                 const flax::V8Info& args) {
  auto& js = owner.js;
  auto unsupported = [&]() -> flax::V8Value {
    return v8::Undefined(js.isolate);
  };
  auto receiver = webGpuPeer(owner, args[0], kWebGpuCommandEncoder);
  if (!owner.beginBinding || !receiver || !beginOrdinary(args[1]) ||
      args[1]->IsArray() || !beginOrdinary(args[2]))
    return unsupported();
  auto input = args[1].As<v8::Object>();
  auto output = args[2].As<v8::Object>();
  flax::V8Value label, colorsValue, depthValue, maximum, queries, timestamps;
  if (!beginField(js, input, "label", label) || !label->IsString() ||
      !beginField(js, input, "colorAttachments", colorsValue) ||
      !beginField(js, input, "depthStencilAttachment", depthValue) ||
      !beginField(js, input, "maxDrawCount", maximum) ||
      !beginField(js, input, "occlusionQuerySet", queries) ||
      !queries->IsUndefined() ||
      !beginField(js, input, "timestampWrites", timestamps) ||
      !timestamps->IsUndefined())
    return unsupported();
  if (!maximum->IsUndefined() &&
      (!maximum->IsNumber() || maximum.As<v8::Number>()->Value() != 50000000))
    return unsupported();
  // ASCII avoids USVString repair and UTF-8 replacement differences in this
  // bounded case.
  auto labelString = label.As<v8::String>();
  std::vector<uint16_t> labelUnits(labelString->Length());
  labelString->WriteV2(js.isolate, 0, labelUnits.size(), labelUnits.data());
  std::string labelBytes;
  labelBytes.reserve(labelUnits.size());
  for (auto c : labelUnits) {
    if (c > 127) return unsupported();
    labelBytes.push_back(static_cast<char>(c));
  }
  std::vector<flax::V8Value> colorInputs;
  if (!beginArray(owner, colorsValue, colorInputs, 1, 8)) return unsupported();
  std::vector<BeginColor> colors;
  colors.reserve(colorInputs.size());
  auto canonicalColors = v8::Array::New(js.isolate, colorInputs.size());
  for (size_t i = 0; i < colorInputs.size(); ++i) {
    auto item = colorInputs[i];
    if (!beginOrdinary(item) || item->IsArray()) return unsupported();
    auto object = item.As<v8::Object>();
    BeginColor c;
    c.canonical = v8::Object::New(js.isolate);
    flax::V8Value clear, slice, load, store;
    if (!beginField(js, object, "clearValue", clear) ||
        !beginField(js, object, "depthSlice", slice) || !slice->IsUndefined() ||
        !beginField(js, object, "loadOp", load) ||
        !beginField(js, object, "resolveTarget", c.resolve) ||
        !beginField(js, object, "storeOp", store) ||
        !beginField(js, object, "view", c.view))
      return unsupported();
    uint32_t l = 0, s = 0;
    if (!beginEnum(js, load, true, l) || !beginEnum(js, store, false, s) ||
        !webGpuPeer(owner, c.view, kWebGpuTextureView) ||
        (!c.resolve->IsUndefined() &&
         !webGpuPeer(owner, c.resolve, kWebGpuTextureView)))
      return unsupported();
    c.packet.loadOp = l;
    c.packet.storeOp = s;
    if (!clear->IsUndefined()) {
      std::array<double, 4> rgba;
      v8::Local<v8::Object> canonicalClear;
      if (clear->IsArray()) {
        std::vector<flax::V8Value> nums;
        if (!beginArray(owner, clear, nums, 4, 4)) return unsupported();
        auto a = v8::Array::New(js.isolate, 4);
        for (unsigned n = 0; n < 4; ++n) {
          if (!nums[n]->IsNumber() ||
              !std::isfinite(nums[n].As<v8::Number>()->Value()))
            return unsupported();
          rgba[n] = nums[n].As<v8::Number>()->Value();
          flax::check(a->CreateDataProperty(js.getContextLocal(), n, nums[n]));
        }
        canonicalClear = a;
      } else {
        if (!beginOrdinary(clear) ||
            !beginNoIterator(js, clear.As<v8::Object>()))
          return unsupported();
        canonicalClear = v8::Object::New(js.isolate);
        const char* names[] = {"a", "b", "g", "r"};
        for (unsigned n = 0; n < 4; ++n) {
          flax::V8Value number;
          if (!beginField(js, clear.As<v8::Object>(), names[n], number) ||
              !number->IsNumber() ||
              !std::isfinite(number.As<v8::Number>()->Value()))
            return unsupported();
          rgba[3 - n] = number.As<v8::Number>()->Value();
          beginPut(js, canonicalClear, names[n], number);
        }
      }
      std::copy(rgba.begin(), rgba.end(), c.packet.clearValue);
      c.packet.hasClearValue = 1;
      beginPut(js, c.canonical, "clearValue", canonicalClear);
    }
    beginPut(js, c.canonical, "loadOp", load);
    if (!c.resolve->IsUndefined())
      beginPut(js, c.canonical, "resolveTarget", c.resolve);
    beginPut(js, c.canonical, "storeOp", store);
    beginPut(js, c.canonical, "view", c.view);
    flax::check(canonicalColors->CreateDataProperty(js.getContextLocal(), i,
                                                    c.canonical));
    colors.push_back(c);
  }
  FlaxBeginPassDepth depth{};
  v8::Local<v8::Object> canonicalDepth;
  flax::V8Value depthView;
  if (!depthValue->IsUndefined()) {
    if (!beginOrdinary(depthValue) || depthValue->IsArray())
      return unsupported();
    auto object = depthValue.As<v8::Object>();
    canonicalDepth = v8::Object::New(js.isolate);
    const char* fields[] = {
        "depthClearValue", "depthLoadOp",       "depthReadOnly",
        "depthStoreOp",    "stencilClearValue", "stencilLoadOp",
        "stencilReadOnly", "stencilStoreOp",    "view"};
    std::array<flax::V8Value, 9> v;
    for (unsigned n = 0; n < 9; ++n)
      if (!beginField(js, object, fields[n], v[n])) return unsupported();
    if (!v[0]->IsUndefined()) {
      if (!v[0]->IsNumber()) return unsupported();
      float x = static_cast<float>(v[0].As<v8::Number>()->Value());
      if (!std::isfinite(x)) return unsupported();
      depth.depthClearValue = x;
      depth.hasDepthClearValue = 1;
      beginPut(js, canonicalDepth, fields[0], v8::Number::New(js.isolate, x));
    }
    uint32_t dl, ds, sl, ss;
    if (!beginEnum(js, v[1], true, dl, true) ||
        !beginEnum(js, v[3], false, ds, true) ||
        !beginEnum(js, v[5], true, sl, true) ||
        !beginEnum(js, v[7], false, ss, true))
      return unsupported();
    depth.depthLoadOp = dl;
    depth.depthStoreOp = ds;
    depth.stencilLoadOp = sl;
    depth.stencilStoreOp = ss;
    for (unsigned n : {2u, 6u}) {
      if (!v[n]->IsUndefined() && !v[n]->IsBoolean()) return unsupported();
      auto b = v8::Boolean::New(js.isolate, v[n]->IsTrue());
      beginPut(js, canonicalDepth, fields[n], b);
    }
    depth.depthReadOnly = v[2]->IsTrue();
    depth.stencilReadOnly = v[6]->IsTrue();
    uint64_t stencil = 0;
    if (!v[4]->IsUndefined() && !webGpuInteger(v[4], stencil, UINT32_MAX))
      return unsupported();
    depth.stencilClearValue = stencil;
    beginPut(js, canonicalDepth, fields[4],
             v8::Number::New(js.isolate, stencil));
    for (unsigned n : {1u, 3u, 5u, 7u})
      if (!v[n]->IsUndefined()) beginPut(js, canonicalDepth, fields[n], v[n]);
    depthView = v[8];
    if (!webGpuPeer(owner, depthView, kWebGpuTextureView)) return unsupported();
    beginPut(js, canonicalDepth, "view", depthView);
  }
  // Commit: all eligibility guards completed. Exceptions propagate; no replay
  // fallback.
  auto resource = [&](flax::V8Value value, unsigned phase) -> void* {
    flax::V8Value call[] = {value,
                            v8::Integer::NewFromUnsigned(js.isolate, phase)};
    auto result = local(
        owner.beginResource.Get(js.isolate)
            ->Call(js.getContextLocal(), v8::Undefined(js.isolate), 2, call));
    return pointer(js, result, true);
  };
  for (auto& c : colors) {
    if (!c.resolve->IsUndefined()) resource(c.resolve, 0);
    resource(c.view, 0);
  }
  if (!depthValue->IsUndefined()) resource(depthView, 0);
  // Preserve the original packer's resource-validation order too.
  std::vector<FlaxBeginPassColor> nativeColors;
  nativeColors.reserve(colors.size());
  for (auto& c : colors) {
    c.packet.view = resource(c.view, 1);
    if (!c.resolve->IsUndefined())
      c.packet.resolveTarget = resource(c.resolve, 1);
    nativeColors.push_back(c.packet);
  }
  if (!depthValue->IsUndefined()) depth.view = resource(depthView, 1);
  beginPut(js, output, "label", label);
  beginPut(js, output, "colorAttachments", canonicalColors);
  if (!depthValue->IsUndefined())
    beginPut(js, output, "depthStencilAttachment", canonicalDepth);
  beginPut(js, output, "maxDrawCount", v8::Number::New(js.isolate, 50000000));
  FlaxBeginPass packet{};
  packet.version = FLAX_BEGIN_PASS_VERSION;
  packet.size = sizeof(packet);
  packet.encoder = receiver->handle;
  packet.label = labelBytes.data();
  packet.labelLength = labelBytes.size();
  packet.colorCount = nativeColors.size();
  packet.colors = nativeColors.data();
  if (!depthValue->IsUndefined()) packet.depth = &depth;
  std::optional<Entry> entry;
  if (owner.runtime) entry.emplace(owner.runtime);
  auto& state = *owner.state;
  auto& binding = *owner.beginBinding;
  checkOpen(js, state, *binding.library);
  auto savedError = std::move(state.callbackError);
  state.callbackError.clear();
  ++binding.library->active;
  ++calls;
  OwnerCall ownerCall(state);
  state.cancelDeliveries();
  auto result = reinterpret_cast<void* (*)(const FlaxBeginPass*)>(
      binding.address)(&packet);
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
  if (!owner.runtime) state.drain(js);
  return v8::BigInt::NewFromUnsigned(js.isolate,
                                     reinterpret_cast<uintptr_t>(result));
}

void installNativeWebGpuCommands(FlaxRuntime* runtime, flax::V8Session& js,
                                 const std::shared_ptr<State>& state) {
  auto memory = flax::asObject(
      js, flax::get(js, js.getContextLocal()->Global(), "__flaxFfiMemory"));
  // Capture before host/user scripts. Actual Array intrinsics come from V8.
  auto intrinsicTemplate = v8::ObjectTemplate::New(js.isolate);
  intrinsicTemplate->SetIntrinsicDataProperty(flax::str(js, "values"),
                                              v8::kArrayProto_values);
  intrinsicTemplate->SetIntrinsicDataProperty(flax::str(js, "prototype"),
                                              v8::kArrayPrototype);
  auto intrinsic = local(intrinsicTemplate->NewInstance(js.getContextLocal()));
  auto values = flax::asFunction(js, flax::get(js, intrinsic, "values"));
  auto arrayPrototype =
      flax::asObject(js, flax::get(js, intrinsic, "prototype"));
  auto array = v8::Array::New(js.isolate);
  auto iterator = local(values->Call(js.getContextLocal(), array, 0, nullptr))
                      .As<v8::Object>();
  auto iteratorPrototype = iterator->GetPrototype().As<v8::Object>();
  flax::V8Value next;
  if (!beginOwn(js, iteratorPrototype, flax::str(js, "next"), next) ||
      !next->IsFunction())
    fail(js, "Missing intrinsic Array iterator");
  struct BeginIntrinsics {
    v8::Global<v8::Object> prototype, iteratorPrototype;
    v8::Global<v8::Function> values, next;
  };
  auto intrinsics = std::make_shared<BeginIntrinsics>();
  intrinsics->prototype.Reset(js.isolate, arrayPrototype);
  intrinsics->iteratorPrototype.Reset(js.isolate, iteratorPrototype);
  intrinsics->values.Reset(js.isolate, values);
  intrinsics->next.Reset(js.isolate, next.As<v8::Function>());
  setValue(
      js, memory, "installWebGpuCommands",
      flax::hostFunction(
          js, "installWebGpuCommands", 5,
          [runtime, state, &js,
           intrinsics](const flax::V8Info& args) -> flax::V8Value {
            std::optional<Entry> entry;
            if (runtime) entry.emplace(runtime);
            if (args.Length() != 5 || !args[0]->IsObject() ||
                !args[1]->IsObject() || !args[2]->IsArray())
              fail(js, "Invalid WebGPU command installation");
            auto owner =
                std::make_shared<NativeWebGpuCommands>(runtime, js, state);
            owner->arrayPrototype.Reset(js.isolate,
                                        intrinsics->prototype.Get(js.isolate));
            owner->arrayIteratorPrototype.Reset(
                js.isolate, intrinsics->iteratorPrototype.Get(js.isolate));
            owner->arrayValues.Reset(js.isolate,
                                     intrinsics->values.Get(js.isolate));
            owner->arrayNext.Reset(js.isolate,
                                   intrinsics->next.Get(js.isolate));
            const std::vector<std::vector<Type>> signatures = {
                {Type::Pointer, Type::Pointer, Type::U64, Type::Pointer,
                 Type::U64},
                {Type::Pointer, Type::Pointer},
                {Type::Pointer, Type::U32, Type::Pointer, Type::U64,
                 Type::Pointer},
                {Type::Pointer, Type::U32, Type::Pointer, Type::U64, Type::U64},
                {Type::Pointer, Type::Pointer, Type::U32, Type::U64, Type::U64},
                {Type::Pointer, Type::U32, Type::U32, Type::U32, Type::U32},
                {Type::Pointer, Type::U32, Type::U32, Type::U32, Type::I32,
                 Type::U32}};
            auto functions = args[2].As<v8::Array>();
            if (functions->Length() != kWebGpuCommandCount)
              fail(js, "Expected seven WebGPU command bindings");
            for (unsigned i = 0; i < kWebGpuCommandCount; ++i) {
              auto binding =
                  boundFunction(js, *state, flax::get(js, functions, i));
              if (binding->result->kind != Type::Void || binding->variadic ||
                  binding->arguments.size() != signatures[i].size() ||
                  (i && binding->library != owner->bindings[0]->library) ||
                  binding->library->state.lock() != state)
                fail(js, "Invalid WebGPU command ABI or owner");
              for (size_t j = 0; j < signatures[i].size(); ++j)
                if (binding->arguments[j]->kind != signatures[i][j])
                  fail(js, "Invalid WebGPU command argument type");
              owner->bindings[i] = binding;
            }
            owner->index16 = integer<uint32_t>(js, args[3]);
            owner->index32 = integer<uint32_t>(js, args[4]);
            for (unsigned i = 0; i < kWebGpuCommandCount; ++i) {
              auto prototype =
                  args[i == kWebGpuWriteBuffer ? 0 : 1].As<v8::Object>();
              auto original = flax::asFunction(
                  js, flax::get(js, prototype, nativeWebGpuCommandNames[i]));
              owner->originals[i].Reset(js.isolate, original);
              const auto length =
                  integer<uint32_t>(js, flax::get(js, original, "length"));
              auto function = flax::hostFunction(
                  js, nativeWebGpuCommandNames[i], length,
                  [owner, i](const flax::V8Info& call) {
                    return invokeWebGpuCommand(
                        *owner, static_cast<NativeWebGpuCommand>(i), call);
                  });
              flax::check(prototype->DefineOwnProperty(
                  js.getContextLocal(),
                  flax::str(js, nativeWebGpuCommandNames[i]), function,
                  v8::None));
            }
            auto capability = v8::Object::New(js.isolate);
            setValue(
                js, capability, "attach",
                flax::hostFunction(
                    js, "attach", 3,
                    [owner, &js](const flax::V8Info& call) -> flax::V8Value {
                      const char* kinds[] = {
                          "GPUQueue",      "GPURenderPassEncoder",
                          "GPUBuffer",     "GPURenderPipeline",
                          "GPUBindGroup",  "GPUCommandEncoder",
                          "GPUTextureView"};
                      const auto name = text(js, call[1]);
                      unsigned kind = 0;
                      while (kind < kWebGpuResourceCount && name != kinds[kind])
                        ++kind;
                      if (kind == kWebGpuResourceCount)
                        return v8::Undefined(js.isolate);
                      checkOpen(js, *owner->state,
                                *owner->bindings[0]->library);
                      if (!owner->live || !call[0]->IsObject() ||
                          call[0]->IsProxy())
                        fail(js, "Invalid WebGPU wrapper");
                      auto object = call[0].As<v8::Object>();
                      if (!local(object->GetPrivate(
                                     js.getContextLocal(),
                                     js.isolateData->nativeStateKey()))
                               ->IsUndefined())
                        fail(js,
                             "NativeWebGpuCommands wrapper already has native "
                             "metadata");
                      auto peer = std::make_shared<NativeWebGpuPeer>();
                      peer->owner = owner;
                      peer->kind = static_cast<NativeWebGpuResourceKind>(kind);
                      peer->handle = pointer(js, call[2], true);
                      flax::setNativeState(js, object, peer,
                                           &nativeWebGpuPeerTag);
                      return v8::Undefined(js.isolate);
                    }));
            setValue(
                js, capability, "configureBeginRenderPass",
                flax::hostFunction(
                    js, "configureBeginRenderPass", 3,
                    [owner, &js](const flax::V8Info& a) -> flax::V8Value {
                      auto b = boundFunction(js, *owner->state, a[0]);
                      auto query = boundFunction(js, *owner->state, a[1]);
                      if (b->result->kind != Type::Pointer || b->variadic ||
                          b->arguments.size() != 1 ||
                          b->arguments[0]->kind != Type::Pointer ||
                          b->library != owner->bindings[0]->library ||
                          query->result->kind != Type::U32 || query->variadic ||
                          query->arguments.size() != 4 ||
                          query->library != b->library || !a[2]->IsFunction())
                        fail(js, "Invalid beginRenderPass adapter ABI");
                      for (const auto& type : query->arguments)
                        if (type->kind != Type::U32)
                          fail(js, "Invalid beginRenderPass query ABI");
                      // Invoke the bound query normally: its existing FFI
                      // transaction owns the image.
                      flax::V8Value sizes[] = {
                          v8::Integer::NewFromUnsigned(js.isolate,
                                                       FLAX_BEGIN_PASS_VERSION),
                          v8::Integer::NewFromUnsigned(js.isolate,
                                                       sizeof(FlaxBeginPass)),
                          v8::Integer::NewFromUnsigned(
                              js.isolate, sizeof(FlaxBeginPassColor)),
                          v8::Integer::NewFromUnsigned(
                              js.isolate, sizeof(FlaxBeginPassDepth))};
                      auto supported = local(a[1].As<v8::Function>()->Call(
                          js.getContextLocal(), v8::Undefined(js.isolate), 4,
                          sizes));
                      if (!supported->IsUint32() ||
                          supported.As<v8::Uint32>()->Value() != 1)
                        return v8::False(js.isolate);
                      owner->beginBinding = b;
                      owner->beginResource.Reset(js.isolate,
                                                 a[2].As<v8::Function>());
                      return v8::True(js.isolate);
                    }));
            setValue(js, capability, "tryBeginRenderPass",
                     flax::hostFunction(js, "tryBeginRenderPass", 3,
                                        [owner](const flax::V8Info& a) {
                                          return tryBeginRenderPass(*owner, a);
                                        }));
            setValue(
                js, capability, "readyBindGroup",
                flax::hostFunction(
                    js, "readyBindGroup", 2,
                    [owner, &js](const flax::V8Info& call) -> flax::V8Value {
                      auto peer = webGpuPeer(*owner, call[0], kWebGpuBindGroup);
                      if (peer) peer->bindingReady = call[1]->IsTrue();
                      return v8::Undefined(js.isolate);
                    }));
            setValue(js, capability, "close",
                     flax::hostFunction(
                         js, "close", 0,
                         [owner, &js](const flax::V8Info&) -> flax::V8Value {
                           owner->live = false;
                           return v8::Undefined(js.isolate);
                         }));
            return capability;
          }));
}
