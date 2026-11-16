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
  flax::V8Session& js;
  std::shared_ptr<WebGpuProvider> provider;
  std::array<const Operation*, kWebGpuCommandCount> commands;
  std::array<v8::Global<v8::Function>, kWebGpuCommandCount> originals;
  v8::Global<v8::Private> mappedKey;
  v8::Global<v8::String> uint16Name, uint32Name;
  uint32_t index16, index32;
  v8::Global<v8::Function> beginResource;
  v8::Global<v8::Object> arrayPrototype, arrayIteratorPrototype;
  v8::Global<v8::Function> arrayValues, arrayNext;
  bool live = true;
  explicit NativeWebGpuCommands(const std::shared_ptr<WebGpuProvider>& provider)
      : js(provider->js), provider(provider) {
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
  if (!owner.live || owner.provider->closed || !value->IsObject() ||
      value->IsProxy())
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
  const auto invoke = [&](std::initializer_list<Value> values) {
    owner.commands[command]->invoke(values.begin());
  };
  void* target = receiver->handle;
  void* handle = resource ? resource->handle : nullptr;
  switch (command) {
    case kWebGpuWriteBuffer:
      invoke({{.pointer = target},
              {.pointer = handle},
              {.u64 = a},
              {.pointer = const_cast<void*>(bytes)},
              {.u64 = b}});
      break;
    case kWebGpuSetPipeline:
      invoke({{.pointer = target}, {.pointer = handle}});
      break;
    case kWebGpuSetBindGroup:
      invoke({{.pointer = target},
              {.u64 = a},
              {.pointer = handle},
              {.u64 = 0},
              {.pointer = nullptr}});
      break;
    case kWebGpuSetVertexBuffer:
      invoke({{.pointer = target},
              {.u64 = a},
              {.pointer = handle},
              {.u64 = b},
              {.u64 = c}});
      break;
    case kWebGpuSetIndexBuffer:
      invoke({{.pointer = target},
              {.pointer = handle},
              {.u64 = a},
              {.u64 = b},
              {.u64 = c}});
      break;
    case kWebGpuDraw:
      invoke({{.pointer = target},
              {.u64 = a},
              {.u64 = b},
              {.u64 = c},
              {.u64 = d}});
      break;
    case kWebGpuDrawIndexed:
      invoke({{.pointer = target},
              {.u64 = a},
              {.u64 = b},
              {.u64 = c},
              {.i64 = signedBase},
              {.u64 = e}});
      break;
    case kWebGpuCommandCount:
      break;
  }
  return v8::Undefined(owner.js.isolate);
}

// Preflight inspects descriptors without invoking getters or coercion.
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
bool beginOwn(flax::V8Session& js,
              v8::Local<v8::Object> o,
              v8::Local<v8::Name> key,
              flax::V8Value& result) {
  // Native AccessorInfo can run its getter during descriptor materialization.
  // Reject every own ACCESSOR before retaining the original descriptor guard.
  const auto accessor =
      o->HasRealNamedCallbackProperty(js.getContextLocal(), key);
  if (accessor.IsNothing())
    throw flax::V8PendingException{};
  if (accessor.FromJust())
    return false;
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
bool beginField(flax::V8Session& js,
                v8::Local<v8::Object> o,
                const char* key,
                flax::V8Value& result) {
  // Reject OWN accessors before GetRealNamedProperty, which alone can invoke
  // getters. Keep array/iterator Name-key checks in beginOwn unchanged.
  const auto context = js.getContextLocal();
  const auto name = flax::str(js, key);
  const auto own = o->HasRealNamedProperty(context, name);
  if (own.IsNothing())
    throw flax::V8PendingException{};
  if (!own.FromJust())
    return false;
  const auto accessor = o->HasRealNamedCallbackProperty(context, name);
  if (accessor.IsNothing())
    throw flax::V8PendingException{};
  if (accessor.FromJust())
    return false;
  result = flax::local(o->GetRealNamedProperty(context, name));
  return true;
}
bool beginNoIterator(flax::V8Session& js, v8::Local<v8::Object> o) {
  auto symbol = v8::Symbol::GetIterator(js.isolate);
  for (unsigned n = 0; n < 16; ++n) {
    if (!beginOrdinary(o))
      return false;
    auto has = o->HasOwnProperty(js.getContextLocal(), symbol);
    if (has.IsNothing())
      return false;
    if (has.FromJust()) {
      flax::V8Value value;
      return beginOwn(js, o, symbol, value) && value->IsNullOrUndefined();
    }
    auto proto = o->GetPrototype();
    if (proto->IsNull())
      return true;
    if (!proto->IsObject())
      return false;
    o = proto.As<v8::Object>();
  }
  return false;
}
bool beginArray(NativeWebGpuCommands& owner,
                flax::V8Value value,
                std::vector<flax::V8Value>& values,
                unsigned min,
                unsigned max) {
  if (!value->IsArray() || !beginOrdinary(value))
    return false;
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
    if (!beginOwn(js, a, flax::str(js, std::to_string(i)), item))
      return false;
    values.push_back(item);
  }
  return true;
}
void beginPut(flax::V8Session& js,
              v8::Local<v8::Object> o,
              const char* key,
              flax::V8Value v) {
  flax::check(
      o->CreateDataProperty(js.getContextLocal(), flax::str(js, key), v));
}
bool beginEnum(flax::V8Session& js,
               flax::V8Value value,
               bool load,
               uint32_t& out,
               bool optional = false) {
  if (optional && value->IsUndefined()) {
    out = 0;
    return true;
  }
  if (!value->IsString())
    return false;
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
  if (owner.beginResource.IsEmpty() || !receiver || !beginOrdinary(args[1]) ||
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
    if (c > 127)
      return unsupported();
    labelBytes.push_back(static_cast<char>(c));
  }
  std::vector<flax::V8Value> colorInputs;
  if (!beginArray(owner, colorsValue, colorInputs, 1, 8))
    return unsupported();
  std::vector<BeginColor> colors;
  colors.reserve(colorInputs.size());
  auto canonicalColors = v8::Array::New(js.isolate, colorInputs.size());
  for (size_t i = 0; i < colorInputs.size(); ++i) {
    auto item = colorInputs[i];
    if (!beginOrdinary(item) || item->IsArray())
      return unsupported();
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
        if (!beginArray(owner, clear, nums, 4, 4))
          return unsupported();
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
      if (!beginField(js, object, fields[n], v[n]))
        return unsupported();
    if (!v[0]->IsUndefined()) {
      if (!v[0]->IsNumber())
        return unsupported();
      float x = static_cast<float>(v[0].As<v8::Number>()->Value());
      if (!std::isfinite(x))
        return unsupported();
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
      if (!v[n]->IsUndefined() && !v[n]->IsBoolean())
        return unsupported();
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
      if (!v[n]->IsUndefined())
        beginPut(js, canonicalDepth, fields[n], v[n]);
    depthView = v[8];
    if (!webGpuPeer(owner, depthView, kWebGpuTextureView))
      return unsupported();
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
    return webGpuPointer(result, true);
  };
  for (auto& c : colors) {
    if (!c.resolve->IsUndefined())
      resource(c.resolve, 0);
    resource(c.view, 0);
  }
  if (!depthValue->IsUndefined())
    resource(depthView, 0);
  // Preserve the original packer's resource-validation order too.
  std::vector<FlaxBeginPassColor> nativeColors;
  nativeColors.reserve(colors.size());
  for (auto& c : colors) {
    c.packet.view = resource(c.view, 1);
    if (!c.resolve->IsUndefined())
      c.packet.resolveTarget = resource(c.resolve, 1);
    nativeColors.push_back(c.packet);
  }
  if (!depthValue->IsUndefined())
    depth.view = resource(depthView, 1);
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
  if (!depthValue->IsUndefined())
    packet.depth = &depth;
  owner.provider->requireOpen();
  return webGpuAddress(js, owner.provider->api.begin_pass(&packet));
}

v8::Local<v8::Object> installNativeWebGpuCommands(
    const std::shared_ptr<WebGpuProvider>& provider,
    const flax::V8Info& args) {
  auto& js = provider->js;
  if (args.Length() != 4 || !args[0]->IsObject() || !args[1]->IsObject())
    throw std::invalid_argument("Invalid WebGPU command installation");
  auto owner = std::make_shared<NativeWebGpuCommands>(provider);
  owner->index16 = unsignedInteger(args[2], UINT32_MAX);
  owner->index32 = unsignedInteger(args[3], UINT32_MAX);
  const auto pointer = kFlaxWebGpuPointer;
  const auto u32 = kFlaxWebGpuU32;
  const auto u64 = kFlaxWebGpuU64;
  owner->commands = {
      &provider->operation("wgpuQueueWriteBuffer", kFlaxWebGpuVoid,
                           {pointer, pointer, u64, pointer, u64}),
      &provider->operation("wgpuRenderPassEncoderSetPipeline", kFlaxWebGpuVoid,
                           {pointer, pointer}),
      &provider->operation("wgpuRenderPassEncoderSetBindGroup", kFlaxWebGpuVoid,
                           {pointer, u32, pointer, u64, pointer}),
      &provider->operation("wgpuRenderPassEncoderSetVertexBuffer",
                           kFlaxWebGpuVoid, {pointer, u32, pointer, u64, u64}),
      &provider->operation("wgpuRenderPassEncoderSetIndexBuffer",
                           kFlaxWebGpuVoid, {pointer, pointer, u32, u64, u64}),
      &provider->operation("wgpuRenderPassEncoderDraw", kFlaxWebGpuVoid,
                           {pointer, u32, u32, u32, u32}),
      &provider->operation("wgpuRenderPassEncoderDrawIndexed", kFlaxWebGpuVoid,
                           {pointer, u32, u32, u32, kFlaxWebGpuI32, u32}),
  };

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
    throw std::runtime_error("Missing intrinsic Array iterator");
  owner->arrayPrototype.Reset(js.isolate, arrayPrototype);
  owner->arrayIteratorPrototype.Reset(js.isolate, iteratorPrototype);
  owner->arrayValues.Reset(js.isolate, values);
  owner->arrayNext.Reset(js.isolate, next.As<v8::Function>());

  for (unsigned i = 0; i < kWebGpuCommandCount; ++i) {
    auto prototype = args[i == kWebGpuWriteBuffer ? 0 : 1].As<v8::Object>();
    const auto* name = nativeWebGpuCommandNames[i];
    auto original = flax::asFunction(js, flax::get(js, prototype, name));
    owner->originals[i].Reset(js.isolate, original);
    const auto length =
        unsignedInteger(flax::get(js, original, "length"), UINT32_MAX);
    auto function = flax::hostFunction(
        js, name, length, [owner, i](const flax::V8Info& info) {
          return invokeWebGpuCommand(*owner,
                                     static_cast<NativeWebGpuCommand>(i), info);
        });
    setWebGpuProperty(js, prototype, name, function);
  }

  auto capability = v8::Object::New(js.isolate);
  setWebGpuProperty(
      js, capability, "attach",
      flax::hostFunction(
          js, "attach", 3,
          [owner, &js](const flax::V8Info& info) -> flax::V8Value {
            constexpr std::string_view kinds[] = {
                "GPUQueue",      "GPURenderPassEncoder",
                "GPUBuffer",     "GPURenderPipeline",
                "GPUBindGroup",  "GPUCommandEncoder",
                "GPUTextureView"};
            const auto name = flax::utf8(js, info[1]);
            unsigned kind = 0;
            while (kind < kWebGpuResourceCount && name != kinds[kind])
              ++kind;
            if (kind == kWebGpuResourceCount)
              return v8::Undefined(js.isolate);
            owner->provider->requireOpen();
            if (!owner->live || !info[0]->IsObject() || info[0]->IsProxy())
              throw std::invalid_argument("Invalid WebGPU wrapper");
            auto object = info[0].As<v8::Object>();
            if (!local(object->GetPrivate(js.getContextLocal(),
                                          js.isolateData->nativeStateKey()))
                     ->IsUndefined())
              throw std::invalid_argument(
                  "WebGPU wrapper already has native metadata");
            auto peer = std::make_shared<NativeWebGpuPeer>();
            peer->owner = owner;
            peer->kind = static_cast<NativeWebGpuResourceKind>(kind);
            peer->handle = webGpuPointer(info[2], true);
            flax::setNativeState(js, object, peer, &nativeWebGpuPeerTag);
            return v8::Undefined(js.isolate);
          }));
  setWebGpuProperty(
      js, capability, "configureBeginRenderPass",
      flax::hostFunction(
          js, "configureBeginRenderPass", 1,
          [owner, &js](const flax::V8Info& info) -> flax::V8Value {
            owner->provider->requireOpen();
            const auto& api = owner->provider->api;
            if (api.query_begin_pass(FLAX_BEGIN_PASS_VERSION,
                                     sizeof(FlaxBeginPass),
                                     sizeof(FlaxBeginPassColor),
                                     sizeof(FlaxBeginPassDepth)) != 1)
              return v8::False(js.isolate);
            owner->beginResource.Reset(js.isolate,
                                       flax::asFunction(js, info[0]));
            return v8::True(js.isolate);
          }));
  setWebGpuProperty(js, capability, "tryBeginRenderPass",
                    flax::hostFunction(js, "tryBeginRenderPass", 3,
                                       [owner](const flax::V8Info& info) {
                                         return tryBeginRenderPass(*owner,
                                                                   info);
                                       }));
  setWebGpuProperty(
      js, capability, "readyBindGroup",
      flax::hostFunction(
          js, "readyBindGroup", 2,
          [owner, &js](const flax::V8Info& info) -> flax::V8Value {
            auto peer = webGpuPeer(*owner, info[0], kWebGpuBindGroup);
            if (peer)
              peer->bindingReady = info[1]->IsTrue();
            return v8::Undefined(js.isolate);
          }));
  setWebGpuProperty(
      js, capability, "close",
      flax::hostFunction(js, "close", 0,
                         [owner, &js](const flax::V8Info&) -> flax::V8Value {
                           owner->live = false;
                           owner->beginResource.Reset();
                           return v8::Undefined(js.isolate);
                         }));
  return capability;
}
