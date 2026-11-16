// Copyright (c) Microsoft Corporation. Licensed under the MIT license.
// Flax's concrete V8 session preserves the original foreground and joint-heap
// scheduling while keeping temporary values in V8 handle scopes.
#include <dart_native_api.h>
#include <dart_tools_api.h>
#include <v8-fast-api-calls.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "engine.h"
#include "joint_gc.h"

namespace {
// This is the same monotonic source as Dart Stopwatch, including suspend behavior.
double monotonicNow(v8::Local<v8::Object>) {
  return static_cast<double>(Dart_TimelineGetMicros()) / 1000;
}
void monotonicNowSlow(const v8::FunctionCallbackInfo<v8::Value>& args) {
  args.GetReturnValue().Set(monotonicNow(args.This()));
}
void workerWasmStreaming(const v8::FunctionCallbackInfo<v8::Value>&);
std::atomic<unsigned> flaxJitEvents{0};
}  // namespace
unsigned flaxV8JitEventCount() { return flaxJitEvents.load(); }

namespace flax {
void RuntimeWakeup::notify() {
  const auto target = port.load();
  if (!target || pending.exchange(true)) return;
  Dart_CObject message{};
  message.type = Dart_CObject_kNull;
  if (!Dart_PostCObject(target, &message)) pending = false;
}

std::unique_ptr<V8Session> V8Session::create(bool detached) {
  std::string flags;
#ifdef V8_JITLESS
  flags = "--jitless ";
#ifdef V8_ENABLE_DRUMBRAKE
  flags += "--wasm-jitless ";
#endif
#else
  if (!detached && std::getenv("FLAX_VERIFY_V8_JIT"))
    flags = "--allow-natives-syntax --no-concurrent-recompilation ";
#endif
  flags += "--js-source-phase-imports";
  v8rt::V8PlatformHolder::initializePlatform(
      0, [flags] { v8::V8::SetFlagsFromString(flags.c_str()); });
  v8rt::IsolateConfig config;
  config.microtasks_policy = v8::MicrotasksPolicy::kExplicit;
  std::shared_ptr<JointHeap> heap;
  if (!detached) heap = JointHeap::Current(config);
  auto* isolate = heap ? heap->isolate() : v8rt::createIsolate(config);
  if (!isolate) throw std::runtime_error("Cannot create V8 isolate");
  v8::Locker locker(isolate);
  v8::Isolate::Scope isolateScope(isolate);
  v8::HandleScope handles(isolate);
  if (!detached && std::getenv("FLAX_VERIFY_V8_JIT")) {
    isolate->SetJitCodeEventHandler(
        v8::kJitCodeEventDefault, [](const v8::JitCodeEvent* event) {
          if (event->type == v8::JitCodeEvent::CODE_ADDED &&
              event->code_type == v8::JitCodeEvent::JIT_CODE &&
              std::string(event->name.str, event->name.len)
                      .find("flaxJitProbe") != std::string::npos) {
            if (++flaxJitEvents == 1)
              std::puts("FLAX_V8_JIT: machine code generated for flaxJitProbe");
            std::fflush(stdout);
          }
        });
  }
  auto result = std::make_unique<V8Session>();
  result->isolate = isolate;
  result->heap = std::move(heap);
  result->microtasks =
      v8::MicrotaskQueue::New(isolate, v8::MicrotasksPolicy::kExplicit);
  isolate->SetWasmStreamingCallback(workerWasmStreaming);
  auto context = v8rt::createContext(isolate, result->microtasks.Get());
  v8::Context::Scope contextScope(context);
  result->context.Reset(isolate, context);
  result->isolateData = v8rt::IsolateData::fromIsolate(isolate);
  context->SetAlignedPointerInEmbedderData(v8rt::ContextEmbedderIndex::kRuntime,
                                           result.get(),
                                           v8::kEmbedderDataTypeTagDefault);
  context->SetAlignedPointerInEmbedderData(
      v8rt::ContextEmbedderIndex::kContextTag, v8rt::RuntimeContextTagPtr,
      v8::kEmbedderDataTypeTagDefault);
  static const auto clock = v8::CFunction::Make(monotonicNow);
  auto clockTemplate = v8::FunctionTemplate::New(
      isolate, monotonicNowSlow, {}, {}, 0, v8::ConstructorBehavior::kThrow,
      v8::SideEffectType::kHasSideEffect, &clock);
  const auto clockAttributes = static_cast<v8::PropertyAttribute>(
      v8::ReadOnly | v8::DontEnum | v8::DontDelete);
  check(context->Global()->DefineOwnProperty(
      context, v8::String::NewFromUtf8Literal(isolate, "__flaxMonotonicNow"),
      local(clockTemplate->GetFunction(context)), clockAttributes));
  isolate->SetPromiseRejectCallback(V8Session::PromiseRejectCallback);
  return result;
}
V8Session* V8Session::fromContext(v8::Local<v8::Context> context) noexcept {
  if (context.IsEmpty() || context->GetNumberOfEmbedderDataFields() <=
                               v8rt::ContextEmbedderIndex::kContextTag)
    return nullptr;
  if (context->GetAlignedPointerFromEmbedderData(
          v8rt::ContextEmbedderIndex::kContextTag,
          v8::kEmbedderDataTypeTagDefault) != v8rt::RuntimeContextTagPtr)
    return nullptr;
  return static_cast<V8Session*>(context->GetAlignedPointerFromEmbedderData(
      v8rt::ContextEmbedderIndex::kRuntime, v8::kEmbedderDataTypeTagDefault));
}

V8Scope::ForegroundGCReservation::ForegroundGCReservation(
    const V8Session* state)
    : heap(state ? state->heap.get() : nullptr) {
  if (heap)
    heap->TryReserveForegroundGC(
        state->wakeup &&
        state->wakeup->pending.load(std::memory_order_acquire));
}
V8Scope::ForegroundGCReservation::~ForegroundGCReservation() { Release(); }
void V8Scope::ForegroundGCReservation::Release() {
  if (heap) std::exchange(heap, nullptr)->ReleaseForegroundGC();
}
thread_local unsigned V8Scope::depth = 0;
thread_local v8::Isolate* V8Scope::foreground_pump_isolate = nullptr;
V8Scope::V8Scope(V8Session* state)
    : foreground_gc(depth == 0 ? state : nullptr),
      locker(state->isolate),
      isolate_scope(state->isolate),
      handle_scope(state->isolate),
      context_scope(state->getContextLocal()),
      errors(state->isolate),
      heap(state->heap.get()),
      session(state) {
  if (depth++ == 0) {
    if (state->wakeup) state->wakeup->pending = false;
    struct Reset {
      ~Reset() { foreground_pump_isolate = nullptr; }
    } reset;
    foreground_pump_isolate = state->isolate;
    v8rt::V8PlatformHolder::pumpForegroundTasks(state->isolate);
    foreground_gc.Release();
  }
}
V8Scope::~V8Scope() {
  if (depth == 1) session->releaseCollectedMetadata();
  // Propagate pending V8 exceptions through C++ cleanup to the caller's
  // catcher.
  if (errors.HasCaught()) errors.ReThrow();
  if (--depth == 0 && heap) heap->ScheduleIdle();
}
V8Error V8Scope::error() { return captureError(errors); }
V8Error captureError(v8::TryCatch& errors) {
  if (errors.HasTerminated()) {
    errors.Reset();
    return V8Error("Worker execution terminated");
  }
  if (!errors.HasCaught()) return V8Error("JavaScript exception");
  auto* isolate = v8::Isolate::GetCurrent();
  auto context = isolate->GetCurrentContext();
  auto exception = errors.Exception();
  errors.Reset();
  auto* session = V8Session::fromContext(context);
  if (session && session->formattingError)
    return V8Error("Error thrown while handling error.");
  struct FormattingGuard {
    V8Session* session;
    explicit FormattingGuard(V8Session* session) : session(session) {
      if (session) session->formattingError = true;
    }
    ~FormattingGuard() {
      if (session) session->formattingError = false;
    }
  } guard(session);

  // Formatting must not coerce a non-string returned by a replaced String().
  // These descriptions preserve the existing error API without running JS.
  auto kind = [](v8::Local<v8::Value> value) -> const char* {
    if (value->IsUndefined()) return "undefined";
    if (value->IsNull()) return "null";
    if (value->IsBoolean()) return value->IsTrue() ? "true" : "false";
    if (value->IsNumber()) return "a number";
    if (value->IsString()) return "a string";
    if (value->IsSymbol()) return "a symbol";
    if (value->IsBigInt()) return "a bigint";
    return value->IsFunction() ? "a function" : "an object";
  };
  auto text = [isolate](v8::Local<v8::String> value) {
    v8::String::Utf8Value bytes(isolate, value);
    if (!*bytes) throw std::bad_alloc();
    return std::string(*bytes, bytes.length());
  };
  auto stringify = [&](v8::Local<v8::Value> value) -> v8::Local<v8::Value> {
    if (value->IsString()) return value;
    auto constructor = local(context->Global()->Get(
        context, v8::String::NewFromUtf8Literal(isolate, "String")));
    if (!constructor->IsObject())
      throw std::runtime_error(
          std::string("callGlobalFunction: JS global property 'String' is ") +
          kind(constructor) + ", expected a Function");
    if (!constructor->IsFunction())
      throw std::runtime_error(
          "callGlobalFunction: JS global property 'String' is a non-callable "
          "Object, expected a Function");
    return local(constructor.As<v8::Function>()->Call(
        context, v8::Undefined(isolate), 1, &value));
  };
  std::string message, stack;
  auto property = [&](const char* name) {
    v8::TryCatch conversion(isolate);
    try {
      auto value = local(exception.As<v8::Object>()->Get(
          context, v8::String::NewFromUtf8(isolate, name).ToLocalChecked()));
      if (!value->IsUndefined() && !value->IsString()) value = stringify(value);
      if (value->IsString()) return text(value.As<v8::String>());
      if (!value->IsUndefined())
        return std::string("String(e.") + name + ") is a " + kind(value);
    } catch (const V8PendingException&) {
      conversion.Reset();
      message = std::string("[Exception while creating ") + name +
                " string: Error thrown while handling error.]";
    } catch (const std::exception& failure) {
      message = std::string("[Exception while creating ") + name +
                " string: " + failure.what() + "]";
    }
    return std::string();
  };
  if (exception->IsObject()) {
    auto ownMessage = property("message");
    if (!ownMessage.empty()) message = std::move(ownMessage);
    stack = property("stack");
  }
  if (message.empty()) {
    v8::TryCatch conversion(isolate);
    try {
      auto value = stringify(exception);
      message = value->IsString()
                    ? text(value.As<v8::String>())
                    : std::string("String(e) is a ") + kind(value);
    } catch (const V8PendingException&) {
      conversion.Reset();
      message =
          "[Exception while creating message string: Error thrown while "
          "handling error.]";
    } catch (const std::exception& failure) {
      message = std::string("[Exception while creating message string: ") +
                failure.what() + "]";
    }
  }
  if (stack.empty()) stack = "no stack";
  return V8Error(std::move(message), std::move(stack));
}

bool JointHeap::InOutermostForegroundPump(v8::Isolate* isolate) {
  return V8Scope::depth == 1 && V8Scope::foreground_pump_isolate == isolate;
}

v8::Local<v8::String> str(V8Session& js, const std::string& text) {
  if (text.size() > INT_MAX)
    throw std::invalid_argument("JavaScript string is too large");
  return local(v8::String::NewFromUtf8(js.isolate, text.data(),
                                       v8::NewStringType::kNormal,
                                       static_cast<int>(text.size())));
}
v8::Local<v8::String> str16(V8Session& js, const char16_t* text,
                            size_t length) {
  if (length > INT_MAX)
    throw std::invalid_argument("JavaScript string is too large");
  return local(v8::String::NewFromTwoByte(
      js.isolate, reinterpret_cast<const uint16_t*>(text),
      v8::NewStringType::kNormal, static_cast<int>(length)));
}
std::string utf8(V8Session& js, V8Value value) {
  if (!value->IsString()) throwError(js, "Expected a string");
  v8::String::Utf8Value data(js.isolate, value);
  if (!*data) throw std::bad_alloc();
  return {*data, static_cast<size_t>(data.length())};
}
std::u16string utf16(V8Session& js, V8Value value) {
  if (!value->IsString()) throwError(js, "Expected a string");
  v8::String::Value data(js.isolate, value);
  if (!*data && data.length()) throw std::bad_alloc();
  if (!data.length()) return {};
  return {reinterpret_cast<const char16_t*>(*data),
          static_cast<size_t>(data.length())};
}
[[noreturn]] void throwError(V8Session& js, const std::string& message) {
  js.isolate->ThrowException(v8::Exception::Error(str(js, message)));
  throw V8PendingException{};
}
v8::Local<v8::Object> asObject(V8Session& js, V8Value value) {
  if (!value->IsObject()) throwError(js, "Expected an object");
  return value.As<v8::Object>();
}
v8::Local<v8::Function> asFunction(V8Session& js, V8Value value) {
  if (!value->IsFunction()) throwError(js, "Expected a function");
  return value.As<v8::Function>();
}
v8::Local<v8::Array> asArray(V8Session& js, V8Value value) {
  if (!value->IsArray()) throwError(js, "Expected an array");
  return value.As<v8::Array>();
}
v8::Local<v8::ArrayBuffer> asBuffer(V8Session& js, V8Value value) {
  if (!value->IsArrayBuffer()) throwError(js, "Expected an ArrayBuffer");
  return value.As<v8::ArrayBuffer>();
}
V8Value get(V8Session& js, v8::Local<v8::Object> object, V8Value key) {
  return local(object->Get(js.getContextLocal(), key));
}
V8Value get(V8Session& js, v8::Local<v8::Object> object, const char* key) {
  return get(js, object, str(js, key));
}
V8Value get(V8Session& js, v8::Local<v8::Array> object, uint32_t index) {
  return local(object->Get(js.getContextLocal(), index));
}
void set(V8Session& js, v8::Local<v8::Object> object, V8Value key,
         V8Value value) {
  check(object->Set(js.getContextLocal(), key, value));
}
void set(V8Session& js, v8::Local<v8::Object> object, const char* key,
         V8Value value) {
  set(js, object, str(js, key), value);
}
void set(V8Session& js, v8::Local<v8::Array> object, uint32_t index,
         V8Value value) {
  check(object->Set(js.getContextLocal(), index, value));
}
V8Value call(V8Session& js, v8::Local<v8::Function> function, V8Value receiver,
             const V8Value* args, size_t count) {
  if (count > INT_MAX) throw std::invalid_argument("Too many call arguments");
  return local(function->Call(js.getContextLocal(), receiver,
                              static_cast<int>(count),
                              const_cast<V8Value*>(args)));
}
std::shared_ptr<PreparedScript> prepare(V8Session& js,
                                        const std::string& source,
                                        const std::string& url) {
  v8::ScriptOrigin origin(str(js, url));
  v8::ScriptCompiler::Source input(str(js, source), origin);
  auto compiled =
      local(v8::ScriptCompiler::Compile(js.getContextLocal(), &input))
          ->GetUnboundScript();
  return std::make_shared<PreparedScript>(js.isolate, compiled);
}
V8Value evaluate(V8Session& js, const std::string& source,
                 const std::string& url) {
  v8::ScriptOrigin origin(str(js, url));
  return local(
      local(v8::Script::Compile(js.getContextLocal(), str(js, source), &origin))
          ->Run(js.getContextLocal()));
}

struct HostFunction {
  V8Session& owner;
  std::function<V8Value(const V8Info&)> callback;
  v8::Global<v8::Function> weak;
  std::list<HostFunction*>::iterator position;
  HostFunction* collectedNext = nullptr;
  HostFunction(V8Session& owner, std::function<V8Value(const V8Info&)> callback)
      : owner(owner), callback(std::move(callback)) {
    position = owner.hostFunctions.insert(owner.hostFunctions.end(), this);
  }
  ~HostFunction() {
    weak.Reset();
    owner.hostFunctions.erase(position);
  }
  static void invoke(const V8Info& info) {
    auto* host =
        static_cast<HostFunction*>(info.Data().As<v8::External>()->Value(
            v8::kExternalPointerTypeTagDefault));
    v8::TryCatch errors(info.GetIsolate());
    try {
      info.GetReturnValue().Set(host->callback(info));
    } catch (const V8PendingException&) {
      if (errors.HasCaught()) errors.ReThrow();
    } catch (const std::exception& failure) {
      info.GetIsolate()->ThrowException(v8::Exception::Error(
          str(host->owner,
              std::string("Exception in HostFunction: ") + failure.what())));
      // Propagate beyond this callback's catcher instead of clearing the error.
      errors.ReThrow();
    } catch (...) {
      info.GetIsolate()->ThrowException(v8::Exception::Error(str(
          host->owner,
          "Exception in HostFunction: Unknown exception in host callback")));
      errors.ReThrow();
    }
  }
};
v8::Local<v8::Function> hostFunction(
    V8Session& js, const std::string& name, int arity,
    std::function<V8Value(const V8Info&)> callback) {
  auto owner = std::make_unique<HostFunction>(js, std::move(callback));
  auto function = local(
      v8::Function::New(js.getContextLocal(), HostFunction::invoke,
                        v8::External::New(js.isolate, owner.get(),
                                          v8::kExternalPointerTypeTagDefault),
                        arity));
  function->SetName(str(js, name));
  owner->weak.Reset(js.isolate, function);
  owner->weak.SetWeak(
      owner.get(),
      [](const v8::WeakCallbackInfo<HostFunction>& info) {
        auto* host = info.GetParameter();
        host->weak.Reset();
        host->collectedNext = host->owner.collectedHostFunctions;
        host->owner.collectedHostFunctions = host;
      },
      v8::WeakCallbackType::kParameter);
  owner.release();
  return function;
}
struct NativeState {
  V8Session& owner;
  std::shared_ptr<void> data;
  const void* type;
  v8::Global<v8::Object> weak;
  std::list<NativeState*>::iterator position;
  NativeState* collectedNext = nullptr;
  NativeState(V8Session& owner, std::shared_ptr<void> data, const void* type)
      : owner(owner), data(std::move(data)), type(type) {
    position = owner.nativeStates.insert(owner.nativeStates.end(), this);
  }
  ~NativeState() {
    weak.Reset();
    owner.nativeStates.erase(position);
  }
};
void setNativeState(V8Session& js, v8::Local<v8::Object> object,
                    std::shared_ptr<void> data, const void* type) {
  auto state = std::make_unique<NativeState>(js, std::move(data), type);
  check(object->SetPrivate(
      js.getContextLocal(), js.isolateData->nativeStateKey(),
      v8::External::New(js.isolate, state.get(),
                        v8::kExternalPointerTypeTagDefault)));
  state->weak.Reset(js.isolate, object);
  state->weak.SetWeak(
      state.get(),
      [](const v8::WeakCallbackInfo<NativeState>& info) {
        auto* state = info.GetParameter();
        state->weak.Reset();
        state->collectedNext = state->owner.collectedNativeStates;
        state->owner.collectedNativeStates = state;
      },
      v8::WeakCallbackType::kParameter);
  state.release();
}
std::shared_ptr<void> getNativeState(V8Session& js,
                                     v8::Local<v8::Object> object,
                                     const void* type) {
  auto value = local(object->GetPrivate(js.getContextLocal(),
                                        js.isolateData->nativeStateKey()));
  if (!value->IsExternal()) return {};
  auto* state = static_cast<NativeState*>(
      value.As<v8::External>()->Value(v8::kExternalPointerTypeTagDefault));
  return state->type == type ? state->data : std::shared_ptr<void>{};
}

void V8Session::releaseCollectedMetadata() {
  // First-pass callbacks only reset their handle and link native records.
  // Detach both pending batches before releasing owners that can reenter V8.
  auto* hosts = std::exchange(collectedHostFunctions, nullptr);
  auto* states = std::exchange(collectedNativeStates, nullptr);
  while (hosts) {
    auto* current = hosts;
    hosts = current->collectedNext;
    delete current;
  }
  while (states) {
    auto* current = states;
    states = current->collectedNext;
    delete current;
  }
}

#include "modules_v8.inc"

V8Session::~V8Session() {
  if (!isolate) return;
  retireWorkerRuntime(*this);
  {
    v8::Locker locker(isolate);
    v8::Isolate::Scope scope(isolate);
    v8::HandleScope handles(isolate);
    if (wakeup) {
      wakeup->port = 0;
      v8rt::V8PlatformHolder::setForegroundWakeup(isolate, this, {});
      wakeup.reset();
    }
    modules.reset();
    last_unhandled_promise.reset();
    worker_rejections.clear();
    collectedHostFunctions = nullptr;
    collectedNativeStates = nullptr;
    while (!hostFunctions.empty()) delete hostFunctions.front();
    while (!nativeStates.empty()) delete nativeStates.front();
    auto localContext = getContextLocal();
    localContext->SetAlignedPointerInEmbedderData(
        v8rt::ContextEmbedderIndex::kRuntime, nullptr,
        v8::kEmbedderDataTypeTagDefault);
    localContext->SetAlignedPointerInEmbedderData(
        v8rt::ContextEmbedderIndex::kContextTag, nullptr,
        v8::kEmbedderDataTypeTagDefault);
    localContext->DetachGlobal();
    context.Reset();
    if (heap) heap->CloseSession(this);
    isolate->ContextDisposedNotification(false);
    microtasks.Clear();
  }
  if (heap)
    heap.reset();
  else {
    {
      v8::Locker locker(isolate);
      v8::Isolate::Scope scope(isolate);
      delete isolateData;
    }
    v8rt::V8PlatformHolder::notifyIsolateShutdown(isolate);
    isolate->Dispose();
  }
}

void V8Session::PromiseRejectCallback(v8::PromiseRejectMessage data) {
  v8::Local<v8::Promise> promise = data.GetPromise();
  v8::Isolate* isolate = v8::Isolate::GetCurrent();
  v8::MaybeLocal<v8::Context> maybeContext =
      promise->GetCreationContext(isolate);
  if (maybeContext.IsEmpty()) return;
  V8Session* runtime = V8Session::fromContext(maybeContext.ToLocalChecked());
  if (!runtime) return;

  if (runtime->worker_rejection_tracking) {
    const auto event = data.GetEvent();
    if (event == v8::kPromiseRejectWithNoHandler ||
        event == v8::kPromiseHandlerAddedAfterReject) {
      auto reason = data.GetValue();
      if (reason.IsEmpty()) reason = v8::Undefined(isolate);
      runtime->worker_rejections.push_back(
          {v8::Global<v8::Promise>(isolate, promise),
           v8::Global<v8::Value>(isolate, reason),
           event == v8::kPromiseHandlerAddedAfterReject});
    }
    return;
  }

  if (data.GetEvent() == v8::kPromiseHandlerAddedAfterReject) {
    runtime->RemoveUnhandledPromise(promise);
    return;
  }

  isolate->SetCaptureStackTraceForUncaughtExceptions(true);
  v8::Local<v8::Value> exception = data.GetValue();
  v8::Local<v8::Message> message;
  if (exception->IsObject()) {
    message = v8::Exception::CreateMessage(isolate, exception);
  }
  if (!exception->IsNativeError() &&
      (message.IsEmpty() || message->GetStackTrace().IsEmpty())) {
    v8::TryCatch try_catch(isolate);
    try_catch.SetVerbose(true);
    isolate->ThrowException(v8::Exception::Error(
        v8::String::NewFromUtf8Literal(isolate, "Unhandled Promise.")));
    message = try_catch.Message();
    exception = try_catch.Exception();
  }

  runtime->SetUnhandledPromise(promise, message, exception);
}

void V8Session::SetUnhandledPromise(v8::Local<v8::Promise> promise,
                                    v8::Local<v8::Message> message,
                                    v8::Local<v8::Value> exception) {
  last_unhandled_promise = std::make_unique<v8rt::UnhandledPromiseRejection>(
      v8rt::UnhandledPromiseRejection{
          v8::Global<v8::Promise>(isolate, promise),
          v8::Global<v8::Message>(isolate, message),
          v8::Global<v8::Value>(isolate, exception)});
}

void V8Session::RemoveUnhandledPromise(v8::Local<v8::Promise> promise) {
  if (last_unhandled_promise &&
      last_unhandled_promise->promise.Get(isolate) == promise) {
    last_unhandled_promise.reset();
  }
}

void mappedArrayBuffer(V8Session& js, v8::Local<v8::Object> object,
                       bool detach) {
  if (!object->IsArrayBuffer())
    throw std::invalid_argument("Expected an ArrayBuffer");
  auto buffer = object.As<v8::ArrayBuffer>();
  auto key = v8::Private::ForApi(js.isolate, str(js, "flax.webgpu.mapping"));
  auto value = local(buffer->GetPrivate(js.getContextLocal(), key));
  if (detach) {
    if (!value->IsSymbol())
      throw std::invalid_argument("Expected a protected mapped ArrayBuffer");
    if (!buffer->WasDetached() && !buffer->Detach(value).FromMaybe(false))
      throw std::invalid_argument("Cannot detach mapped ArrayBuffer");
  } else {
    if (buffer->WasDetached() || !buffer->IsDetachable() ||
        !value->IsUndefined())
      throw std::invalid_argument(
          "ArrayBuffer is already detached or protected");
    value = v8::Symbol::New(js.isolate);
    check(buffer->SetPrivate(js.getContextLocal(), key, value));
    buffer->SetDetachKey(value);
  }
}
void protectMappedArrayBuffer(V8Session& js, v8::Local<v8::Object> object) {
  mappedArrayBuffer(js, object, false);
}
void detachMappedArrayBuffer(V8Session& js, v8::Local<v8::Object> object) {
  mappedArrayBuffer(js, object, true);
}
Uint8View readFfiBytes(V8Session& js, v8::Local<v8::Object> object) {
  if (!object->IsUint8Array())
    throw std::invalid_argument("Expected an actual Uint8Array");
  auto array = object.As<v8::Uint8Array>();
  auto buffer = array->Buffer();
  std::shared_ptr<v8::BackingStore> storage;
  if (buffer->IsSharedArrayBuffer())
    storage = buffer.As<v8::SharedArrayBuffer>()->GetBackingStore();
  else {
    if (!buffer->IsArrayBuffer() || buffer->WasDetached())
      throw std::invalid_argument("Expected attached byte storage");
    storage = buffer->GetBackingStore();
  }
  const size_t offset = array->ByteOffset(), length = array->ByteLength();
  if (offset > storage->ByteLength() || length > storage->ByteLength() - offset)
    throw std::invalid_argument("Byte source is out of bounds");
  return {std::move(storage), offset, length};
}
Uint8View readUint8Array(V8Session& js, v8::Local<v8::Object> object) {
  auto view = readFfiBytes(js, object);
  auto buffer = object.As<v8::Uint8Array>()->Buffer();
  if (!buffer->IsArrayBuffer())
    throw std::invalid_argument("Expected an attached, unshared ArrayBuffer");
  if (buffer
          ->HasPrivate(
              js.getContextLocal(),
              v8::Private::ForApi(js.isolate, str(js, "flax.webgpu.mapping")))
          .FromMaybe(false))
    throw std::invalid_argument(
        "Mapped GPU buffers require copied byte access");
  if (!buffer->IsDetachable())
    throw std::invalid_argument(
        "Non-detachable buffers require copied byte access");
  if (view.storage->IsShared() || view.storage->IsResizableByUserJavaScript() ||
      view.storage->IsImmutable())
    throw std::invalid_argument("Expected fixed, mutable, unshared storage");
  return view;
}
void setRuntimeWakeupPort(V8Session& js, int64_t port) {
  if (!js.wakeup) js.wakeup = std::make_shared<RuntimeWakeup>();
  js.wakeup->port = port;
  const std::weak_ptr<RuntimeWakeup> weak = js.wakeup;
  v8rt::V8PlatformHolder::setForegroundWakeup(js.isolate, &js, [weak] {
    if (auto value = weak.lock()) value->notify();
  });
}
void installModuleController(V8Session& js, v8::Local<v8::Object> importer,
                             v8::Local<v8::Object> controller) {
  if (js.modules)
    throw std::invalid_argument("A module loader is already installed");
  auto modules = std::make_shared<FlaxModules>(&js, asFunction(js, importer));
  try {
    modules->install(controller);
  } catch (const FlaxModuleFailure&) {
    throw V8PendingException{};
  }
  js.modules = std::move(modules);
  js.isolate->SetHostImportModuleDynamicallyCallback(
      FlaxModules::importDynamic);
  js.isolate->SetHostImportModuleWithPhaseDynamicallyCallback(
      FlaxModules::importWithPhase);
  js.isolate->SetHostInitializeImportMetaObjectCallback(
      FlaxModules::importMeta);
}
JointCell* bindDartPeer(V8Session& js, v8::Local<v8::Object> object,
                        Dart_Handle target, Dart_Handle origin, bool,
                        void (*cleanup)(void*), void* data) {
  if (!js.heap)
    throw std::runtime_error("Detached runtimes cannot bind Dart peers");
  return js.heap->Bind(&js, object, target, origin, cleanup, data);
}
void releaseDartPeer(V8Session& js, JointCell* cell) {
  if (!js.heap)
    throw std::runtime_error("Detached runtimes cannot bind Dart peers");
  js.heap->Release(cell);
}
bool bindOwnedDartPeer(V8Session& js, v8::Local<v8::Object> object,
                       Dart_Handle target) {
  return js.heap && js.heap->BindOwned(&js, object, target);
}
bool unlinkOwnedDartPeer(V8Session& js, v8::Local<v8::Object> object) {
  return js.heap && js.heap->UnlinkOwned(&js, object);
}
uint64_t jointCellCount(V8Session& js) {
  return js.heap ? js.heap->cell_count() : 0;
}
void closeEngineRuntime(V8Session& js) { retireWorkerRuntime(js); }
void notifyEngineWork(V8Session&) {}
void shutdownJointHeap() { JointHeap::ShutdownCurrent(); }
void notifyIdleJointHeap() { JointHeap::NotifyIdleCurrent(); }
}  // namespace flax
using flax::V8Scope;
using flax::V8Session;
#include "workers.inc"
