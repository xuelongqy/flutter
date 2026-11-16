struct IsolatedHandler {
  std::unique_ptr<flax::V8Session> js;
  std::shared_ptr<State> state;
  v8::Global<v8::Function> function;
  IsolatedHandler(const std::string& source, const std::string& context)
      : js(flax::V8Session::create(true)), state(std::make_shared<State>()) {
    flax::V8Scope scope(js.get());
    try {
      installGlobals(nullptr, *js, state);
      flax::evaluate(*js, ffiScript, "flax:isolated-ffi");
      auto code = "(function(context) { 'use strict'; return (" + source +
                  "); })(" + context + ")";
      auto result = flax::evaluate(*js, code, "flax:isolated-ffi-callback");
      if (!result->IsFunction())
        fail(*js, "Isolated callback source must evaluate to a function");
      function.Reset(js->isolate, result.As<v8::Function>());
    } catch (const flax::V8PendingException&) {
      auto error = scope.error();
      state->close();
      throw error;
    } catch (...) {
      state->close();
      throw;
    }
  }
  ~IsolatedHandler() {
    flax::V8Scope scope(js.get());
    function.Reset();
    state->close();
  }
};

struct Callback : std::enable_shared_from_this<Callback> {
  Callback() { ++liveCallbacks; }
  ~Callback() {
    if (closure) ffi_closure_free(closure);
    if (stopImage) {
      stopImage.reset();
      if (auto owner = state.lock()) owner->metadataChanged();
    }
    --liveCallbacks;
  }
  std::weak_ptr<State> state;
  flax::V8Session* ownerJs = nullptr;
  std::shared_ptr<Binding> binding;
  v8::Global<v8::Function> strong, weak;
  ffi_closure* closure = nullptr;
  void* address = nullptr;
  std::atomic<size_t> active{0};
  std::atomic<bool> accepting{true};
  std::string mode, source, context;
  Slot exceptional;
  std::mutex isolatedMutex;
  std::unordered_map<std::thread::id, std::unique_ptr<IsolatedHandler>>
      isolated;
  struct Copy {
    size_t argument, lengthArgument;
  };
  std::vector<Copy> copies;
  size_t maxPending = 1024, maxBytes = 16 * 1024 * 1024;
  std::atomic<size_t> pending{0}, pendingBytes{0};
  std::shared_ptr<Binding> stop;
  std::shared_ptr<Image> stopImage;
  void* stopToken = nullptr;
  bool stopped = false;
  void stopProducer() {
    if (!stop || stopped) return;
    accepting = false;
    if (auto owner = state.lock()) owner->cancelDeliveries(nullptr, this);
    stopped = true;
    if (stop->arguments.empty())
      reinterpret_cast<void (*)(void)>(stop->address)();
    else
      reinterpret_cast<void (*)(void*)>(stop->address)(stopToken);
    stopImage.reset();
    if (auto owner = state.lock()) owner->metadataChanged();
  }
};
struct SyncDelivery {
  std::mutex mutex;
  std::condition_variable ready;
  bool done = false;
  bool cancelled = false;
  bool ownerCallError = false;
  Slot result;
  std::string error;
  void finish(std::string failure = {}, bool cancel = false,
              bool ownerError = false) {
    std::lock_guard<std::mutex> lock(mutex);
    if (done) return;
    error = std::move(failure);
    cancelled = cancel;
    ownerCallError = ownerError;
    done = true;
    ready.notify_one();
  }
};
#ifdef FLAX_FFI_TESTING
std::mutex deliveryTestMutex;
std::condition_variable deliveryTestReady;
bool deliveryTestPaused = false;
std::atomic<uint64_t> deliveryTestHeld{0};
std::atomic<uint64_t> listenerTestBytes{0}, listenerTestReleases{0};
void pauseCompletedDeliveryForTest() {
  std::unique_lock<std::mutex> lock(deliveryTestMutex);
  if (!deliveryTestPaused) return;
  ++deliveryTestHeld;
  deliveryTestReady.wait(lock, [] { return !deliveryTestPaused; });
  --deliveryTestHeld;
}
#endif
struct Message {
  std::weak_ptr<Callback> callback;
  std::vector<Slot> arguments;
  std::string error;
  size_t bytes = 0;
  std::shared_ptr<SyncDelivery> synchronous;
  ~Message() {
#ifdef FLAX_FFI_TESTING
    listenerTestBytes -= bytes;
    if (bytes) ++listenerTestReleases;
#endif
    if (auto owner = callback.lock()) {
      --owner->pending;
      owner->pendingBytes -= bytes;
    }
  }
};
thread_local Callback* executingCallback = nullptr;
void queueError(const std::shared_ptr<State>& state, std::string error,
                bool synchronous = false) {
  if (asyncError) {
    *asyncError = std::move(error);
    return;
  }
  auto message = std::make_shared<Message>();
  message->error = std::move(error);
  {
    std::lock_guard<std::mutex> lock(state->queueMutex);
    if (synchronous && state->ownerCalls) {
      state->foreignCallbackError = message->error;
      return;
    }
    if (state->messages.size() > 1024) return;
    state->messages.push_back(message);
  }
  state->wake();
}
void callbackResult(flax::V8Session& js, State& state, Callback& callback,
                    v8::Local<v8::Function> function, void* result,
                    void** arguments) {
  struct Current {
    Callback* previous = executingCallback;
    explicit Current(Callback* value) { executingCallback = value; }
    ~Current() { executingCallback = previous; }
  } current(&callback);
  flax::V8Scope scope(&js);
  try {
    std::vector<flax::V8Value> values;
    for (size_t i = 0; i < callback.binding->arguments.size(); ++i)
      values.push_back(
          output(js, *callback.binding->arguments[i], arguments[i]));
    auto value = flax::call(js, function, v8::Undefined(js.isolate),
                            values.data(), values.size());
    if (value->IsObject()) {
      auto then = flax::get(js, flax::asObject(js, value), "then");
      if (then->IsObject() && flax::asObject(js, then)->IsFunction())
        fail(js, "Synchronous native callbacks cannot return a Promise");
    }
    if (callback.binding->result->kind != Type::Void) {
      Slot converted(callback.binding->result->size());
      input(js, state, *callback.binding->result, value, converted);
      // A temporary string or borrowed JS buffer cannot outlive the native
      // callback.
      if (callback.binding->result->kind == Type::Pointer &&
          (!converted.string.empty() || converted.source.storage))
        fail(js,
             "Callback pointer results must use an explicitly retained "
             "bigint address");
      std::memcpy(result, converted.data(), callback.binding->result->size());
    }
  } catch (const flax::V8PendingException&) {
    throw scope.error();
  }
}
uint64_t nativeLength(const NativeType& type, const void* value) {
  switch (type.kind) {
    case Type::I8: {
      auto n = load<int8_t>(value);
      if (n < 0) throw std::invalid_argument("Negative callback length");
      return n;
    }
    case Type::U8:
      return load<uint8_t>(value);
    case Type::I16: {
      auto n = load<int16_t>(value);
      if (n < 0) throw std::invalid_argument("Negative callback length");
      return n;
    }
    case Type::U16:
      return load<uint16_t>(value);
    case Type::I32: {
      auto n = load<int32_t>(value);
      if (n < 0) throw std::invalid_argument("Negative callback length");
      return n;
    }
    case Type::U32:
      return load<uint32_t>(value);
    case Type::I64: {
      auto n = load<int64_t>(value);
      if (n < 0) throw std::invalid_argument("Negative callback length");
      return n;
    }
    case Type::U64:
      return load<uint64_t>(value);
    default:
      throw std::invalid_argument(
          "Callback copy length must have an integer type");
  }
}
void dispatchCallback(ffi_cif*, void* result, void** arguments,
                      void* data) noexcept {
  auto* raw = static_cast<Callback*>(data);
  ++raw->active;
  struct Exit {
    Callback* callback;
    ~Exit() {
      auto state = callback->state.lock();
      --callback->active;
      if (state && state->retiring) state->wake();
    }
  } exit{raw};
  const auto size = raw->binding->result->kind == Type::Void
                        ? 0
                        : raw->binding->result->size();
  if (size) std::memcpy(result, raw->exceptional.data(), size);
  auto state = raw->state.lock();
  if (!state || !raw->accepting || state->closed || state->closing ||
      state->retiring)
    return;
  bool ownerCallError = false;
  try {
    auto callback = raw->shared_from_this();
    if (raw->mode == "threadsafe" &&
        state->owner != std::this_thread::get_id()) {
      auto message = std::make_shared<Message>();
      auto delivery = std::make_shared<SyncDelivery>();
      delivery->result = Slot(raw->binding->result->size());
      message->synchronous = delivery;
      for (size_t i = 0; i < raw->binding->arguments.size(); ++i) {
        message->arguments.emplace_back(raw->binding->arguments[i]->size());
        std::memcpy(message->arguments.back().data(), arguments[i],
                    raw->binding->arguments[i]->size());
      }
      {
        std::lock_guard<std::mutex> lock(state->queueMutex);
        if (!raw->accepting || state->closed || state->closing ||
            state->retiring)
          return;
        if (state->ownerCalls) {
          ownerCallError = true;
          throw std::runtime_error(
              "Synchronous owner FFI call would deadlock; use callAsync");
        }
        if (raw->pending >= raw->maxPending)
          throw std::runtime_error("FFI callback notification queue is full");
        ++raw->pending;
        message->callback = callback;
        state->messages.push_back(message);
      }
      state->wake();
      std::unique_lock<std::mutex> lock(delivery->mutex);
      delivery->ready.wait(lock, [&] { return delivery->done; });
#ifdef FLAX_FFI_TESTING
      pauseCompletedDeliveryForTest();
#endif
      // A later close cannot revoke a result or exception already delivered by
      // JS.
      if (delivery->cancelled) return;
      // A completed JS failure belongs to its delivery, not an unrelated owner
      // call.
      ownerCallError = delivery->ownerCallError;
      if (!delivery->error.empty()) throw std::runtime_error(delivery->error);
      if (size) std::memcpy(result, delivery->result.data(), size);
      return;
    }
    if (raw->mode == "listener") {
      size_t totalBytes = 0;
      std::vector<size_t> lengths;
      for (auto& copy : raw->copies) {
        const auto length =
            nativeLength(*raw->binding->arguments[copy.lengthArgument],
                         arguments[copy.lengthArgument]);
        if (length > raw->maxBytes - totalBytes)
          throw std::runtime_error(
              "FFI callback copied payload limit exceeded");
        totalBytes += length;
        lengths.push_back(length);
      }
      auto message = std::make_shared<Message>();
      {
        std::lock_guard<std::mutex> lock(state->queueMutex);
        if (raw->pending >= raw->maxPending)
          throw std::runtime_error("FFI callback notification queue is full");
        if (raw->pendingBytes > raw->maxBytes - totalBytes)
          throw std::runtime_error(
              "FFI callback copied payload limit exceeded");
        ++callback->pending;
        callback->pendingBytes += totalBytes;
        message->callback = callback;
        message->bytes = totalBytes;
#ifdef FLAX_FFI_TESTING
        listenerTestBytes += totalBytes;
#endif
      }
      for (size_t i = 0; i < raw->binding->arguments.size(); ++i) {
        message->arguments.emplace_back(raw->binding->arguments[i]->size());
        std::memcpy(message->arguments.back().data(), arguments[i],
                    raw->binding->arguments[i]->size());
      }
      for (size_t i = 0; i < raw->copies.size(); ++i) {
        const auto& copy = raw->copies[i];
        const auto length = lengths[i];
        auto pointer = load<const uint8_t*>(arguments[copy.argument]);
        if (!pointer && length)
          throw std::runtime_error("Null callback copy source");
        auto& slot = message->arguments[copy.argument];
        if (length) slot.string.assign(pointer, pointer + length);
        store(slot.data(), slot.string.empty() ? nullptr : slot.string.data());
      }
      {
        std::lock_guard<std::mutex> lock(state->queueMutex);
        if (!raw->accepting || state->closed || state->closing ||
            state->retiring)
          return;
        state->messages.push_back(message);
      }
      state->wake();
      return;
    }
    if (raw->mode == "isolated") {
      IsolatedHandler* handler;
      {
        std::lock_guard<std::mutex> lock(raw->isolatedMutex);
        auto& entry = raw->isolated[std::this_thread::get_id()];
        if (!entry)
          entry = std::make_unique<IsolatedHandler>(raw->source, raw->context);
        handler = entry.get();
      }
      flax::V8Scope isolatedScope(handler->js.get());
      callbackResult(*handler->js, *handler->state, *raw,
                     handler->function.Get(handler->js->isolate), result,
                     arguments);
      return;
    }
    if (state->owner != std::this_thread::get_id())
      throw std::runtime_error(
          "Synchronous FFI callback requires its owner "
          "isolate/thread; use listener or isolated mode");
    std::optional<tonic::DartIsolateScope> isolate;
    if (state->runtime) {
      isolate.emplace(state->runtime->owner);
      Dart_EnterScope();
    }
    struct Scope {
      bool entered;
      ~Scope() {
        if (entered) Dart_ExitScope();
      }
    } scope{state->runtime != nullptr};
    auto& js = state->runtime ? *state->runtime->js : *raw->ownerJs;
    std::optional<Entry> entry;
    std::optional<flax::V8Scope> nativeScope;
    if (state->runtime)
      entry.emplace(state->runtime);
    else
      nativeScope.emplace(&js);
    auto function = raw->weak.Get(js.isolate);
    if (function.IsEmpty()) return;
    callbackResult(js, *state, *raw, function, result, arguments);
  } catch (const std::exception& error) {
    if (raw->mode == "sync" && state->owner == std::this_thread::get_id() &&
        state->runtime && state->runtime->depth)
      state->callbackError = error.what();
    else
      queueError(state, error.what(), ownerCallError);
  } catch (...) {
    queueError(state, "Unknown native callback failure");
  }
}
flax::V8Value callbackOperation(flax::V8Session& js,
                                const std::shared_ptr<State>& state,
                                const std::shared_ptr<Library>& library,
                                const std::string& operation,
                                const flax::V8Info& args, size_t count) {
  if (operation == "registerCallback") {
    if (!state->runtime)
      fail(js,
           "Independent callback runtimes cannot retain new native callbacks");
    if (count != 3 || !args[2]->IsObject())
      fail(js, "Expected callback signature, handler and options");
    auto callback = std::make_shared<Callback>();
    callback->state = state;
    callback->ownerJs = &js;
    callback->binding = prepare(js, library, args[0]);
    callback->exceptional = Slot(callback->binding->result->size());
    auto signature = flax::asObject(js, args[0]);
    if (!flax::get(js, signature, "fixedArguments")->IsUndefined())
      fail(js, "Variadic callbacks are not supported by the C ABI");
    auto options = flax::asObject(js, args[2]);
    auto mode = flax::get(js, options, "mode");
    callback->mode = mode->IsUndefined() ? "sync" : text(js, mode);
    if (callback->mode != "sync" && callback->mode != "listener" &&
        callback->mode != "isolated" && callback->mode != "threadsafe")
      fail(js, "Unknown callback mode");
    if (!state->runtime && callback->mode == "listener")
      fail(js, "Listener callbacks require a scheduled Flax session");
    if (callback->mode == "isolated") {
      callback->source = text(js, args[1]);
      auto context = flax::get(js, options, "context");
      if (context->IsUndefined())
        callback->context = "null";
      else {
        auto json = flax::asObject(
            js, flax::get(js, js.getContextLocal()->Global(), "JSON"));
        auto stringify = flax::asFunction(js, flax::get(js, json, "stringify"));
        callback->context = flax::utf8(
            js,
            flax::call(js, stringify, v8::Undefined(js.isolate), &context, 1));
      }
      // Validate source before exposing a native address. Runtime instances
      // used by workers are independent; no closure, host object or UI runtime
      // is shared.
      IsolatedHandler validation(callback->source, callback->context);
    } else {
      if (!args[1]->IsObject() || !flax::asObject(js, args[1])->IsFunction())
        fail(js, "Expected a JavaScript callback", "ERR_INVALID_ARG_TYPE");
      auto function = flax::asFunction(js, flax::asObject(js, args[1]));
      callback->weak.Reset(js.isolate, function);
      callback->weak.SetWeak();
      callback->strong.Reset(js.isolate, function);
    }
    if (callback->mode == "listener" &&
        callback->binding->result->kind != Type::Void)
      fail(js, "Listener callbacks must return void");
    auto exceptional = flax::get(js, options, "exceptionalReturn");
    if (!exceptional->IsUndefined() &&
        callback->binding->result->kind != Type::Void)
      input(js, *state, *callback->binding->result, exceptional,
            callback->exceptional);
    if (callback->binding->result->kind == Type::Pointer &&
        (!callback->exceptional.string.empty() ||
         callback->exceptional.source.storage))
      fail(js,
           "Exceptional pointer results require an explicitly retained "
           "bigint address");
    auto stop = flax::get(js, options, "stop");
    if (!stop->IsUndefined()) {
      callback->stop = boundFunction(js, *state, stop);
      if (callback->stop->result->kind != Type::Void ||
          callback->stop->arguments.size() > 1 ||
          (!callback->stop->arguments.empty() &&
           callback->stop->arguments[0]->kind != Type::Pointer))
        fail(js,
             "Callback stop must be a bound void() or void(pointer) native "
             "function");
      callback->stopImage = callback->stop->library->image;
      callback->stopToken = pointer(js, flax::get(js, options, "stopToken"));
    }
    auto maxPending = flax::get(js, options, "maxPending"),
         maxBytes = flax::get(js, options, "maxBytes");
    if (!maxPending->IsUndefined())
      callback->maxPending = checkedSize(js, maxPending);
    if (!maxBytes->IsUndefined())
      callback->maxBytes = checkedSize(js, maxBytes);
    if (!callback->maxPending || !callback->maxBytes)
      fail(js, "Callback queue limits must be positive");
    auto copies = flax::get(js, options, "copies");
    if (!copies->IsUndefined()) {
      if (callback->mode != "listener" || !copies->IsObject() ||
          !flax::asObject(js, copies)->IsArray())
        fail(js, "Copied payloads require listener mode and a copies array");
      auto entries = flax::asArray(js, flax::asObject(js, copies));
      std::unordered_set<size_t> copied;
      for (size_t i = 0; i < entries->Length(); ++i) {
        auto copy = flax::asObject(js, flax::get(js, entries, i));
        auto arg = checkedSize(js, flax::get(js, copy, "argument"));
        auto len = checkedSize(js, flax::get(js, copy, "lengthArgument"));
        if (arg >= callback->binding->arguments.size() ||
            len >= callback->binding->arguments.size() ||
            callback->binding->arguments[arg]->kind != Type::Pointer ||
            !copied.insert(arg).second)
          fail(js, "Invalid copied callback argument");
        const auto kind = callback->binding->arguments[len]->kind;
        if (kind > Type::U64)
          fail(js, "Callback length argument must be an integer");
        callback->copies.push_back({arg, len});
      }
    }
    callback->closure = static_cast<ffi_closure*>(
        ffi_closure_alloc(sizeof(ffi_closure), &callback->address));
    if (!callback->closure)
      fail(js, "Could not allocate a precompiled callback entry",
           "ERR_RX_MEMORY_NOT_SUPPORTED");
    if (ffi_prep_closure_loc(callback->closure, &callback->binding->cif,
                             dispatchCallback, callback.get(),
                             callback->address) != FFI_OK)
      fail(js, "Could not prepare native callback", "ERR_FFI_CALL_FAILED");
    checkOpen(js, *state, *library);
    state->callbacks.emplace(callback->address, callback);
    return wrapPointer(js, callback->address);
  }
  if (count != 1) fail(js, "Expected one callback pointer");
  auto found = state->callbacks.find(pointer(js, args[0], true));
  if (found == state->callbacks.end() ||
      found->second->binding->library != library)
    fail(js, "Callback does not belong to this library");
  auto& callback = *found->second;
  if (operation == "unregisterCallback") {
    if (executingCallback == &callback)
      fail(js, "Cannot unregister an active callback", "ERR_INVALID_STATE");
    if (callback.stop && executingCallback &&
        executingCallback->state.lock() == state)
      fail(js, "Cannot stop a producer from inside a native callback",
           "ERR_INVALID_STATE");
    if (callback.stop)
      callback.stopProducer();
    else
      state->cancelDeliveries(nullptr, &callback);
    if (callback.active)
      fail(js, "Cannot unregister an active callback", "ERR_INVALID_STATE");
    state->callbacks.erase(callback.address);
  } else {
    if (callback.mode == "isolated")
      fail(js, "An isolated source handler has no weak JS closure");
    auto function = callback.weak.Get(js.isolate);
    if (function.IsEmpty()) fail(js, "Callback was garbage collected");
    if (operation == "refCallback")
      callback.strong.Reset(js.isolate, function);
    else
      callback.strong.Reset();
  }
  return v8::Undefined(js.isolate);
}
void State::drain(flax::V8Session& js) {
  completeCalls(js);
  std::string error;
  for (size_t turn = 0; turn < 64; ++turn) {
    std::shared_ptr<Message> message;
    {
      std::lock_guard<std::mutex> lock(queueMutex);
      if (messages.empty()) break;
      message = std::move(messages.front());
      messages.pop_front();
    }
    if (!message->error.empty()) {
      error = message->error;
      break;  // Report one error per checkpoint; leave later messages queued.
    }
    auto callback = message->callback.lock();
    if (!callback || !callback->accepting ||
        callback->binding->library->closed || closed || closing || retiring) {
      if (message->synchronous) message->synchronous->finish({}, true);
      continue;
    }
    auto function = callback->weak.Get(js.isolate);
    if (function.IsEmpty()) {
      if (message->synchronous) message->synchronous->finish();
      continue;
    }
    std::vector<void*> arguments;
    for (auto& slot : message->arguments) arguments.push_back(slot.data());
    try {
      ++callback->active;
      auto handler = flax::asFunction(js, flax::asObject(js, function));
      callbackResult(
          js, *this, *callback, handler,
          message->synchronous ? message->synchronous->result.data() : nullptr,
          arguments.data());
      --callback->active;
      if (message->synchronous) message->synchronous->finish();
    } catch (const std::exception& failure) {
      --callback->active;
      if (message->synchronous)
        message->synchronous->finish(failure.what());
      else {
        error = failure.what();
        break;
      }
    }
  }
  bool remaining;
  {
    std::lock_guard<std::mutex> lock(queueMutex);
    remaining = !messages.empty();
  }
  if (remaining) wake();
  if (!error.empty()) fail(js, error, "ERR_FFI_CALLBACK_FAILED");
}
void State::cancelDeliveries(Library* library, Callback* target) {
  std::lock_guard<std::mutex> lock(queueMutex);
  for (auto it = messages.begin(); it != messages.end();) {
    auto callback = (*it)->callback.lock();
    const bool revoked =
        closed || closing || retiring || (callback && !callback->accepting);
    const bool selected =
        (!target || callback.get() == target) &&
        (!library || !callback || callback->binding->library.get() == library);
    const bool discardNotification = callback && (target || library || revoked);
    if (selected && ((*it)->synchronous || discardNotification)) {
      if ((*it)->synchronous) {
        if (revoked)
          (*it)->synchronous->finish({}, true);
        else
          (*it)->synchronous->finish(
              "FFI synchronous delivery cancelled to avoid a wait cycle", false,
              true);
      }
      it = messages.erase(it);
    } else
      ++it;
  }
}
struct FinalizerPeer;
struct Finalization {
  Finalization() { ++liveFinalizers; }
  ~Finalization() {
    image.reset();
    if (auto owner = state.lock()) owner->metadataChanged();
    --liveFinalizers;
  }
  std::shared_ptr<Image> image;
  std::weak_ptr<State> state;
  std::atomic<bool> done{false};
  void (*cleanup)(void*) = nullptr;
  void* token = nullptr;
  uint64_t id = 0;
  FinalizerPeer* peer = nullptr;
  void releasePeer(flax::V8Session& js, bool detach = true);
  void finish() {
    if (done.exchange(true)) return;
    cleanup(token);
    image.reset();
  }
  void detach() {
    done = true;
    image.reset();
  }
};
struct FinalizerPeer {
  std::shared_ptr<Finalization> record;
  v8::Global<v8::Object> witness;
  v8::Isolate* isolate;
  int64_t externalSize;
  FinalizerPeer(std::shared_ptr<Finalization> record,
                v8::Local<v8::Object> owner, flax::V8Session& js, size_t size)
      : record(std::move(record)), isolate(js.isolate), externalSize(size) {
    ++liveFinalizerPeers;
    witness.Reset(isolate, owner);
    witness.SetWeak(
        this,
        [](const v8::WeakCallbackInfo<FinalizerPeer>& info) {
          auto* peer = info.GetParameter();
          // No V8 operation other than Reset is allowed in the first pass. Keep
          // the peer in its record until the owner checkpoint or retirement.
          peer->witness.Reset();
          if (peer->record && !peer->record->done) {
            if (auto owner = peer->record->state.lock()) {
              {
                std::lock_guard<std::mutex> lock(owner->queueMutex);
                if (owner->closed) return;
                owner->readyFinalizers.push_back(peer->record->id);
              }
              owner->wake();
            }
          }
        },
        v8::WeakCallbackType::kParameter);
    isolate->AdjustAmountOfExternalAllocatedMemory(externalSize);
  }
  ~FinalizerPeer() {
    witness.Reset();
    isolate->AdjustAmountOfExternalAllocatedMemory(-externalSize);
    --liveFinalizerPeers;
  }
};
struct FinalizerFactory {
  std::shared_ptr<Image> image;
  std::weak_ptr<State> state;
  ~FinalizerFactory() {
    image.reset();
    if (auto owner = state.lock()) owner->metadataChanged();
  }
};
void Finalization::releasePeer(flax::V8Session& js, bool detach) {
  if (!peer) return;
  flax::V8Scope scope(&js);
  auto* current = peer;
  if (detach && !current->witness.IsEmpty())
    if (auto owner = state.lock())
      callFunction(js, owner->detachFinalizer,
                   {current->witness.Get(js.isolate)});
  peer = nullptr;
  current->record.reset();
  delete current;
}
flax::V8Value makeFinalizer(flax::V8Session& js,
                            const std::shared_ptr<State>& state,
                            flax::V8Value value) {
  if (!state->runtime)
    fail(
        js,
        "Independent callback runtimes require explicit native memory release");
  auto binding = boundFunction(js, *state, value);
  if (binding->result->kind != Type::Void || binding->arguments.size() != 1 ||
      binding->arguments[0]->kind != Type::Pointer)
    fail(js, "NativeFinalizer requires a bound void(pointer) function");
  checkOpen(js, *state, *binding->library);
  auto factory = std::make_shared<FinalizerFactory>();
  factory->image = binding->library->image;
  factory->state = state;
  auto result = v8::Object::New(js.isolate);
  for (const char* name : {"attach", "detach"})
    setValue(
        js, result, name,
        flax::hostFunction(
            js, name, 0,
            [state, binding, factory, name,
             &js](const flax::V8Info& args) -> flax::V8Value {
              Entry entry(state->runtime);
              if (state->closed || state->retiring)
                fail(js, "FFI installation is closed", "ERR_INVALID_STATE");
              if (std::string(name) == "detach") {
                if (args.Length() != 1 || !args[0]->IsArray())
                  fail(js, "Expected finalizer attachment ids",
                       "ERR_INVALID_ARG_TYPE");
                auto ids = args[0].As<v8::Array>();
                std::vector<std::shared_ptr<Finalization>> pending;
                for (uint32_t i = 0; i < ids->Length(); ++i) {
                  auto id = checkedSize(js, flax::get(js, ids, i));
                  auto found = state->finalizers.find(id);
                  if (found == state->finalizers.end() || found->second->done)
                    fail(js, "Finalizer attachment is not pending",
                         "ERR_INVALID_STATE");
                  if (std::find(pending.begin(), pending.end(),
                                found->second) != pending.end())
                    fail(js, "Duplicate finalizer attachment id");
                  pending.push_back(found->second);
                }
                // Validate the whole group before consuming cancellation
                // responsibility.
                for (auto& record : pending) record->detach();
                for (auto& record : pending) record->releasePeer(js);
                for (auto& record : pending)
                  state->finalizers.erase(record->id);
                return v8::Undefined(js.isolate);
              }
              if (args.Length() != 3 || !args[0]->IsObject())
                fail(js, "Expected finalizer target, token and external size");
              auto externalSize = checkedSize(js, args[2]);
              auto record = std::make_shared<Finalization>();
              record->state = state;
              record->image = factory->image;
              record->cleanup =
                  reinterpret_cast<void (*)(void*)>(binding->address);
              record->token = pointer(js, args[1]);
              record->id = state->nextFinalizer++;
              auto owner = v8::Object::New(js.isolate);
              record->peer = new FinalizerPeer(record, owner, js, externalSize);
              v8::TryCatch attachmentError(js.isolate);
              try {
                callFunction(js, state->attachFinalizer, {args[0], owner});
                state->finalizers.emplace(record->id, record);
              } catch (...) {
                record->detach();
                // Set.add may insert then throw; unlink partial membership
                // without replacing the original JavaScript exception.
                if (!attachmentError.HasTerminated()) {
                  v8::TryCatch cleanupError(js.isolate);
                  auto function = state->detachFinalizer.Get(js.isolate);
                  flax::V8Value argv[] = {owner}, ignored;
                  const bool detached =
                      function
                          ->Call(js.getContextLocal(),
                                 v8::Undefined(js.isolate), 1, argv)
                          .ToLocal(&ignored);
                  (void)detached;
                }
                auto* peer = record->peer;
                record->peer = nullptr;
                peer->record.reset();
                delete peer;
                if (attachmentError.HasCaught()) {
                  attachmentError.ReThrow();
                  throw flax::V8PendingException{};
                }
                throw;
              }
              return jsValue(js, static_cast<double>(record->id));
            }));
  return result;
}

flax::V8Value memoryBind(FlaxRuntime* runtime, flax::V8Session& js,
                         const std::shared_ptr<State>& state,
                         const flax::V8Info& args, size_t count) {
  if (count != 2) fail(js, "Expected function pointer and signature");
  auto binding = prepare(js, state->addressLibrary, args[1]);
  binding->address = pointer(js, args[0]);
  binding->name = "nativeFunction";
  if (!binding->address) fail(js, "Cannot bind a null function pointer");
  return callable(runtime, js, state, binding);
}
