// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

// V8 platform queues and per-isolate native metadata used by concrete sessions.
#ifndef FLUTTER_FLAX_NATIVE_SRC_V8_V8_CORE_H_
#define FLUTTER_FLAX_NATIVE_SRC_V8_V8_CORE_H_

#include "v8config.h"
// The locked SDK uses the ordinary arm64 calling convention.
#undef V8_PRESERVE_MOST
#define V8_PRESERVE_MOST
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>

#include "libplatform/libplatform.h"
#include "v8.h"

namespace v8rt {

std::unique_ptr<v8::Platform> createForegroundPlatform(v8::Platform* base);

//==============================================================================
// Forward Declarations
//==============================================================================

struct IsolateData;

//==============================================================================
// V8 Platform Management
//==============================================================================

/// Manages the V8 platform singleton.
/// Ensures the platform is initialized and disposed only once.
/// Thread-safe.
///
/// The platform must be initialized before any V8 isolate is created.
/// The platform must be disposed before process exit to avoid random
/// failures from tasks still in the delayed task queue.
class V8PlatformHolder {
 public:
  /// Initialize the V8 platform.
  /// \param thread_pool_size 0 for default (V8 uses min(N-1, 16) where N =
  /// cores)
  /// \param init_callback Called once during first initialization for custom
  /// setup
  template <typename InitCallback>
  static void initializePlatform(int thread_pool_size,
                                 InitCallback&& init_callback) {
    std::lock_guard<std::mutex> guard(mutex_);
    if (is_initialized_) {
      return;
    }
    is_initialized_ = true;
    init_callback();
    default_platform_ = v8::platform::NewDefaultPlatform(thread_pool_size);
    platform_ = createForegroundPlatform(default_platform_.get());
    v8::V8::InitializePlatform(platform_.get());
    v8::V8::Initialize();
  }

  /// Dispose the V8 platform.
  /// Should be called before process exit.
  static void disposePlatform() {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!is_initialized_ || is_disposed_) {
      return;
    }
    is_disposed_ = true;
    v8::V8::Dispose();
    v8::V8::DisposePlatform();
    platform_ = nullptr;
    default_platform_ = nullptr;
  }

  /// Check if the platform is initialized.
  static bool isInitialized() {
    std::lock_guard<std::mutex> guard(mutex_);
    return is_initialized_ && !is_disposed_;
  }

  static std::shared_ptr<v8::TaskRunner> foregroundTaskRunner(
      v8::Isolate* isolate) {
    return platform_->GetForegroundTaskRunner(isolate);
  }

  static v8::Platform* platform() { return platform_.get(); }

  static void setForegroundWakeup(v8::Isolate*, const void* owner,
                                  std::function<void()> callback);

  static void pumpForegroundTasks(v8::Isolate* isolate) {
    // Non-blocking and bounded: run only while the host has entered the
    // runtime.
    int count = 0;
    while (count < 64 && v8::platform::PumpMessageLoop(
                             default_platform_.get(), isolate,
                             v8::platform::MessageLoopBehavior::kDoNotWait))
      ++count;
    if (count == 64) notifyPendingForegroundTasks(isolate);
  }

  static void notifyIsolateShutdown(v8::Isolate* isolate) {
    closeForegroundTasks(isolate);
    v8::platform::NotifyIsolateShutdown(default_platform_.get(), isolate);
  }

  V8PlatformHolder() = delete;
  V8PlatformHolder(const V8PlatformHolder&) = delete;
  V8PlatformHolder& operator=(const V8PlatformHolder&) = delete;

 private:
  static std::mutex mutex_;
  static void notifyPendingForegroundTasks(v8::Isolate*);
  static void closeForegroundTasks(v8::Isolate*);
  static std::unique_ptr<v8::Platform> default_platform_;
  static std::unique_ptr<v8::Platform> platform_;
  static bool is_initialized_;
  static bool is_disposed_;
};

//==============================================================================
// Isolate Data Slots
//==============================================================================

/// Well-known slots for data associated with a V8 isolate.
constexpr int kIsolateDataSlot = 0;

//==============================================================================
// Per-Isolate Data
//==============================================================================

/// Data associated with each V8 isolate.
/// Stored in the isolate's embedder slot.
struct IsolateData {
  explicit IsolateData(v8::Isolate* isolate) noexcept : isolate_(isolate) {}

  /// Get or create the private key for native state.
  v8::Local<v8::Private> nativeStateKey() {
    return getOrCreatePrivateKey(native_state_key_, "v8rt:nativeState");
  }

  //----------------------------------------------------------------------------
  // Isolate Data Accessors
  //----------------------------------------------------------------------------

  /// Get IsolateData from an isolate.
  /// Returns nullptr if no IsolateData is associated.
  static IsolateData* fromIsolate(v8::Isolate* isolate) noexcept {
    return static_cast<IsolateData*>(isolate->GetData(kIsolateDataSlot));
  }

  /// Associate this IsolateData with its isolate.
  void attachToIsolate() noexcept { isolate_->SetData(kIsolateDataSlot, this); }

 private:
  v8::Local<v8::Private> getOrCreatePrivateKey(v8::Eternal<v8::Private>& key,
                                               const char* name) {
    if (key.IsEmpty()) {
      v8::Local<v8::String> key_name =
          v8::String::NewFromUtf8(isolate_, name,
                                  v8::NewStringType::kInternalized)
              .ToLocalChecked();
      key.Set(isolate_, v8::Private::New(isolate_, key_name));
    }
    return key.Get(isolate_);
  }

  v8::Isolate* isolate_;
  v8::Eternal<v8::Private> native_state_key_;
};

struct IsolateConfig {
  v8::MicrotasksPolicy microtasks_policy = v8::MicrotasksPolicy::kExplicit;
};

/// Create a new V8 isolate with the given configuration.
/// The caller owns the returned isolate and must dispose it.
/// Returns nullptr on failure.
v8::Isolate* createIsolate(const IsolateConfig& config);

// The caller holds the isolate's Locker and HandleScope.
v8::Local<v8::Context> createContext(v8::Isolate*, v8::MicrotaskQueue*);

//==============================================================================
// Context Embedder Data Indices
//==============================================================================

struct ContextEmbedderIndex {
  static constexpr int kRuntime = 0;
  static constexpr int kContextTag = 1;
};
extern int const RuntimeContextTag;
extern void* const RuntimeContextTagPtr;

// Reset before the owning Context is disposed.
struct UnhandledPromiseRejection {
  v8::Global<v8::Promise> promise;
  v8::Global<v8::Message> message;
  v8::Global<v8::Value> value;
};

}  // namespace v8rt

#endif  // FLUTTER_FLAX_NATIVE_SRC_V8_V8_CORE_H_
