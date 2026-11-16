// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

/// \file v8_core.cpp
/// \brief Implementation of shared V8 infrastructure.

#include "v8_core.h"

#include <cstdio>
#include <map>
#include <vector>

#include "v8-cppgc.h"

namespace v8rt {

#include "foreground_tasks.inc"

//==============================================================================
// V8PlatformHolder Static Members
//==============================================================================

std::mutex V8PlatformHolder::mutex_;
std::unique_ptr<v8::Platform> V8PlatformHolder::default_platform_;
std::unique_ptr<v8::Platform> V8PlatformHolder::platform_;
bool V8PlatformHolder::is_initialized_ = false;
bool V8PlatformHolder::is_disposed_ = false;

//==============================================================================
// Runtime Context Tag
//==============================================================================

int const RuntimeContextTag = 0x7e7f75;
void* const RuntimeContextTagPtr =
    const_cast<void*>(static_cast<const void*>(&RuntimeContextTag));

//==============================================================================
// Isolate Creation
//==============================================================================

v8::Isolate* createIsolate(const IsolateConfig& config) {
  v8::Isolate::CreateParams create_params;
  v8::CppHeapCreateParams cpp_params({});
  cpp_params.marking_support = cppgc::Heap::MarkingType::kAtomic;
  cpp_params.sweeping_support = cppgc::Heap::SweepingType::kAtomic;
  create_params.cpp_heap =
      v8::CppHeap::Create(V8PlatformHolder::platform(), cpp_params).release();

  // Set up array buffer allocator
  create_params.array_buffer_allocator_shared =
      std::shared_ptr<v8::ArrayBuffer::Allocator>(
          v8::ArrayBuffer::Allocator::NewDefaultAllocator());

  v8::Isolate* isolate = v8::Isolate::Allocate();
  if (!isolate) return nullptr;
  auto* isolate_data = new IsolateData(isolate);

  v8::Isolate::Initialize(isolate, create_params);

  isolate_data->attachToIsolate();

  // Configure microtasks policy
  isolate->SetMicrotasksPolicy(config.microtasks_policy);

  return isolate;
}

v8::Local<v8::Context> createContext(v8::Isolate* isolate,
                                     v8::MicrotaskQueue* microtasks) {
  auto global = v8::ObjectTemplate::New(isolate);
  return v8::Context::New(isolate, nullptr, global, {}, {}, microtasks);
}

}  // namespace v8rt
