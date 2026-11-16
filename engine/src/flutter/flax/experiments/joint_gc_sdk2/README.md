# Adaptive joint confirmation GC

The existing `source.lock.json` is SDK integrity metadata: it records exact
manifest and library hashes so headers and binaries cannot be mixed. Its target
entries describe available SDK artifacts; they do not enable platform-specific
GC behavior.

The shared V8 patch and Flax selection use
`V8_EMBEDDER_CONFIRMATION_GC_VERSION` on every platform. The current rebuilt and
validated SDK2 artifact is macOS arm64. Android and iOS still use their recorded
SDK artifacts; their SDK2 rebuilds and validation have not been performed. Each
SDK producer adopting capability 2 must apply the same patch and rebuild matching
headers and libraries before refreshing its existing integrity metadata entry.

## SDK policy

[`../../patches/v8-joint-gc.patch`](../../patches/v8-joint-gc.patch) applies to
V8 15.4.80.15 at `e959d47215186f24e182a0503a52374c96569722`.
The capability requires matching rebuilt headers and libraries. Its
`CollectGarbageForEmbedderConfirmation()` entry requires the owner-held Locker,
an entered isolate and no entered Context or JavaScript job. Native stack
pointers are excluded; live values need ordinary V8 handles or traced roots.

The entry clears ordinary memory-pressure caches, runs a full reduce-memory
major with collect-all callback flags, completes V8/CppGC/ArrayBuffer sweeping,
and releases pooled chunks. It then reads committed and used V8 heap bytes once,
clamps their difference to zero, and admits further reduction only when slack
is at least 8 MiB and at least 10% of committed heap. A first phase below 50 ms
runs a second reduce-memory major with complete sweeping and pool release.
At 50 ms or more, it preserves the stock option of starting ordinary
reduce-memory incremental marking when enabled and stopped. The timer includes
the complete first sweep and pool release; cache cleanup precedes it.

Heap slack is a reduction heuristic. Ownership checks still require object and
cycle progress, stable equal-work memory levels, and supported session shutdown.
The slow path follows ordinary V8 scheduling without a new completion deadline.
Application throughput and process memory remain workload-dependent.

`CompleteGarbageCollectionSweeping()` completes ordinary unified sweeping and
releases pooled chunks without starting a major. Both methods require the same
owner/Locker/Context preconditions. The patch changes four V8 source files and
adds no fields, virtual methods, heap limits or global collection flags. Stock
OS memory-pressure entry points retain their behavior.

## Flax selection

Only the fresh routine calls in `JointHeap::Collect` and
`JointHeap::ConfirmAtDeadline` select this entry when the header capability is
version 2 or later. Undefined and version-1 headers retain the original
`MemoryPressureNotification(kCritical)` calls. Both existing active-mark
`LowMemoryNotification()` conservative completions remain unchanged.

Dart roots, joint epochs, weak processing, Worker reservations, owner and Context
checks, confirmation timing and session shutdown keep their existing contracts.
The first SDK major retains the collect-all callback flag used for deadline
admission. Optional follow-up work uses ordinary V8 task service. Public native
ABI 2 and UI protocol 24 remain unchanged.

Verify the exact SDK manifest and libraries through `tools/sdk_info.py`, rebuild
the maintained engine, and run the companion Flax `check:runtime` and focused
joint-GC, Worker and session-close acceptance on that matching engine.
