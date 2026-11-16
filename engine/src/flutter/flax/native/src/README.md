# Engine-owned Native Implementation

`runtime.cpp` implements the experimental function table directly with V8: synchronous entry,
value IDs, object identity, conversion, host callbacks, exceptions, microtasks, and
teardown. `joint_gc.cc` attaches conditional edges between actual Dart and JS
objects using Dart weak handles and V8 CppHeap. One heap belongs to the Flutter
UI isolate; each runtime owns an independent Context and microtask queue.
`engine.h` declares the concrete V8 session, direct value helpers and native Uint8Array view inspection.
Temporary arguments and results remain Local values inside one owning V8 scope.
Only retained ABI values, intrinsics, modules and callbacks use Global handles.
Binding a value to a Dart facade weakens that exact retained handle; independent
retains remain strong. Weak metadata callbacks reset their own handle and mark
the record for owner cleanup. Outermost scope exit and Context teardown release
the captured native state after the first GC callback has returned.
`value_id.h` allocates opaque
engine-namespaced IDs without reuse or wraparound.

Public C ABI 2 is unchanged. `engine_gc.h` defines the separate internal GC
extension. `engine_binding.h` extension 8 includes generic Type handles and shares primitive numeric typed lists,
ByteData and ByteBuffer through the same byte lease. BigInt uses exact decimal text
in the primitive ABI; native ABI 2 remains unchanged.
The copying entry acquires a Dart Uint8List address only after allocating the destination
ArrayBuffer, copies once and immediately releases it. It also accepts readonly sources.
No JS or allocating Dart operation runs while that address is acquired. Copied JS byte
ranges can be owned by external Dart data with `buffer_free` as its native finalizer;
the allocator does not depend on runtime lifetime.
`runtime.cpp` owns concrete V8 BackingStore leases: Dart storage is pinned through
`dart_flax_api.h`, and JS-origin storage stays live through Dart external-data finalizers.
Unpinning runs on the owning UI thread and VM shutdown retires remaining roots.
V8 retains BackingStore ownership across exported byte views and transfers.
Readonly, shared, resizable and detached storage is rejected. The maintained V8 SDK
must disable sandboxing; no implicit copy fallback is used for this binding contract.
macOS and Android select V8 JIT; iOS selects statically linked V8 jitless with uncaged
CppGC. The simulator and device use matching collector flags.
The runtime implementation is copied from Flax revision recorded in
`../../source.lock.json`; reused V8 infrastructure keeps its upstream license in
`v8/LICENSE`. Applications load these operations from the maintained Flutter framework,
without building or packaging another bridge library.

Dedicated Workers use `engine_workers.h` and `v8/workers.inc`.
Their V8 Isolates have no joint Dart heap; explicit handles and host callbacks belong
to the creating background Dart isolate. V8 Lockers allow that isolate to migrate
between scheduler threads. Foreground tasks wake its native port and microtasks run
at host checkpoints. Dart-owned shared-buffer leases and object peers are rejected.
Native channel interruption precedes runtime disposal and never calls Dart from a
foreign thread. Ordinary runtime creation retains its Flutter UI isolate check.

In the staged comparison mode, ordinary V8 external-memory collection requests
coalesce their Dart follow-ups for 8 ms on the owner runner. This avoids a full Dart pass for every transferred buffer.
V8 accounting/collection, ordinary JS allocation pressure, forced/last-resort
collections and direct Dart requests keep their existing paths. An actual Dart trace
cancels pending external work, and the delayed task holds only a weak heap reference.
The fixed point and explicit disposal are unchanged; peak memory can increase and
individual full-collection pauses remain.

Detached Worker Promise rejection callbacks queue native Promise/reason references and
release them when the owning host checkpoint drains the records. JS event handlers run
after the microtask checkpoint. Error locations use captured exception frames rather
than a new Message at the reporting helper.

## One-way joint GC

The collector uses one-way confirmation by default. The initial Pixel 4
Android arm64 Release/AOT trial is recorded in
`flax-joint-gc-one-way-20261108-1/TRIAL.md`.
`../../tools/apply_dart_patch.py` reconstructs the tested Dart VM from the SDK
revision in `../../patches/dart_revision`. The consolidated `dart.patch` and
`dart-ffi.patch` apply only to that exact upstream revision. Obsolete partial
patches are rejected rather than upgraded or reset in place.

Owner-local Dart collections keep JS-to-Dart targets and trace their Dart
references normally. They post a coalesced owner request. JS activity and
Flutter idle notifications share its one-second confirmation window. A recent
frame postpones idle-only work for one second. An eligible V8 major can run
fresh staged Dart marking before the deadline. The gate admits the UI isolate
with at most one eligible Dart Worker in the same group. Failed admission
preserves the peers and retries. After a further one-second grace period, the
owner can run staged joint collection from a safe task outside Dart and JS
jobs. The fallback forces a JS pass for wrappers whose Dart targets still
have roots. Aborted passes and requests received during collection queue a
fresh batch.

The private `flax_experiment_incremental_joint(1)` call acknowledges the
default policy for existing comparison fixtures. Mode `0` selects the staged
control before binding bridge peers.
