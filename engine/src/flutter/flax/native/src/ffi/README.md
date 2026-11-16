# Direct C ABI support

Apple arm64 builds include this optional engine extension. Its checked table is
`FlaxEngineFfiApi` version 1; native ABI 2 is unchanged. JavaScript package installation
is controlled by Core, and ordinary target calls stay in concrete V8/native code.

`runtime.inc` owns loading, binding and retirement, `types.inc` owns ABI layouts,
`memory.inc` owns byte access, and `callbacks.inc` owns callback queues and finalizers.
V8 callbacks convert concrete Local values and encode ReturnValue results directly.
The same V8Session owns byte storage, independent callback contexts and lifecycle
operations; no JSI value or internal ABI facade is involved. The runtime translation
unit includes the common implementation once. The concrete collection hook and other
test controls are guarded by FLAX_FFI_TESTING and excluded from normal engine builds.
Earlier prototype/JSI receipts remain historical evidence rather than acceptance of
this implementation.

`webgpu_commands.inc` installs the internal `__flaxFfiMemory.installWebGpuCommands`
capability. It validates existing Dawn bindings and adds ordinary V8 callbacks for seven
queue/render-pass commands. Resource metadata borrows handles with the existing weak
native-state cleanup; JS peers/finalizers retain ownership. Session/library checks,
callback errors and call retirement use the same FFI State. Closing WebGPU invalidates
its shared command token before releasing resources. Unsupported arguments use the
original JS implementation; BufferSource paths consistently use intrinsic storage,
view ranges and element types rather than mutable JS properties.

`ffi-script.inc` is generated from the matching `@flax/ffi` package for independent
callback runtimes. In the Flax repository, run `node tool/ffi_bundle.mjs` with the
package directory, a dependency directory containing its npm lockfile and installed
Buffer dependencies, and this output file. The dependency receipt and notices accompany
the generated source. Do not edit the embedded script by hand.

Libffi 3.4.8 sources and generated Apple arm64 headers are pinned under
`third_party/libffi`. Callbacks use its precompiled trampoline table. No generated RX
instructions or Dart calls are allowed on foreign native threads. Native producers
must be stopped and joined before callback entries are released.
