#if defined(FLAX_FFI_TESTING)
void flaxFfiCollectJs(flax::V8Session& js) {
  flax::V8Scope scope(&js);
  if (js.heap && js.heap->cell_count() != 0) {
    // Real Sessions need joint tracing on the idle owner thread.
    js.heap->ScheduleIdle();
    js.heap->Request(true);
    return;
  }
  js.isolate->ClearKeptObjects();
  js.isolate->LowMemoryNotification();
  if (js.heap) Dart_FlaxCollect(false, true);
}
#endif
