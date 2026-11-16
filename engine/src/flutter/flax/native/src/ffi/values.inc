// Primitive results and property values for the concrete V8 FFI implementation.
template <class T>
flax::V8Value jsValue(flax::V8Session&, v8::Local<T> value) {
  return value;
}
flax::V8Value jsValue(flax::V8Session& js, bool value) {
  return v8::Boolean::New(js.isolate, value);
}
template <class T,
          std::enable_if_t<std::is_arithmetic_v<T> && !std::is_same_v<T, bool>,
                           int> = 0>
flax::V8Value jsValue(flax::V8Session& js, T value) {
  return v8::Number::New(js.isolate, static_cast<double>(value));
}
template <class Object, class Key, class Value>
void setValue(flax::V8Session& js, v8::Local<Object> object, Key key,
              Value value) {
  flax::set(js, object, key, jsValue(js, value));
}
v8::Local<v8::String> string16(flax::V8Session& js,
                               const std::u16string& text) {
  return flax::str16(js, text.data(), text.size());
}
flax::V8Value callFunction(flax::V8Session& js,
                           v8::Global<v8::Function>& function,
                           std::initializer_list<flax::V8Value> args) {
  return flax::call(js, function.Get(js.isolate), v8::Undefined(js.isolate),
                    args.begin(), args.size());
}
