// Copyright 2026 The Flutter Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

precision highp float;

#include <impeller/types.glsl>

uniform sampler2D input_texture;

uniform FragInfo {
  float direction;
}
frag_info;

in highp vec2 v_texture_coords;
out f16vec4 frag_color;

float decode_srgb(float value) {
  float magnitude = abs(value);
  return magnitude <= 0.04045 ? value / 12.92
                             : sign(value) * pow((magnitude + 0.055) / 1.055, 2.4);
}

float encode_srgb(float value) {
  float magnitude = abs(value);
  return magnitude <= 0.0031308 ? value * 12.92
                              : sign(value) * (1.055 * pow(magnitude, 1.0 / 2.4) - 0.055);
}

void main() {
  vec4 sampled = texture(input_texture, v_texture_coords);
  float alpha = clamp(sampled.a, 0.0, 1.0);
  vec3 encoded = alpha == 0.0 ? vec3(0.0) : sampled.rgb / alpha;
  vec3 linear = vec3(decode_srgb(encoded.r), decode_srgb(encoded.g), decode_srgb(encoded.b));
  vec3 converted;
  if (frag_info.direction < 1.5) {
    converted = vec3(
        1.22494018 * linear.r - 0.22494018 * linear.g,
        -0.04205695 * linear.r + 1.04205695 * linear.g,
        -0.01963755 * linear.r - 0.07863605 * linear.g + 1.09827360 * linear.b);
  } else {
    converted = vec3(
        0.82246197 * linear.r + 0.17753803 * linear.g,
        0.03319420 * linear.r + 0.96680580 * linear.g,
        0.01708263 * linear.r + 0.07239744 * linear.g + 0.91051993 * linear.b);
  }
  vec3 result = vec3(encode_srgb(converted.r), encode_srgb(converted.g), encode_srgb(converted.b));
  // Preserve extended RGB; only alpha is bounded before re-premultiplication.
  frag_color = f16vec4(result * alpha, alpha);
}
