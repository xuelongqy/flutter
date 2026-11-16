// Copyright 2013 The Flutter Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#include <impeller/texture.glsl>
#include <impeller/types.glsl>

precision highp float;

uniform sampler2D source_texture;
uniform sampler2D coverage_texture;
uniform sampler2D destination_texture;
uniform FragInfo {
  float constant_coverage;
}
frag_info;

in vec2 v_dst_texture_coords;
in vec2 v_src_texture_coords;
out vec4 frag_color;

void main() {
  vec4 destination = texture(destination_texture, v_dst_texture_coords);
  float coverage =
      frag_info.constant_coverage > 0.0
          ? 1.0
          : clamp(texture(coverage_texture, v_src_texture_coords).a, 0.0, 1.0);
  vec4 source = IPSampleDecal(source_texture, v_src_texture_coords);
  frag_color =
      coverage == 0.0
          ? destination
          : mix(destination, min(destination + source / coverage, vec4(1.0)),
                coverage);
}
