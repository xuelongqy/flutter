#version 450

// Copyright 2013 The Flutter Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#include <impeller/texture.glsl>
#include <impeller/types.glsl>

precision highp float;

layout(input_attachment_index = 0) uniform subpassInputMS uSub;
uniform sampler2D source_texture;
uniform sampler2D coverage_texture;
uniform FragInfo {
  float sample_count;
  float constant_coverage;
}
frag_info;

in vec2 v_src_texture_coords;
out vec4 frag_color;

void main() {
  vec4 destination = subpassLoad(uSub, 0);
  if (frag_info.sample_count > 1.0) {
    destination = (destination + subpassLoad(uSub, 1) + subpassLoad(uSub, 2) +
                   subpassLoad(uSub, 3)) *
                  0.25;
  }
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
