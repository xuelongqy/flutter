// Copyright 2013 The Flutter Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#ifndef FLUTTER_IMPELLER_ENTITY_CONTENTS_CANVAS_PLUS_CONTENTS_H_
#define FLUTTER_IMPELLER_ENTITY_CONTENTS_CANVAS_PLUS_CONTENTS_H_

#include "impeller/entity/contents/contents.h"

namespace impeller {

class Geometry;
class Texture;

// F16 Plus needs saturation before geometric coverage is applied.
class CanvasPlusContents final : public Contents {
 public:
  CanvasPlusContents(std::shared_ptr<Contents> source,
                     std::shared_ptr<Contents> coverage);
  CanvasPlusContents(std::shared_ptr<Contents> source,
                     Rect bitmap_coverage,
                     bool constant_coverage = false);
  ~CanvasPlusContents() override;

  void SetDestination(std::shared_ptr<Texture> destination);
  void SetInheritedOpacity(Scalar opacity) override;
  std::optional<Rect> GetCoverage(const Entity& entity) const override;
  bool Render(const ContentContext& renderer,
              const Entity& entity,
              RenderPass& pass) const override;

 private:
  std::shared_ptr<Contents> source_;
  std::unique_ptr<Geometry> owned_geometry_;
  std::shared_ptr<Contents> coverage_;
  std::optional<Rect> bitmap_bounds_;
  bool constant_coverage_ = false;
  std::shared_ptr<Texture> destination_;
};

}  // namespace impeller

#endif  // FLUTTER_IMPELLER_ENTITY_CONTENTS_CANVAS_PLUS_CONTENTS_H_
