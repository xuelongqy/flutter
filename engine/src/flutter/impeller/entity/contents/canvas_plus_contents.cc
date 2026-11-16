// Copyright 2013 The Flutter Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#include "impeller/entity/contents/canvas_plus_contents.h"

#include <array>
#include <utility>

#include "impeller/entity/advanced_blend.vert.h"
#include "impeller/entity/canvas_plus.frag.h"
#include "impeller/entity/canvas_plus_fetch.frag.h"
#include "impeller/entity/contents/content_context.h"
#include "impeller/entity/contents/solid_color_contents.h"
#include "impeller/entity/entity.h"
#include "impeller/entity/framebuffer_blend.vert.h"
#include "impeller/entity/geometry/rect_geometry.h"
#include "impeller/renderer/command_buffer.h"
#include "impeller/renderer/pipeline_library.h"
#include "impeller/renderer/render_pass.h"

namespace impeller {
namespace {

using FetchPipeline = RenderPipelineHandle<FramebufferBlendVertexShader,
                                           CanvasPlusFetchFragmentShader>;
using CanvasPlusTexturePipeline =
    RenderPipelineHandle<AdvancedBlendVertexShader, CanvasPlusFragmentShader>;

template <typename Pipeline>
PipelineRef PlusPipeline(const ContentContext& renderer,
                         const ContentContextOptions& options,
                         const char* key) {
  return renderer.GetCachedRuntimeEffectPipeline(key, options, [&] {
    auto descriptor = Pipeline::Builder::MakeDefaultPipelineDescriptor(
        *renderer.GetContext());
    if (!descriptor) {
      return std::shared_ptr<impeller::Pipeline<PipelineDescriptor>>();
    }
    options.ApplyToPipelineDescriptor(*descriptor);
    return renderer.GetContext()
        ->GetPipelineLibrary()
        ->GetPipeline(*descriptor, false)
        .Get();
  });
}

std::optional<Snapshot> Capture(const Contents& contents,
                                const ContentContext& renderer,
                                const Entity& entity,
                                Rect region) {
  // Both inputs share the same pixel grid; bypass texture snapshot shortcuts.
  auto aligned = Contents::MakeAnonymous(
      [&contents](const ContentContext& renderer, const Entity& entity,
                  RenderPass& pass) {
        return contents.Render(renderer, entity, pass);
      },
      [region](const Entity&) { return std::optional<Rect>(region); });
  return aligned->Contents::RenderToSnapshot(renderer, entity,
                                             {.coverage_limit = region,
                                              .msaa_enabled = true,
                                              .label = "Canvas F16 Plus input",
                                              .coverage_expansion = 0});
}

}  // namespace

CanvasPlusContents::CanvasPlusContents(std::shared_ptr<Contents> source,
                                       std::shared_ptr<Contents> coverage)
    : source_(std::move(source)), coverage_(std::move(coverage)) {}

CanvasPlusContents::CanvasPlusContents(std::shared_ptr<Contents> source,
                                       Rect bitmap_coverage,
                                       bool constant_coverage)
    : source_(std::move(source)),
      bitmap_bounds_(bitmap_coverage),
      constant_coverage_(constant_coverage) {
  if (!constant_coverage_) {
    owned_geometry_ = std::make_unique<FillRectGeometry>(bitmap_coverage);
    auto coverage = std::make_shared<SolidColorContents>(owned_geometry_.get());
    coverage->SetColor(Color::White());
    coverage_ = std::move(coverage);
  }
}

CanvasPlusContents::~CanvasPlusContents() = default;

void CanvasPlusContents::SetDestination(std::shared_ptr<Texture> destination) {
  destination_ = std::move(destination);
}

void CanvasPlusContents::SetInheritedOpacity(Scalar opacity) {
  if (source_)
    source_->SetInheritedOpacity(opacity);
}

std::optional<Rect> CanvasPlusContents::GetCoverage(
    const Entity& entity) const {
  return bitmap_bounds_ ? std::optional<Rect>(bitmap_bounds_->TransformBounds(
                              entity.GetTransform()))
                        : source_->GetCoverage(entity);
}

bool CanvasPlusContents::Render(const ContentContext& renderer,
                                const Entity& entity,
                                RenderPass& pass) const {
  auto bounds = GetCoverage(entity);
  if (bounds && GetCoverageHint()) {
    bounds = bounds->Intersection(*GetCoverageHint());
  }
  if (bounds) {
    bounds = bounds->Intersection(Rect::MakeSize(pass.GetRenderTargetSize()));
  }
  if (!bounds || bounds->IsEmpty()) {
    return true;
  }
  const auto integer_bounds = IRect::RoundOut(*bounds);
  const auto region =
      Rect::MakeLTRB(integer_bounds.GetLeft(), integer_bounds.GetTop(),
                     integer_bounds.GetRight(), integer_bounds.GetBottom());
  auto source_region = region;
  auto source_bounds =
      source_ ? source_->GetCoverage(entity) : std::optional<Rect>();
  if (constant_coverage_ && source_bounds) {
    source_bounds =
        source_bounds->Intersection(Rect::MakeSize(pass.GetRenderTargetSize()));
  }
  std::optional<Snapshot> source;
  if (constant_coverage_ && !source_bounds) {
    source_region = Rect::MakeOriginSize(region.GetOrigin(), Size(1, 1));
    source = Snapshot{
        .texture = renderer.GetEmptyTexture(),
        .transform = Matrix::MakeTranslation(source_region.GetOrigin())};
  } else {
    if (constant_coverage_) {
      const auto rounded = IRect::RoundOut(*source_bounds);
      source_region = Rect::MakeLTRB(rounded.GetLeft(), rounded.GetTop(),
                                     rounded.GetRight(), rounded.GetBottom());
    }
    source = Capture(*source_, renderer, entity, source_region);
  }
  const auto coverage = constant_coverage_
                            ? std::optional<Snapshot>()
                            : Capture(*coverage_, renderer, entity, region);
  if (!source || (!constant_coverage_ &&
                  (!coverage || source->texture->GetSize() !=
                                    coverage->texture->GetSize()))) {
    return false;
  }
  const auto mask_texture =
      constant_coverage_ ? source->texture : coverage->texture;
  const auto size = ISize::Ceil(region.GetSize());
  const auto source_size = source->texture->GetSize();
  const auto source_uv = [&](Scalar x, Scalar y) {
    return Point(
        (region.GetLeft() + x - source_region.GetLeft()) / source_size.width,
        (region.GetTop() + y - source_region.GetTop()) / source_size.height);
  };
  auto& buffer = renderer.GetTransientsDataBuffer();
  auto sampler = renderer.GetContext()->GetSamplerLibrary()->GetSampler({});

  if (!destination_) {
    if (!renderer.GetDeviceCapabilities().SupportsFramebufferFetch()) {
      return false;
    }
    using VS = FetchPipeline::VertexShader;
    using FS = FetchPipeline::FragmentShader;
    auto options = OptionsFromPassAndEntity(pass, entity);
    options.blend_mode = BlendMode::kSrc;
    options.primitive_type = PrimitiveType::kTriangleStrip;
    auto pipeline =
        PlusPipeline<FetchPipeline>(renderer, options, "canvas_f16_plus_fetch");
    if (!pipeline) {
      return false;
    }
    pass.SetPipeline(pipeline);
    pass.SetCommandLabel("Canvas F16 Plus framebuffer fetch");
    std::array<VS::PerVertexData, 4> vertices = {
        VS::PerVertexData{Point(0, 0), source_uv(0, 0)},
        VS::PerVertexData{Point(size.width, 0), source_uv(size.width, 0)},
        VS::PerVertexData{Point(0, size.height), source_uv(0, size.height)},
        VS::PerVertexData{Point(size.width, size.height),
                          source_uv(size.width, size.height)}};
    pass.SetVertexBuffer(CreateVertexBuffer(vertices, buffer));
    VS::FrameInfo frame;
    frame.mvp =
        Entity::GetShaderTransform(entity.GetShaderClipDepth(), pass,
                                   Matrix::MakeTranslation(region.GetOrigin()));
    FS::FragInfo info;
    info.sample_count = static_cast<float>(pass.GetSampleCount());
    info.constant_coverage = constant_coverage_ ? 1 : 0;
    VS::BindFrameInfo(pass, buffer.EmplaceUniform(frame));
    FS::BindFragInfo(pass, buffer.EmplaceUniform(info));
    FS::BindSourceTexture(pass, source->texture, sampler);
    FS::BindCoverageTexture(pass, mask_texture, sampler);
    return pass.Draw().ok();
  }

  // Single-sample F16 may resume the same D attachment. Blend elsewhere first.
  const auto command = renderer.CreateSubpassCommandBuffer();
  if (!command) {
    return false;
  }
  auto result = renderer.MakeSubpass(
      "Canvas F16 Plus destination read", size, command,
      [&](const ContentContext& renderer, RenderPass& result_pass) {
        const auto target =
            result_pass.GetRenderTarget().GetRenderTargetTexture();
        if (target == destination_ ||
            target == pass.GetRenderTarget().GetRenderTargetTexture()) {
          return false;
        }
        using VS = CanvasPlusTexturePipeline::VertexShader;
        using FS = CanvasPlusTexturePipeline::FragmentShader;
        auto options = OptionsFromPass(result_pass);
        options.blend_mode = BlendMode::kSrc;
        options.primitive_type = PrimitiveType::kTriangleStrip;
        auto pipeline = PlusPipeline<CanvasPlusTexturePipeline>(
            renderer, options, "canvas_f16_plus_texture");
        if (!pipeline) {
          return false;
        }
        result_pass.SetPipeline(pipeline);
        const auto destination_size = destination_->GetSize();
        const auto uv = [&](Scalar x, Scalar y) {
          return Point((region.GetLeft() + x) / destination_size.width,
                       (region.GetTop() + y) / destination_size.height);
        };
        std::array<VS::PerVertexData, 4> vertices = {
            VS::PerVertexData{Point(0, 0), uv(0, 0), source_uv(0, 0)},
            VS::PerVertexData{Point(size.width, 0), uv(size.width, 0),
                              source_uv(size.width, 0)},
            VS::PerVertexData{Point(0, size.height), uv(0, size.height),
                              source_uv(0, size.height)},
            VS::PerVertexData{Point(size.width, size.height),
                              uv(size.width, size.height),
                              source_uv(size.width, size.height)}};
        result_pass.SetVertexBuffer(CreateVertexBuffer(vertices, buffer));
        VS::FrameInfo frame;
        frame.mvp = result_pass.GetOrthographicTransform();
        VS::BindFrameInfo(result_pass, buffer.EmplaceUniform(frame));
        FS::FragInfo info;
        info.constant_coverage = constant_coverage_ ? 1 : 0;
        FS::BindFragInfo(result_pass, buffer.EmplaceUniform(info));
        FS::BindSourceTexture(result_pass, source->texture, sampler);
        FS::BindCoverageTexture(result_pass, mask_texture, sampler);
        FS::BindDestinationTexture(result_pass, destination_, sampler);
        return result_pass.Draw().ok();
      },
      false);
  if (!result.ok() || !renderer.EnqueueSubpassCommandBuffer(command)) {
    return false;
  }
  auto restored = Entity::FromSnapshot(
      Snapshot{.texture = result.value().GetRenderTargetTexture(),
               .transform = Matrix::MakeTranslation(region.GetOrigin())},
      BlendMode::kSrc);
  restored.SetClipDepth(entity.GetClipDepth());
  return restored.Render(renderer, pass);
}

}  // namespace impeller
