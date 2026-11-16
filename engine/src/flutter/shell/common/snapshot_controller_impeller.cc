// Copyright 2013 The Flutter Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#include "flutter/shell/common/snapshot_controller_impeller.h"

#include <algorithm>
#include <array>

#include "flutter/flow/surface.h"
#include "flutter/fml/build_config.h"
#include "flutter/fml/closure.h"
#include "flutter/fml/trace_event.h"
#include "flutter/impeller/display_list/dl_dispatcher.h"
#include "flutter/impeller/display_list/dl_image_impeller.h"
#include "flutter/impeller/geometry/size.h"
#include "flutter/shell/common/snapshot_controller.h"
#include "impeller/entity/canvas_color_space.frag.h"
#include "impeller/entity/contents/runtime_effect_contents.h"
#include "impeller/entity/filter_position.vert.h"
#include "impeller/renderer/pipeline_library.h"
#include "impeller/renderer/render_pass.h"
#include "impeller/renderer/vertex_buffer_builder.h"

namespace flutter {

namespace {

std::shared_ptr<impeller::Texture> ProjectCanvasTexture(
    const std::shared_ptr<impeller::Texture>& input,
    const impeller::AiksContext& aiks,
    float direction) {
  using Pipeline =
      impeller::RenderPipelineHandle<impeller::FilterPositionVertexShader,
                                     impeller::CanvasColorSpaceFragmentShader>;
  using VS = Pipeline::VertexShader;
  using FS = Pipeline::FragmentShader;
  const auto& renderer = aiks.GetContentContext();
  const auto context = aiks.GetContext();
  const auto command_buffer = context->CreateCommandBuffer();
  if (!command_buffer)
    return nullptr;
  const auto previous = renderer.GetSubpassPixelFormat();
  renderer.SetSubpassPixelFormat(impeller::PixelFormat::kR16G16B16A16Float);
  fml::ScopedCleanupClosure restore_format(
      [&] { renderer.SetSubpassPixelFormat(previous); });
  auto result = renderer.MakeSubpass(
      "Canvas color-space projection", input->GetSize(), command_buffer,
      [&](const impeller::ContentContext& content, impeller::RenderPass& pass) {
        auto options = impeller::ContentContextOptions{
            .sample_count = impeller::SampleCount::kCount1,
            .blend_mode = impeller::BlendMode::kSrc,
            .primitive_type = impeller::PrimitiveType::kTriangleStrip,
            .color_attachment_pixel_format =
                impeller::PixelFormat::kR16G16B16A16Float,
            .has_depth_stencil_attachments = false};
        auto pipeline = content.GetCachedRuntimeEffectPipeline(
            "flax_canvas_color_space", options, [&]() {
              auto descriptor =
                  Pipeline::Builder::MakeDefaultPipelineDescriptor(*context);
              if (!descriptor)
                return std::shared_ptr<
                    impeller::Pipeline<impeller::PipelineDescriptor>>();
              options.ApplyToPipelineDescriptor(*descriptor);
              return context->GetPipelineLibrary()
                  ->GetPipeline(*descriptor, false)
                  .Get();
            });
        if (!pipeline)
          return false;
        pass.SetPipeline(pipeline);
        std::array<VS::PerVertexData, 4> vertices = {
            VS::PerVertexData{impeller::Point(0, 0)},
            VS::PerVertexData{impeller::Point(1, 0)},
            VS::PerVertexData{impeller::Point(0, 1)},
            VS::PerVertexData{impeller::Point(1, 1)}};
        auto& data = content.GetTransientsDataBuffer();
        pass.SetVertexBuffer(impeller::CreateVertexBuffer(vertices, data));
        VS::FrameInfo frame_info;
        frame_info.mvp =
            pass.GetOrthographicTransform() *
            impeller::Matrix::MakeScale(impeller::Vector2(input->GetSize()));
        FS::FragInfo frag_info;
        frag_info.direction = direction;
        auto sampler = context->GetSamplerLibrary()->GetSampler({});
        VS::BindFrameInfo(pass, data.EmplaceUniform(frame_info));
        FS::BindFragInfo(pass, data.EmplaceUniform(frag_info));
        FS::BindInputTexture(pass, input, sampler);
        return pass.Draw().ok();
      },
      false);
  if (!result.ok() ||
      !context->GetCommandQueue()->Submit({command_buffer}).ok())
    return nullptr;
  return result.value().GetRenderTargetTexture();
}

std::shared_ptr<impeller::Texture> DoMakeRasterSnapshot(
    const sk_sp<DisplayList>& display_list,
    DlISize size,
    const std::shared_ptr<impeller::AiksContext>& context,
    SnapshotPixelFormat pixel_format) {
  TRACE_EVENT0("flutter", __FUNCTION__);
  if (!context) {
    return nullptr;
  }
  // Determine render target size.
  auto max_size = context->GetContext()
                      ->GetResourceAllocator()
                      ->GetMaxTextureSizeSupported();
  double scale_factor_x =
      static_cast<double>(max_size.width) / static_cast<double>(size.width);
  double scale_factor_y =
      static_cast<double>(max_size.height) / static_cast<double>(size.height);
  double scale_factor = std::min({1.0, scale_factor_x, scale_factor_y});

  auto render_target_size = impeller::ISize(size.width, size.height);

  // Scale down the render target size to the max supported by the
  // GPU if necessary. Exceeding the max would otherwise cause a
  // null result.
  if (scale_factor < 1.0) {
    render_target_size.width *= scale_factor;
    render_target_size.height *= scale_factor;
  }

  std::optional<impeller::PixelFormat> impeller_pixel_format;
  float projection = 0;
  switch (pixel_format) {
    case SnapshotPixelFormat::kDontCare:
      impeller_pixel_format = std::nullopt;
      break;
    case SnapshotPixelFormat::kRGBA8P3ToSRGB:
      projection = 1;
      impeller_pixel_format = impeller::PixelFormat::kR8G8B8A8UNormInt;
      break;
    case SnapshotPixelFormat::kRGBA16FloatP3ToSRGB:
      projection = 1;
      impeller_pixel_format = impeller::PixelFormat::kR16G16B16A16Float;
      break;
    case SnapshotPixelFormat::kRGBA8SRGBToP3:
      projection = 2;
      impeller_pixel_format = impeller::PixelFormat::kR8G8B8A8UNormInt;
      break;
    case SnapshotPixelFormat::kRGBA16FloatSRGBToP3:
      projection = 2;
      impeller_pixel_format = impeller::PixelFormat::kR16G16B16A16Float;
      break;
    case SnapshotPixelFormat::kRGBA16Float:
      impeller_pixel_format = impeller::PixelFormat::kR16G16B16A16Float;
      break;
    case SnapshotPixelFormat::kRGBA8:
      impeller_pixel_format = impeller::PixelFormat::kR8G8B8A8UNormInt;
      break;
    case SnapshotPixelFormat::kRGBA32Float:
      impeller_pixel_format = impeller::PixelFormat::kR32G32B32A32Float;
      break;
    case SnapshotPixelFormat::kR32Float:
      impeller_pixel_format = impeller::PixelFormat::kR32Float;
      break;
  }

  // The complete logical canvas, including intermediate layers, uses its
  // storage format.
  const auto gpu_context = context->GetContext();
  const auto previous_format =
      gpu_context->GetCapabilities()->GetDefaultColorFormat();
  const bool canvas_format =
      pixel_format == SnapshotPixelFormat::kRGBA8 ||
      pixel_format == SnapshotPixelFormat::kRGBA16Float || projection != 0;
  const bool changed_format =
      canvas_format && previous_format != *impeller_pixel_format &&
      gpu_context->UpdateOffscreenLayerPixelFormat(*impeller_pixel_format);
  fml::ScopedCleanupClosure restore_format([&] {
    if (changed_format)
      gpu_context->UpdateOffscreenLayerPixelFormat(previous_format);
  });
  if (canvas_format && !changed_format &&
      previous_format != *impeller_pixel_format &&
      !(impeller_pixel_format == impeller::PixelFormat::kR8G8B8A8UNormInt &&
        previous_format == impeller::PixelFormat::kB8G8R8A8UNormInt))
    return nullptr;

  auto texture = impeller::DisplayListToTexture(
      display_list, render_target_size, *context,
      /*reset_host_buffer=*/false,
      /*generate_mips=*/false, impeller_pixel_format);
  return texture && projection != 0
             ? ProjectCanvasTexture(texture, *context, projection)
             : texture;
}

std::shared_ptr<impeller::Texture> DoMakeRasterSnapshot(
    const sk_sp<DisplayList>& display_list,
    DlISize size,
    const SnapshotController::Delegate& delegate,
    SnapshotPixelFormat pixel_format) {
  // Ensure that the current thread has a rendering context. This must be done
  // before calling GetAiksContext because constructing the AiksContext may
  // invoke graphics APIs.
  std::unique_ptr<Surface> pbuffer_surface;
  std::unique_ptr<GLContextResult> context_result;
  if (delegate.GetSurface()) {
    context_result = delegate.GetSurface()->MakeRenderContextCurrent();
  } else if (delegate.GetSnapshotSurfaceProducer()) {
    pbuffer_surface =
        delegate.GetSnapshotSurfaceProducer()->CreateSnapshotSurface();
    if (pbuffer_surface) {
      context_result = pbuffer_surface->MakeRenderContextCurrent();
    }
  }

  return DoMakeRasterSnapshot(display_list, size, delegate.GetAiksContext(),
                              pixel_format);
}

std::shared_ptr<impeller::Texture> DoMakeRasterSnapshot(
    sk_sp<DisplayList> display_list,
    DlISize picture_size,
    const std::shared_ptr<const fml::SyncSwitch>& sync_switch,
    const std::shared_ptr<impeller::AiksContext>& context,
    SnapshotPixelFormat pixel_format) {
  std::shared_ptr<impeller::Texture> result;
  sync_switch->Execute(fml::SyncSwitch::Handlers()
                           .SetIfTrue([&] {
                             // Do nothing.
                           })
                           .SetIfFalse([&] {
                             result = DoMakeRasterSnapshot(
                                 display_list, picture_size, context,
                                 pixel_format);
                           }));

  return result;
}
}  // namespace

void SnapshotControllerImpeller::MakeSkiaSnapshot(
    sk_sp<DisplayList> display_list,
    DlISize picture_size,
    std::function<void(const sk_sp<SkImage>&)> callback,
    SnapshotPixelFormat pixel_format) {
  FML_UNREACHABLE();
}

sk_sp<SkImage> SnapshotControllerImpeller::MakeSkiaSnapshotSync(
    sk_sp<DisplayList> display_list,
    DlISize picture_size,
    SnapshotPixelFormat pixel_format) {
  FML_UNREACHABLE();
}

void SnapshotControllerImpeller::MakeImpellerSnapshot(
    sk_sp<DisplayList> display_list,
    DlISize picture_size,
    std::function<void(const std::shared_ptr<impeller::Texture>&)> callback,
    SnapshotPixelFormat pixel_format) {
  std::shared_ptr<const fml::SyncSwitch> sync_switch =
      GetDelegate().GetIsGpuDisabledSyncSwitch();
  sync_switch->Execute(
      fml::SyncSwitch::Handlers()
          .SetIfTrue([&] {
            std::shared_ptr<impeller::AiksContext> context =
                GetDelegate().GetAiksContext();
            if (context) {
              context->GetContext()->StoreTaskForGPU(
                  [context, sync_switch, display_list = std::move(display_list),
                   picture_size, callback, pixel_format] {
                    callback(DoMakeRasterSnapshot(display_list, picture_size,
                                                  sync_switch, context,
                                                  pixel_format));
                  },
                  [callback]() { callback(nullptr); });
            } else {
              callback(nullptr);
            }
          })
          .SetIfFalse([&] {
            callback(DoMakeRasterSnapshot(display_list, picture_size,
                                          GetDelegate(), pixel_format));
          }));
}

std::shared_ptr<impeller::Texture>
SnapshotControllerImpeller::MakeImpellerSnapshotSync(
    sk_sp<DisplayList> display_list,
    DlISize picture_size,
    SnapshotPixelFormat pixel_format) {
  return DoMakeRasterSnapshot(display_list, picture_size, GetDelegate(),
                              pixel_format);
}

sk_sp<SkImage> SnapshotControllerImpeller::MakeSkiaTextureImage(
    sk_sp<SkImage> image,
    SnapshotPixelFormat pixel_format) {
  return nullptr;
}

std::shared_ptr<impeller::Texture>
SnapshotControllerImpeller::MakeImpellerTextureImage(
    sk_sp<SkImage> image,
    SnapshotPixelFormat pixel_format) {
  auto aiks_context = GetDelegate().GetAiksContext();
  if (!aiks_context) {
    return nullptr;
  }
  auto context = aiks_context->GetContext();
  if (!context) {
    return nullptr;
  }

  impeller::TextureDescriptor desc;
  desc.storage_mode = impeller::StorageMode::kDevicePrivate;
  const bool floating = image->colorType() == kRGBA_F16_SkColorType ||
                        image->colorType() == kRGBA_F16Norm_SkColorType;
  desc.format = floating ? impeller::PixelFormat::kR16G16B16A16Float
                         : impeller::PixelFormat::kR8G8B8A8UNormInt;
  desc.size = impeller::ISize(image->width(), image->height());
  desc.mip_count = 1;

  auto texture = context->GetResourceAllocator()->CreateTexture(desc);
  if (!texture) {
    return nullptr;
  }

  const size_t stride = floating ? 8 : 4;
  size_t byte_size = size_t(image->width()) * image->height() * stride;
  auto buffer = context->GetResourceAllocator()->CreateBuffer(
      impeller::DeviceBufferDescriptor{
          .storage_mode = impeller::StorageMode::kHostVisible,
          .size = byte_size,
      });

  if (!buffer) {
    return nullptr;
  }

  {
    uint8_t* map = buffer->OnGetContents();
    if (!map) {
      return nullptr;
    }
    SkImageInfo info = SkImageInfo::Make(
        image->width(), image->height(),
        floating ? kRGBA_F16_SkColorType : kRGBA_8888_SkColorType,
        kPremul_SkAlphaType);
    if (!image->readPixels(info, map, image->width() * stride, 0, 0)) {
      return nullptr;
    }
    buffer->Flush(impeller::Range(0, byte_size));
  }

  auto command_buffer = context->CreateCommandBuffer();
  if (!command_buffer) {
    return nullptr;
  }
  auto blit_pass = command_buffer->CreateBlitPass();
  if (!blit_pass) {
    return nullptr;
  }

  blit_pass->AddCopy(
      impeller::BufferView{buffer, impeller::Range(0, byte_size)}, texture);
  blit_pass->EncodeCommands();

  if (!context->GetCommandQueue()->Submit({command_buffer}).ok()) {
    return nullptr;
  }

  return texture;
}

void SnapshotControllerImpeller::CacheRuntimeStage(
    const std::shared_ptr<impeller::RuntimeStage>& runtime_stage) {
  if (!GetDelegate().IsAiksContextInitialized()) {
    return;
  }
  auto context = GetDelegate().GetAiksContext();
  if (!context) {
    return;
  }
  impeller::RuntimeEffectContents runtime_effect(nullptr);
  runtime_effect.SetRuntimeStage(runtime_stage);
  runtime_effect.BootstrapShader(context->GetContentContext());
}

sk_sp<SkImage> SnapshotControllerImpeller::ConvertToRasterImage(
    sk_sp<SkImage> image) {
  FML_UNREACHABLE();
}

bool SnapshotControllerImpeller::MakeRenderContextCurrent() {
  const std::unique_ptr<Surface>& surface = GetDelegate().GetSurface();
  if (!surface) {
    // Some backends (such as Metal) can operate without a surface and do not
    // require MakeRenderContextCurrent.
    return true;
  }
  return surface->MakeRenderContextCurrent()->GetResult();
}

}  // namespace flutter
