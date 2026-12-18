//! Device limits and features for the 3D renderer, native or WebGPU.

pub use crate::shading::bind::group2::BindingTier;

use crate::shading::bind::ray_maps;

/// Recommended SGL3D device request, including available FSR and texture
/// compression features. Pass `wgpu::ExperimentalFeatures::disabled()` for
/// software traversal. An enabled token also requests supported ray queries
/// (see [ray_tracing_features]). The game still selects hardware tracing in
/// settings and adds any extra features such as timestamp queries.
pub fn device_descriptor(
    adapter: &wgpu::Adapter,
    experimental_features: wgpu::ExperimentalFeatures,
) -> wgpu::DeviceDescriptor<'static> {
    let mut required_features =
        features(adapter) | fsr_features(adapter) | texture_compression_features(adapter);
    if experimental_features.is_enabled() {
        required_features |= ray_tracing_features(adapter);
    }
    wgpu::DeviceDescriptor {
        required_features,
        required_limits: limits(adapter),
        experimental_features,
        ..Default::default()
    }
}

/// Renderer limits sized to the selected adapter: its sampled textures per
/// shader stage, which choose the device's `BindingTier`
/// (`Renderer::binding_tier`), the native arrays for ray-hit sampling,
/// and its acceleration-structure limits, which
/// `Limits::default()` leaves at zero and hardware ray tracing needs
/// (`ray_tracing_features`), among them. An adapter may report them
/// whether or not it has the feature (Metal reports its maximums on every
/// GPU); they take effect only on a device requested with it.
pub fn limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let limits = adapter.limits();
    let slots = ray_maps::capacity(adapter.features(), &limits);
    let samplers = if slots == 0 {
        0
    } else {
        ray_maps::SAMPLER_COUNT
    };
    wgpu::Limits {
        max_binding_array_elements_per_shader_stage: slots * 2 + samplers,
        max_binding_array_sampler_elements_per_shader_stage: samplers,
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
        max_buffer_size: limits.max_buffer_size,
        max_color_attachment_bytes_per_sample: limits.max_color_attachment_bytes_per_sample,
        max_sampled_textures_per_shader_stage: limits.max_sampled_textures_per_shader_stage,
        max_storage_textures_per_shader_stage: limits.max_storage_textures_per_shader_stage,
        max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
        max_texture_array_layers: limits.max_texture_array_layers,
        max_texture_dimension_2d: limits.max_texture_dimension_2d,
        max_texture_dimension_3d: limits.max_texture_dimension_3d,
        ..wgpu::Limits::default().using_acceleration_structure_values(limits)
    }
}

/// The optional features SGL3D uses where `adapter` has them:
/// `DEPTH_CLIP_CONTROL`, with which directional shadow casters draw with
/// unclipped depth instead of emulating it in their shader, and
/// `RG11B10UFLOAT_RENDERABLE`, with which bloom's mip chain is
/// `Rg11b10Ufloat` instead of RGBA16F, and
/// `TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`, with which ambient
/// occlusion's depth pyramid is `R16Float` instead of `R32Float` and SSR
/// stores compact `Rg8Unorm`/`R8Unorm`/`R16Float` targets, asked for only
/// where the adapter stores to those formats (Vulkan and GL adapters may
/// not). Native texture and sampler arrays with non-uniform indexing
/// share raster maps with rays even when traversal uses software.
/// Hardware ray tracing's feature is apart (`ray_tracing_features`).
pub fn features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let mut wanted = wgpu::Features::DEPTH_CLIP_CONTROL
        | wgpu::Features::RG11B10UFLOAT_RENDERABLE
        | wgpu::Features::SHADER_F16;
    if [
        wgpu::TextureFormat::R16Float,
        wgpu::TextureFormat::Rg8Unorm,
        wgpu::TextureFormat::R8Unorm,
    ]
    .into_iter()
    .all(|format| {
        adapter
            .get_texture_format_features(format)
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::STORAGE_WRITE_ONLY)
    }) {
        wanted |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
    }
    if ray_maps::capacity(adapter.features(), &adapter.limits()) != 0 {
        wanted |= ray_maps::FEATURES | wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY;
    }
    adapter.features() & wanted
}

/// The features to request for FSR on `adapter`: its wgpu backend's, and the
/// FP16 permutations' where the adapter has them. The backend's are those of
/// the first of its resource sets the adapter has: the SDK's own (native
/// adapters), the SDK's formats (`TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES`
/// and `FLOAT32_FILTERABLE`, which a browser with `texture-formats-tier2`
/// grants through `sgl-webgpu`), or the core set (`FLOAT32_FILTERABLE`); none
/// where the adapter lacks those too, and TAA replaces FSR. FSR3 also binds
/// six storage textures a shader stage, which `limits` requests.
/// AMD recommends the FP16 permutations wherever they are supported (docs
/// 484–499).
pub fn fsr_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    crate::stages::antialiasing::fsr::features(adapter)
}

/// The feature to request for hardware ray tracing on `adapter`: wgpu's
/// `EXPERIMENTAL_RAY_QUERY` where the adapter has it, otherwise none. A game
/// that requests it also opts in with `Settings::hardware_ray_tracing`,
/// which is off by default. wgpu
/// refuses an experimental feature unless the device descriptor's
/// `experimental_features` is `ExperimentalFeatures::enabled()`, an `unsafe`
/// token by which the game accepts that wgpu's ray tracing may still have
/// bugs:
///
/// ```no_run
/// # async fn device(adapter: wgpu::Adapter) -> Result<(), wgpu::RequestDeviceError> {
/// let (device, queue) = adapter
///     .request_device(&sgl_3d::graphics_device::device_descriptor(
///         &adapter,
///         // SAFETY: the game accepts wgpu's experimental ray queries.
///         unsafe { wgpu::ExperimentalFeatures::enabled() },
///     ))
///     .await?;
/// # Ok(()) }
/// ```
///
/// Adapters that have it: Metal from macOS 15 on a GPU that ray traces from
/// render stages (Apple silicon; in hardware from M3), Vulkan with ray
/// queries, and DX12 at ray-tracing tier 1.1, which needs DXC (wgpu's
/// default `Dx12Compiler::Auto` takes a statically linked DXC where the
/// game enables wgpu's `static-dxc`, else `dxcompiler.dll` beside the
/// executable). No browser's WebGPU has it, nor Vulkan on a Mac (MoltenVK).
pub fn ray_tracing_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features() & wgpu::Features::EXPERIMENTAL_RAY_QUERY
}

/// The device feature needed by a compressed material format. Request it
/// only when the adapter supports it, and supply matching exported assets.
pub fn compressed_image_feature(format: crate::asset::CompressedFormat) -> wgpu::Features {
    match format {
        crate::asset::CompressedFormat::Bc7 => wgpu::Features::TEXTURE_COMPRESSION_BC,
        crate::asset::CompressedFormat::Etc2Rgba8 => wgpu::Features::TEXTURE_COMPRESSION_ETC2,
        crate::asset::CompressedFormat::Astc4x4 => wgpu::Features::TEXTURE_COMPRESSION_ASTC,
    }
}

/// Compression features available on this adapter. Add these to the device
/// request to support exported BC7, ETC2 RGBA8 and ASTC LDR 4x4 material chains.
/// This does not select or transcode assets: that remains the game's choice.
pub fn texture_compression_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features()
        & (wgpu::Features::TEXTURE_COMPRESSION_BC
            | wgpu::Features::TEXTURE_COMPRESSION_ETC2
            | wgpu::Features::TEXTURE_COMPRESSION_ASTC)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn recommended_device_uses_available_formats_and_limits_without_experimental_access() {
    let Some(adapter) = crate::test_support::adapter() else {
        return;
    };
    let descriptor = device_descriptor(&adapter, wgpu::ExperimentalFeatures::disabled());
    let (device, _) = pollster::block_on(adapter.request_device(&descriptor)).unwrap();
    let supported = adapter.features();
    for feature in [
        wgpu::Features::TEXTURE_COMPRESSION_BC,
        wgpu::Features::TEXTURE_COMPRESSION_ASTC,
        wgpu::Features::TEXTURE_COMPRESSION_ETC2,
        wgpu::Features::FLOAT32_FILTERABLE,
        wgpu::Features::DEPTH_CLIP_CONTROL,
    ] {
        assert_eq!(
            device.features().contains(feature),
            supported.contains(feature),
            "{feature:?}"
        );
    }
    assert!(
        !device
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY)
    );
    assert_eq!(
        device.limits().max_sampled_textures_per_shader_stage,
        adapter.limits().max_sampled_textures_per_shader_stage
    );
}
