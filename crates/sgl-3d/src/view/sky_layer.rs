//! One optional group shared by the sky capture and the view's backdrop.
#[derive(Clone)]
pub(crate) struct LayerBindings {
    pub layout: wgpu::BindGroupLayout,
    pub group: wgpu::BindGroup,
    pub backdrop: super::compile::SharedModule,
}
