// Shader contract. Variance is added to GGX alpha squared.
fn sgl_filter_roughness(roughness:f32,normal_variance:f32)->f32 {
 return pbr_filtered_roughness(roughness,normal_variance);
}
