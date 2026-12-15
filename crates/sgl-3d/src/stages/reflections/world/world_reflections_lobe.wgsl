// The direction a world-space reflection ray takes and the density it is
// drawn with, which the resolve divides its reuse by: Wicked Engine's
// (revision 2ff1d9e7b36091d6edf9f823af77e6bc9af20e3b, MIT, see
// LICENSE-wicked.txt) ReflectionDir_GGX, ImportanceSampleVisibleGGX,
// GetTangentBasis and SampleDisk from shaders/stochasticSSRHF.hlsli,
// and the roughness spread from shaders/rtreflectionCS.hlsl 68–70.
// Modified: translated to WGSL; the density is the reflected direction's,
// where Wicked stores the half vector's (world_reflected_pdf, D-119).

// Bias used on the GGX importance sample when denoising, to remove part of the
// tail that creates much more noise.
const WORLD_GGX_IMPORTANCE_SAMPLE_BIAS:f32=0.1;
const WORLD_MIRROR_ROUGHNESS:f32=.05;

// Wicked adds GGX alpha (perceptual roughness squared) to a pixel cone.
// Start at zero instead and subtract the mirror threshold's alpha so the
// footprint opens continuously. At normal incidence the median GGX slope
// is alpha, so reflection spans about 4 alpha across the central half of
// the lobe. Filter only one alpha per ray; the sampled directions and
// denoiser already integrate the lobe.
fn world_reflection_spread(roughness:f32)->f32 {
 return max(0.,roughness*roughness-WORLD_MIRROR_ROUGHNESS*WORLD_MIRROR_ROUGHNESS);
}

// Duff et al. 2017, "Building an Orthonormal Basis, Revisited".
fn world_tangent_basis(z:vec3<f32>)->mat3x3<f32> {
 let s=select(-1.,1.,z.z>=0.);
 let a=-1./(s+z.z);
 let b=z.x*z.y*a;
 return mat3x3(vec3(1.+s*a*z.x*z.x,s*b,-s*z.x),vec3(b,s+a*z.y*z.y,-z.y),z);
}
fn world_sample_disk(xi:vec2<f32>)->vec2<f32> {
 let theta=2.*WORLD_PI*xi.x;
 let radius=sqrt(xi.y);
 return radius*vec2(cos(theta),sin(theta));
}
// The density, over solid angle, of the direction a view at cosine `nv` to
// the normal reflects about the unit tangent-space half vector `h`, which
// world_sample_visible_ggx draws from the visible normals of GGX alpha
// squared `alpha2`. The visible normals' density is
// D_v(h) = G1(v) (v.h) D(h) / n.v (Heitz 2018, "Sampling the GGX
// Distribution of Visible Normals"), and reflecting about h maps it to
// directions by the Jacobian 1 / (4 v.h) (Walter et al. 2007, "Microfacet
// Models for Refraction through Rough Surfaces"; Heitz gives the reflected
// direction's density as D_v(h) / (4 v.h)), so the ray's density is
// G1(v) D(h) / (4 n.v), as DiligentFX's SSR stores it
// (SampleReflectionVector, PostProcess/ScreenSpaceReflection/private/
// SSR_ComputeIntersection.fx 269-276 at
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b, Apache-2.0: G1 * D /
// (4.0 * NdotV + FLT_EPS)). Wicked stores D_v(h) alone
// (stochasticSSRHF.hlsli 115-116, unchanged at its master 4323a33), which
// the resolve divides a ray's BRDF by as though it were the ray's (D-119).
// With Wicked's G1 = 2 n.v / (n.v + sqrt(n.v^2 (1 - alpha2) + alpha2)) both
// cosines cancel, which leaves nothing to divide by at a grazing view or a
// grazing half vector: D(h) / (2 (n.v + sqrt(...))), finite from the
// horizon, where a view under it (a normal turned from the camera) is read,
// since alpha is never below WORLD_MIN_ROUGHNESS squared. D's denominator
// is alpha2 n.h^2 + (1 - n.h^2), with 1 - n.h^2 taken from h's tangent
// components: beside the normal, where a narrow lobe's samples lie, 1 -
// n.h^2 loses every digit to the subtraction once alpha2 nears f32's
// epsilon. The density is stored in binary16 and capped at its largest
// finite value (WORLD_HALF_MAX), which a lobe of perceptual roughness below
// 0.116 exceeds towards the horizon (its peak there is
// 1 / (2 pi roughness^6)); uncapped, the stored value would be +infinity and
// the ray's weight 0.
fn world_reflected_pdf(alpha2:f32,view_cosine:f32,h:vec3<f32>)->f32 {
 let nv=max(view_cosine,0.);
 let f=alpha2*h.z*h.z+dot(h.xy,h.xy);
 let d=alpha2/(WORLD_PI*f*f);
 return min(d/(2.*(nv+sqrt(nv*(nv-nv*alpha2)+alpha2))),WORLD_HALF_MAX);
}
// Heitz 2018, "Sampling the GGX Distribution of Visible Normals": the half
// vector and the density of the direction reflected about it.
fn world_sample_visible_ggx(disk:vec2<f32>,roughness:f32,v:vec3<f32>)->vec4<f32> {
 let alpha=clamp(roughness,WORLD_MIN_ROUGHNESS,1.)*clamp(roughness,WORLD_MIN_ROUGHNESS,1.);
 let vh=normalize(vec3(alpha*v.xy,v.z));
 let t0=select(vec3(1.,0.,0.),normalize(cross(vec3(0.,0.,1.),vh)),vh.z<0.9999);
 let t1=cross(vh,t0);
 var p=disk;
 let s=.5+.5*vh.z;
 p.y=(1.-s)*sqrt(1.-p.x*p.x)+s*p.y;
 var h=p.x*t0+p.y*t1+sqrt(clamp(1.-dot(p,p),0.,1.))*vh;
 h=normalize(vec3(alpha*h.xy,max(0.,h.z)));
 return vec4(h,world_reflected_pdf(alpha*alpha,v.z,h));
}
// The ray's direction and its density: a mirror's own direction at density
// 1 at or below perceptual roughness 0.05, where the lobe is not sampled.
fn world_reflection_ggx(v:vec3<f32>,n:vec3<f32>,roughness_in:f32,random:vec2<f32>)->vec4<f32> {
 let roughness=clamp(roughness_in,WORLD_MIN_ROUGHNESS,1.);
 if roughness>WORLD_MIRROR_ROUGHNESS {
  let basis=world_tangent_basis(n);
  let tangent_v=transpose(basis)*v;
  var xi=random;
  xi.y=mix(xi.y,0.,WORLD_GGX_IMPORTANCE_SAMPLE_BIAS);
  let h=world_sample_visible_ggx(world_sample_disk(xi),roughness,tangent_v);
  return vec4(reflect(-v,basis*h.xyz),h.w);
 }
 return vec4(reflect(-v,n),1.);
}
