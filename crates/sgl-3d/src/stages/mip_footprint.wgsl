// Along one axis: the first texel of the level above that texel `at` of
// this level covers, and the shares of its footprint that texel and the
// next two hold. The level above is `size` texels long and this one
// max(size/2, 1): its one texel whole where size is 1; two texels equally
// where it is even; and where it is odd, 2m+1, three, weighted m-at, m and
// at+1 over 2m+1.
struct MipFootprint {
 first:u32,
 shares:vec3<f32>,
}
fn mip_footprint(at:u32,size:u32)->MipFootprint {
 if size==1u {
  return MipFootprint(0u,vec3(1.,0.,0.));
 }
 if (size&1u)==0u {
  return MipFootprint(2u*at,vec3(.5,.5,0.));
 }
 let below=size/2u;
 return MipFootprint(2u*at,vec3(f32(below-at),f32(below),f32(at+1u))/f32(size));
}
