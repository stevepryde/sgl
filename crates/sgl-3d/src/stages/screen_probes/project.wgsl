// The screen probes' projection: each probe's irradiance / PI and sky
// visibility over the normals about its own, from its 8×8 radiance, as its
// irradiance map (common.wgsl, SCREEN_PROBE_MAP_SIDE). A thread is a probe.
//
// Stands where FfxBrixelizerGIProjectScreenProbes does
// (ffx_brixelizergi_main.h 1067–1127, see common.wgsl), which projects a
// probe's texels onto nine spherical harmonics' coefficients that each
// pixel evaluates along its normal. Changed: over the probe's own normal
// the irradiance is the texels' sum by their cosine shares, each a texel's
// mean clamped cosine over SCREEN_PROBE_COSINE_SAMPLES cells, as the rays
// were drawn (trace.wgsl), which a uniform surrounding makes its radiance
// exactly. Over a normal n beside it, it is that and the first order of
// its change: the clamped cosine's sum over the sphere changes with n by
// the sum over the texels above the probe's plane of their radiance times
// their directions, the vector irradiance, since a texel at the horizon
// weighs nothing; so does the cosines' own sum, which the texels' sum is
// taken over, and a uniform surrounding lights every normal alike. The
// change has no part along the probe's normal, so over the two components
// of n across it the light is a plane, which the map holds at its texels
// and a bilinear sample reads exactly: a pixel reads four maps with one
// filtered sample each, where nine coefficients cost it thirty-six loads
// and a loop over the texels for each coefficient cost a probe more than
// its rays (D-167). The texels that hold no radiance, under the probe's
// horizon or not yet traced, take the mean of those that do, as Brixelizer
// GI's do.
@group(0) @binding(0) var<uniform> probes:ScreenProbeParams;
@group(0) @binding(1) var<uniform> basis:ScreenProbeBasis;
@group(0) @binding(2) var probe_position:texture_2d<f32>;
@group(0) @binding(3) var probe_normal:texture_2d<f32>;
// The probes' radiance as the integration left it (integrate.wgsl).
@group(0) @binding(4) var probe_radiance:texture_2d<f32>;
// Each probe's map: irradiance / PI in rgb and the sky's visibility in a,
// -1 throughout a probe that holds no radiance.
@group(0) @binding(5) var probe_light:texture_storage_2d<rgba16float,write>;

@compute @workgroup_size(8,8)
fn project(@builtin(global_invocation_id) id:vec3<u32>) {
 let tile=id.xy;
 if any(tile>=probes.tiles) {
  return;
 }
 let probe=screen_probe_unpack(textureLoad(probe_position,tile,0),textureLoad(probe_normal,tile,0));
 let frame=screen_probe_frame(probe.normal);
 // Over the texels that hold radiance (rgb, and in a whether a miss gave
 // it): their sum and count; their sum by their cosine shares; and, over
 // those above the probe's plane, by their centres' cosines and by their
 // centres' components along the frame's two vectors. Over the texels
 // that hold none, the same weights' sums.
 var sum=vec4(0.);
 var held=0.;
 var by_share=vec4(0.);
 var level=vec4(0.);
 var across_x=vec4(0.);
 var across_y=vec4(0.);
 // The weights' sums over the texels that hold none (x: shares, y:
 // cosines, zw: the centres' components), and over all.
 var rest=vec4(0.);
 var total=vec4(0.);
 if probe.valid {
  for(var index=0u;index<SCREEN_PROBE_TEXELS;index++) {
   let texel=vec2(index%SCREEN_PROBE_SIDE,index/SCREEN_PROBE_SIDE);
   let stored=textureLoad(probe_radiance,screen_probe_atlas(tile,texel),0);
   let holds=stored.a>0.;
   let value=vec4(stored.rgb,select(0.,1.,stored.a>=SCREEN_PROBE_DISTANT));
   var share=0.;
   for(var cell=0u;cell<SCREEN_PROBE_COSINE_SAMPLES;cell++) {
    share+=max(dot(basis.directions[index*SCREEN_PROBE_COSINE_SAMPLES+cell].xyz,probe.normal),0.);
   }
   let centre=screen_probe_texel_direction(texel,vec2(.5));
   let cosine=max(dot(centre,probe.normal),0.);
   // A centre under the plane weighs nothing, and its direction neither.
   let above=select(0.,1.,cosine>0.);
   let weights=vec4(share,cosine,dot(centre,frame.x)*above,dot(centre,frame.y)*above);
   total+=weights;
   if holds {
    sum+=value;
    held+=1.;
    by_share+=value*weights.x;
    level+=value*weights.y;
    across_x+=value*weights.z;
    across_y+=value*weights.w;
   } else {
    rest+=weights;
   }
  }
 }
 let cells=SCREEN_PROBE_MAP_SIDE*SCREEN_PROBE_MAP_SIDE;
 if held<=0. || total.x<=0. || total.y<=0. {
  for(var at=0u;at<cells;at++) {
   textureStore(probe_light,tile*SCREEN_PROBE_MAP_SIDE+vec2(at%SCREEN_PROBE_MAP_SIDE,at/SCREEN_PROBE_MAP_SIDE),vec4(0.,0.,0.,-1.));
  }
  return;
 }
 let mean=sum/held;
 let own=(by_share+mean*rest.x)/total.x;
 let straight=(level+mean*rest.y)/total.y;
 // The light's change with the normal's two components across the probe's.
 let tilt_x=(across_x+mean*rest.z-straight*total.z)/total.y;
 let tilt_y=(across_y+mean*rest.w-straight*total.w)/total.y;
 for(var at=0u;at<cells;at++) {
  let cell=vec2(at%SCREEN_PROBE_MAP_SIDE,at/SCREEN_PROBE_MAP_SIDE);
  let across=(vec2<f32>(cell)/f32(SCREEN_PROBE_MAP_SIDE-1u)*2.-1.)*SCREEN_PROBE_MAP_SINE;
  let light=own+tilt_x*across.x+tilt_y*across.y;
  textureStore(probe_light,tile*SCREEN_PROBE_MAP_SIDE+cell,vec4(max(light.rgb,vec3(0.)),saturate(light.a)));
 }
}
