// Water2 (three.js r187, MIT) hides its surface from its reflection and
// divides light at the interface. Here the ordinary blended BRDF already
// does the latter. Return incident radiance only, with no second Fresnel.
@group(0) @binding(8) var surface_depth:texture_depth_2d;
@group(0) @binding(9) var receivers:texture_2d<f32>;

struct ShorelineSample {
 light:vec4f,
 weight:f32,
}
// A relaxed near plane admits walls down to the lowest trough. Test each
// bilinear contributor against the actual receiver height before filtering.
// A rejected sample means missing coverage, not black reflected light.
fn shoreline(uv:vec2f,world:vec3f)->ShorelineSample {
 let size=vec2f(textureDimensions(planar_picture_depth));
 let pos=uv*size-.5;
 let base=vec2i(floor(pos));
 let f=fract(pos);
 var sum=vec4f(0.);
 var footprint=0.;
 // Four corners of exactly one bilinear footprint.
 const CORNERS=4u;
 for(var i=0u;i<CORNERS;i++) {
  let offset=vec2u(i&1u,i>>1u);
  let p=base+vec2i(offset);
  if any(p<vec2i(0)) || any(p>=vec2i(size)) {continue;}
  let weight=select(1.-f,f,offset==vec2u(1));
  footprint+=weight.x*weight.y;
  let z=textureLoad(planar_picture_depth,p,0);
  if z>0. {
   let ndc=(vec2f(p)+.5)/size*vec2f(2.,-2.)+vec2f(-1.,1.);
   let hit=planar.world_from_picture*vec4f(ndc,z,1.);
   if dot(hit.xyz-world*hit.w,planar.plane.xyz)<0. {continue;}
  }
  sum+=vec4f(max(textureLoad(planar_picture,p,0).rgb,vec3f(0.)),1.)*(weight.x*weight.y);
 }
 // Only geometry outside the texture is absent from the footprint.
 // Rejected submerged light still leaves its share for fallback.
 return ShorelineSample(sum,footprint);
}

fn receiver_picture(position:vec4f)->vec4f {
 let p=vec2i(position.xy);
 let d=textureLoad(surface_depth,p,0);
 let size=vec2f(textureDimensions(surface_depth));
 let ndc=position.xy/size*vec2f(2.,-2.)+vec2f(-1.,1.);
 let point=planar.world_from_clip*vec4f(ndc,d,1.);
 let world=point.xyz/point.w;
 if !gbuffer_under_receiver(d,textureLoad(planar_depth,p,0)) {
  // An opaque surface sharing this plane. The strict receiver test
  // leaves an exactly coplanar blocker in front.
  if planar.opaque==0u {return vec4f(0.);}
  let m=gbuffer_material(textureLoad(planar_material,p,0));
  return planar_radiance(world,gbuffer_reflection_normal(textureLoad(planar_normal,p,0),m.coat));
 }
 let lobe=gbuffer_receiver_lobe(textureLoad(receivers,p,0));
 // A packed tangent frame can turn a flat normal by up to 0.01 degrees
 // (Vertex encoding). At the screen edge even that encoding error would
 // fade a lookup that should stay at its own texel.
 let flat=distance(lobe.normal,planar.plane.xyz)<=radians(.01);
 let lookup=planar_lookup(world,select(lobe.normal,planar.plane.xyz,flat));
 if lookup.z<=0. {return vec4f(0.);}
 let center=shoreline(lookup.xy,world);
 if center.weight<=0. {return vec4f(0.);}
 let base=center.light/center.weight;
 // Project the GGX half-width (slope alpha, twice the angle
 // after reflection) through the cropped reflected projection. The
 // material floor is the sharp case. Integrate a separable tent at
 // its centre and the four axial neighbours, no mip chain or history.
 let alpha=max(0.,lobe.roughness*lobe.roughness-PBR_MIN_PERCEPTUAL_ROUGHNESS*PBR_MIN_PERCEPTUAL_ROUGHNESS);
 let rows=transpose(planar.picture_from_world);
 let radius=alpha*vec2f(length(rows[0].xyz),length(rows[1].xyz));
 let texels=radius*vec2f(textureDimensions(planar_picture));
 let spread=smoothstep(.5,1.,max(texels.x,texels.y));
 if spread==0. {
  return base*lookup.z;
 }
 let x=vec2f(radius.x,0.);
 let y=vec2f(0.,radius.y);
 let s0=shoreline(lookup.xy-x,world);
 let s1=shoreline(lookup.xy+x,world);
 let s2=shoreline(lookup.xy-y,world);
 let s3=shoreline(lookup.xy+y,world);
 let edge_weight=s0.weight+s1.weight+s2.weight+s3.weight;
 if edge_weight<=0. {
  return base*lookup.z;
 }
 let edges=(s0.light+s1.light+s2.light+s3.light)/edge_weight;
 return mix(base,edges,spread*.5)*lookup.z;
}

// Strip transmitting marks that matched a coplanar opaque surface rather
// than winning the strictly nearer receiver pass.
@fragment fn receiver_mask_clear_fs(@builtin(position) position:vec4f)->@location(0) f32 {
 let p=vec2i(position.xy);
 if gbuffer_under_receiver(textureLoad(surface_depth,p,0),textureLoad(planar_depth,p,0)) {discard;}
 return 0.;
}

@fragment fn receiver_planar_fs(@builtin(position) position:vec4f)->@location(0) vec4f {
 if planar_coverage_place(planar_coverage,vec2i(position.xy))!=planar.place {discard;}
 return receiver_picture(position);
}

struct ScreenPicture {
 @location(0) light:vec4f,
 @location(1) covered:f32,
}
// Only with SSR: expose misses to its normal trace, before it runs.
// The first draw initializes the mask for all other reflectors. Each
// subsequent draw replaces its own place alone.
@fragment fn receiver_screen_fs(@builtin(position) position:vec4f)->ScreenPicture {
 let p=vec2i(position.xy);
 let place=planar_coverage_place(planar_coverage,p);
 if place!=planar.place {
  if planar.first==0u {discard;}
  return ScreenPicture(vec4f(0.),f32(place)/255.);
 }
 let light=receiver_picture(position);
 // A fully covered footprint can sum to just below one. Classify in
 // the same binary16 precision that stores its confidence.
 let covered=quantizeToF16(light.a)>=1. || !gbuffer_under_receiver(textureLoad(surface_depth,p,0),textureLoad(planar_depth,p,0));
 return ScreenPicture(light,select(0.,f32(place)/255.,covered));
}

// The destination is the screen method's premultiplied RGBA. Scale
// all four channels together before the picture goes over it, even at
// a total picture miss. Ordinary receivers fade in forward shading.
@fragment fn receiver_fade_fs(@builtin(position) position:vec4f)->@location(0) vec4f {
 let p=vec2i(position.xy);
 if planar_coverage_place(planar_coverage,p)==0u ||
    !gbuffer_under_receiver(textureLoad(surface_depth,p,0),textureLoad(planar_depth,p,0)) {discard;}
 let roughness=gbuffer_receiver_lobe(textureLoad(receivers,p,0)).roughness;
 return vec4f(specular_trace_fade(roughness,planar.trace.x,planar.trace.y));
}

@group(0) @binding(10) var filtered:texture_2d<f32>;
@fragment fn receiver_over_fs(@builtin(position) position:vec4f)->@location(0) vec4f {
 let light=textureLoad(filtered,vec2i(position.xy),0);
 if light.a<=0. {discard;}
 return light;
}
