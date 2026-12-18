// The dynamic GI cascades' irradiance and sky visibility at a receiver,
// which the one determination of indirect diffuse light takes
// (surface.wgsl). Reads `frame`, `dynamic_gi_probes` and `linear_sampler`.
//
// Ports Wicked Engine df44c3db4c4927492bc9c791eac715d98d7ed091's
// ddgi_sample_irradiance (WickedEngine/shaders/ShaderInterop_DDGI.h
// 147–317, after Majercik et al. 2019: the eight probes about the point,
// weighted trilinearly from the cell's rest corner, by the smooth backface
// test and by Chebyshev visibility from the probe's depth moments, the
// weight floored and crushed), reading irradiance by the normal from
// revision 95e357f73f28d24e70ce7a1ab8f9fb954de457e4's colour map (251–257)
// in place of its spherical harmonics, MIT (src/LICENSE-wicked.txt).
// Added: the colour tap's alpha, the probe's sky visibility, blended by the
// weights that blend its irradiance (D-59), with an additional confidence
// for sky at depth discontinuities (#1086, SGL3D). A view of a thin shell
// against the sky mixes near hits and far misses in one filtered depth
// footprint. Both the mean and variance then grow, so Chebyshev alone can
// admit the outdoor probe at full weight just inside the shell. Test sky
// against the near side of that spread too. This uses the same moments and
// leaves diffuse weights, bounce and cascade coverage unchanged.
// Changed: a probe not yet blended weighs nothing, nor does an inactive one,
// as NVIDIA RTXGI's sample skips its inactive probes (RTXGI-DDGI
// f33e496ca31b3f0eec1c4e2cbaa8bb620e337fa6, rtxgi-sdk/shaders/ddgi/
// Irradiance.hlsl 101-103; practice only), nor a dormant one, with no
// surface in its cell, for a static receiver, which RTXGI deactivates for
// every receiver: a moving receiver keeps it, so a moving instance in open
// space is lit; and a receiver whose probes all weigh nothing keeps its
// fallback; the volume's share fades to
// nothing over the one spacing past its extent, as RTXGI's volume blend
// weight fades (volume_share.wgsl); f32 in place of half; the sampler is
// `linear_sampler`; a probe's texels are where the volume's scroll stores
// them (ddgi_probe_stored).
// Changed, the weights, to those NVIDIA RTXGI's DDGIGetVolumeIrradiance
// takes (practice only; its code is not copied): the whole wrap-shading weight
// (wrap^2 + 0.2) in place of Wicked's blend of a hard saturate(dot) test with
// it at smooth_backface 0.01, and a floor of 1e-6 in place of 0.01. Wicked's
// pair ties every probe of a receiver near a wall and facing it at the floor,
// those behind the receiver by the hard test and those beyond the wall by
// visibility, so it takes the light beyond the wall: at 0.3 m from a wall of
// an inward-facing room under a sky of radiance 1, 0.35 of it, where the wrap
// weight leaves 1e-4 and the floor 1e-8. RTXGI's further floor of 0.05 on the
// Chebyshev weight is not taken: it raises what an occluded probe gives.
// Changed, the visibility point: offset by Majercik et al. 2021's
// self-shadow bias (JCGT 10(2), equation 2: (n 0.2 + v 0.8) 0.75 times the
// least spacing times 0.3, v toward the viewer), the form of the paper's
// reference implementation in G3D (DDGIVolume.glsl 303, DDGIVolume.cpp 341,
// selfShadowBias 0.3 in DDGIVolumeSpecification.h 43; BSD, practice only),
// in place of Wicked's 1 mm along the normal. RTXGI's DDGIGetSurfaceBias is
// another form, fixed world-space normal and view biases, and is not taken.
// The wrap weight lets the probes behind a surface weigh, and without the
// bias the surface shadows itself against the probes in front: a black
// floor under that sky took 0.96-0.99 of it, and takes 0.998 with the bias.
// A receiver nearer a wall than the bias, facing it and seen head-on, tests
// visibility from beyond the wall (0.3 m from that wall with probes 2 m
// apart: up to 0.11 of the sky; 2e-5 seen 60 degrees off its normal). A
// ray's hit is seen from its ray's origin, and the offset stops there
// (`viewer`): a probe's ray that hits within the bias of a wall beside
// the probe would else test from behind that wall, and a room
// behind a wall 0.1 m thick lit its far side's corners by 5e-4 of a lamp's
// radiance (D-169). Only
// visibility takes the offset point: G3D (DDGIVolume.glsl 313, 325) and
// RTXGI (Irradiance.hlsl 76-87) also find the base cell and the trilinear
// weights from it, where here they stay the receiver's own, as Wicked's are,
// so a surface's light does not shift as its viewer moves. The probes behind
// a small object's faces also return to it light it reflected, so a change
// in the bounce about it fades over tens of frames where Wicked's faded
// within a few.
// Changed, the trilinear weights: floored at 0.001 on each axis, as RTXGI's
// are (Irradiance.hlsl 118; practice only), where Wicked's reach 0. Wicked
// weighs every probe, so a receiver always has one with a whole weight;
// here a probe that lights nothing is skipped, and a receiver exactly on a
// lattice plane (alpha 0 on its axis), whose own plane's probes are
// skipped, gave every probe of its cell that lights a weight of 0 and kept
// its fallback, where a receiver any distance into the cell takes those
// probes at the volume's whole share. The same held across the one spacing
// past each low face, where alpha stays 0. With the floor the probes a step
// off a receiver's plane give it at most 0.006 of its light beside a probe
// that sees it (0.001 by the wrap weight's range, 0.2 to 1.2).
// Changed, the cell: the lattice's last on an axis for a receiver on or
// past its high face too, alpha 1, where Wicked's and RTXGI's base probe is
// the face's own and both of the cell's planes are that one: past a high
// face whose probes light nothing the receiver then had no other probe,
// and the two faces differed (#955).
// Changed: a probe at the receiver's own position, from which it has no
// direction, weighs in the backface test as one in the receiver's tangent
// plane (cosine 0), and a probe at the receiver's visibility point is seen
// without the depth lookup, which has no direction to take: Wicked's and
// RTXGI's normalize a zero vector there.
// Changed, SGL3D's own (D-178, D-186, D-197): every probe's weight is found
// before any irradiance is fetched, probes strictly behind the receiver's
// geometric tangent plane fade smoothly over DDGI_BACK_PLANE_TOLERANCE of the
// least spacing to DDGI_BACK_PLANE_FLOOR whenever visible front-side probes
// carry a pre-trilinear share of the cell (so receivers on a lattice plane
// still suppress behind-plane relocated probes despite the 0.001 trilinear
// floor, while preserving behind-receiver room probes when front-side probes
// are wall-occluded or inactive), and a probe carrying no more than
// DDGI_LEAST_PROBE_SHARE of its cell's weight fetches none and leaves the
// mean to the rest, where Wicked's and RTXGI's fetch every probe's. Sky
// visibility for sky-specular occlusion may be evaluated along the surface's
// roughness-weighted specular dominant reflection direction, normalized by
// the upper-half-space cosine horizon of the geometric plane (#1049).
// Added, SGL3D's own: the cascades. A receiver takes each cascade's light at
// that cascade's share of what the finer ones left it, the last cascade's
// share the volume's above, after the blend weight NVIDIA RTXGI gives a
// volume about a receiver (practice only). The share of a cascade a coarser
// one follows fades inside its own extent, from half a spacing within each
// face, so no cascade but the last gives a receiver light its probes do not
// surround; that share lies about the origin the game gave and not the
// lattice point the probes snapped to, so a scroll moves no receiver's
// share, and the plane of probes a scroll brings in enters at no weight; and
// a cascade none of whose probes about the receiver light takes nothing of
// it, leaving its whole share to the next.
// Changed, SGL3D's own: a cell whose surviving probes are all Chebyshev-
// occluded behind walls would otherwise renormalize their 1e-6 weight floor
// back to 1.0, leaking exterior irradiance and sky visibility into sealed
// interiors. Keep the strongest Chebyshev visibility before the floor
// and the strongest visible support weighted by readiness separately.
// The former bounds physical light, the latter controls competition.
// A provisional active probe blocks fallback even before classification.
// Majercik et al. 2021's TunableShadowBias (G3D's selfShadowBias), at its
// default.
const DDGI_SELF_SHADOW_BIAS:f32=.3;
// Wicked / Majercik weight crush threshold; also the visibility ceiling at
// which a cell with at least one mature survivor keeps full brightness.
const DDGI_WEIGHT_CRUSH_THRESHOLD:f32=.2;
// RTXGI's floor on a probe's trilinear weight along each axis.
const DDGI_TRILINEAR_FLOOR:f32=.001;
// Ties on or within float reconstruction noise of a probe plane step into the
// cell on the receiver's front side (1e-3 of the cascade's least spacing, and
// at least 64 f32 ULPs of each lattice coordinate).
const DDGI_CELL_NORMAL_BIAS:f32=1e-3;
const DDGI_CELL_ROUNDING_STEPS:f32=7.6293945e-6; // 64 * f32::EPSILON
// The least share of its cell's weight a probe's irradiance is fetched
// for: below it, a probe a wall hides (its Chebyshev weight crushed),
// whose irradiance would move the cell's mean by less than this share of
// the probes' contrast (D-178).
const DDGI_LEAST_PROBE_SHARE:f32=1e-5;
// Smooth geometric tangent-plane filtering (#1049): probes strictly behind the
// receiver's tangent plane fade over DDGI_BACK_PLANE_TOLERANCE of the least
// spacing down to DDGI_BACK_PLANE_FLOOR (exact 2^-15, below
// DDGI_LEAST_PROBE_SHARE against an open front-side probe) when open
// front-side probes carry a share of the cell.
const DDGI_BACK_PLANE_TOLERANCE:f32=.15;
const DDGI_BACK_PLANE_FLOOR:f32=1./32768.;
// A cascade's share of a receiver `at` spacings from its first probe, of a
// lattice whose last probe is `last` spacings from it. The last cascade's is
// the volume's (volume_share.wgsl): whole within its extent, fading over the
// spacing past each face. One a coarser cascade follows hands over inside
// its extent: whole from a spacing and a half within each face, fading to
// nothing half a spacing within it, about the origin the game gave, `fade`
// spacings from the first probe, so its light is always between probes.
fn ddgi_cascade_share(at:vec3<f32>,last:vec3<f32>,fade:vec3<f32>,followed:bool)->f32 {
 if !followed {
  return volume_share(at,last);
 }
 let low=.5+fade;
 let high=last-.5+fade;
 let within=saturate(min(at-low,high-at));
 return within.x*within.y*within.z;
}
// One cascade's light at a receiver: the weighted sums of its cell's probes'
// irradiance / PI and sky visibility, the sum of their weights (0 where none
// lights the receiver), and its visible and ready fractions of light.
// A cell already covers the receiver while its probes are being classified.
struct DdgiCascadeLight {
 irradiance:vec3<f32>,
 sky_visibility:f32,
 weight:f32,
 visibility:f32,
 ready_visibility:f32,
 covered:bool,
}
// One probe corner's evaluated visibility and weighting data, kept in registers
// rather than dynamically-indexed local arrays to prevent GPU stack spills.
struct DdgiProbeEval {
 weight:f32,
 plane_share:f32,
 vis_x:f32,
 vis_y:f32,
 sky_conf:f32,
 covered:bool,
}
fn ddgi_eval_probe(
 layer:u32,
 probe_grid_coord:vec3<u32>,
 stored:vec3<u32>,
 origin:vec3<f32>,
 spacing:vec3<f32>,
 probes:vec3<u32>,
 position:vec3<f32>,
 normal:vec3<f32>,
 plane_normal:vec3<f32>,
 bias:vec3<f32>,
 alpha:vec3<f32>,
 offset_f:vec3<f32>,
 min_spacing:f32,
 inv_size:vec2<f32>,
 inv_depth_unit:f32,
 moving:bool,
 total_raw:ptr<function,f32>,
 front_raw:ptr<function,f32>,
)->DdgiProbeEval {
 let data=textureLoad(dynamic_gi_probes,ddgi_probe_data_pixel(stored,probes),layer,0);
 // A probe with nothing in its cell lights moving receivers alone.
 let surfaced=data.a>=DDGI_SURFACED;
 if data.a<=0. || (!surfaced && !moving) {
  return DdgiProbeEval(0.,0.,0.,0.,1.,false);
 }
 let readiness=(data.a-select(DDGI_READY_RANGE,DDGI_SURFACED,surfaced))/DDGI_READY_RANGE;
 if readiness<=0. {
  return DdgiProbeEval(0.,0.,0.,0.,1.,true);
 }
 let probe_pos=ddgi_probe_position(probe_grid_coord,origin,spacing,data.rgb);
 let probe_to_point=position-probe_pos+bias;
 // Never 0, so the probes a step off a receiver's lattice plane weigh
 // where its own are skipped.
 let trilinear=max(vec3(DDGI_TRILINEAR_FLOOR),mix(1.-alpha,alpha,offset_f));
 var weight=1.;
 // Smooth backface test. A probe at the receiver has no direction from
 // it: the cosine of one in its tangent plane.
 let to_probe=probe_pos-position;
 let to_probe_sq=dot(to_probe,to_probe);
 var toward_probe=0.;
 if to_probe_sq>0. {
  toward_probe=dot(to_probe,normal)*inverseSqrt(to_probe_sq);
 }
 let wrap=max(.0001,(toward_probe+1.)*.5);
 weight*=wrap*wrap+.2;
 // Moment visibility test, which a probe at the visibility point
 // passes: no depth is nearer than it.
 var raw_visibility=1.;
 var sky_conf=1.;
 let probe_distance_sq=dot(probe_to_point,probe_to_point);
 if probe_distance_sq>0. {
  // One reciprocal root gives both the direction and the distance.
  let inverse_distance=inverseSqrt(probe_distance_sq);
  let depth_at=vec2<f32>(ddgi_probe_depth_pixel(stored,probes))+ddgi_probe_oct_texels(DDGI_DEPTH_RESOLUTION,probe_to_point*inverse_distance);
  // In the depth moments' unit.
  let dist_to_probe=probe_distance_sq*inverse_distance*inv_depth_unit;
  let moments=textureSampleLevel(dynamic_gi_probes,linear_sampler,depth_at*inv_size,layer,0.).xy;
  let mean=moments.x;
  let variance=abs(mean*mean-moments.y);
  let behind=dist_to_probe-mean;
  if behind>0. {
   let chebyshev_weight=variance/(variance+behind*behind);
   raw_visibility=chebyshev_weight*chebyshev_weight*chebyshev_weight;
   weight*=raw_visibility;
  }
  // Combine the measured spread and one depth texel in quadrature.
  // Move the sky test toward the near side by the extra spread. This
  // grows smoothly from zero so small depth reconstruction differences
  // do not abruptly change ambient fill. Keep the cubed falloff one
  // texel wide so a distant miss cannot also widen the test.
  let footprint=1./f32(DDGI_DEPTH_RESOLUTION);
  let excess=sqrt(variance+footprint*footprint)-footprint;
  let delta=max(behind+excess,0.);
  let confidence=footprint*footprint/(footprint*footprint+delta*delta);
  sky_conf=confidence*confidence*confidence;
 }
 // Avoid zero weight.
 weight=max(.000001,weight);
 // Crush tiny weights but keep the curve continuous, before the
 // trilinear weights.
 if weight<DDGI_WEIGHT_CRUSH_THRESHOLD {
  weight*=weight*weight/(DDGI_WEIGHT_CRUSH_THRESHOLD*DDGI_WEIGHT_CRUSH_THRESHOLD);
 }
 let plane_t=smoothstep(-DDGI_BACK_PLANE_TOLERANCE*min_spacing,0.,dot(to_probe,plane_normal));
 let plane_share=plane_t*plane_t;
 // Readiness reduces a new neighbour's influence before normalization.
 // Only physical visibility can limit the whole cell's brightness.
 weight*=readiness;
 *total_raw+=weight;
 *front_raw+=weight*plane_share;
 weight*=trilinear.x*trilinear.y*trilinear.z;
 let visible=smoothstep(0.,DDGI_WEIGHT_CRUSH_THRESHOLD,raw_visibility);
 return DdgiProbeEval(weight,plane_share,visible,visible*readiness,sky_conf,true);
}
fn ddgi_accum_probe(
 layer:u32,
 stored:vec3<u32>,
 probes:vec3<u32>,
 weight:f32,
 least:f32,
 vis:vec2<f32>,
 confidence:f32,
 normal_texels:vec2<f32>,
 sky_texels:vec2<f32>,
 separate_sky:bool,
 inv_size:vec2<f32>,
 sum_irradiance:ptr<function,vec3<f32>>,
 sum_sky_visibility:ptr<function,f32>,
 sky_weight:ptr<function,f32>,
 sum_weight:ptr<function,f32>,
 max_visibility:ptr<function,vec2<f32>>,
) {
 if weight<=least {
  return;
 }
 *max_visibility=max(*max_visibility,vis);
 let base_pixel=vec2<f32>(ddgi_probe_color_pixel(stored,probes));
 let probe_irradiance=textureSampleLevel(dynamic_gi_probes,linear_sampler,(base_pixel+normal_texels)*inv_size,layer,0.);
 var probe_sky=probe_irradiance.a;
 if separate_sky {
  probe_sky=textureSampleLevel(dynamic_gi_probes,linear_sampler,(base_pixel+sky_texels)*inv_size,layer,0.).a;
 }
 *sum_irradiance+=weight*probe_irradiance.rgb;
 // Downweight uncertain sky, retaining at least the occluded share of
 // the hemisphere over the receiver in the denominator. Normalizing by
 // confidence alone restores a leak when all probes are uncertain, while
 // using full weights darkens a completely exposed deck at grazing angles.
 *sum_sky_visibility+=weight*confidence*probe_sky;
 *sky_weight+=weight*max(confidence,1.-probe_irradiance.a);
 *sum_weight+=weight;
}
// Cascade `layer`'s light at `position` along `normal` on a surface with
// unmapped `geometry_normal`, gathering sky visibility along `sky_direction`
// at alpha roughness `sky_alpha`, seen from `view` (toward the viewer),
// `cells` spacings from its first probe. A `moving` receiver, on a moving
// instance, weighs dormant probes too.
fn ddgi_cascade_light(layer:u32,cells:vec3<f32>,position:vec3<f32>,geometry_normal:vec3<f32>,normal:vec3<f32>,sky_direction:vec3<f32>,sky_alpha:f32,view:vec3<f32>,viewer:f32,moving:bool)->DdgiCascadeLight {
 let cascade=frame.dynamic_gi_cascades[layer];
 let origin=cascade.origin;
 let spacing=cascade.spacing;
 let probes=cascade.probes;
 let last=vec3<f32>(probes-vec3(1u));
 // Every layer is the largest cascade's size.
 let inv_size=1./vec2<f32>(textureDimensions(dynamic_gi_probes));
 let normal_dir=normalize(normal);
 var plane_normal=normal_dir;
 if dot(geometry_normal,geometry_normal)>1e-12 {
  plane_normal=normalize(geometry_normal);
 }
 // The receiver's cell, whose corners it blends: ties on or within depth-
 // reconstruction rounding of an interior probe plane step into the cell on
 // the receiver's front side along `geometry_normal`, plus a small open-air
 // nudge toward the viewer (clamped by `viewer` on short probe rays) and
 // shading `normal` so 2-axis and 3-axis room corner seams step inside on
 // every axis. Trilinear weights, backface and Chebyshev visibility stay at
 // `position` so lighting never swims as the camera moves.
 let min_spacing=min(spacing.x,min(spacing.y,spacing.z));
 let cell_bias=max(vec3(DDGI_CELL_NORMAL_BIAS*min_spacing),DDGI_CELL_ROUNDING_STEPS*abs(position-origin));
 let view_bias=select(.15*cell_bias,min(.15*cell_bias,vec3(.5*viewer)),viewer>0.);
 let nudge=geometry_normal*(.75*cell_bias)+view*view_bias+normal*(.10*cell_bias);
 let cell_cells=cells+nudge/spacing;
 let base_grid_coord=vec3<u32>(clamp(floor(cell_cells),vec3(0.),max(last-1.,vec3(0.))));
 let next_grid_coord=min(base_grid_coord+vec3(1u),probes-vec3(1u));
 let stored0=ddgi_probe_stored(base_grid_coord,probes,cascade.scroll);
 let stored1=ddgi_probe_stored(next_grid_coord,probes,cascade.scroll);
 // Taking the rest pose, as Wicked does.
 let alpha=saturate(cells-vec3<f32>(base_grid_coord));
 // The self-shadow bias, from the receiver toward its viewer and normal,
 // which moves the visibility test alone: the cell and the trilinear
 // weights above are the receiver's own.
 // Toward a viewer `viewer` away (a ray's origin) it reaches the viewer at
 // most: past it lies whatever the ray left, and a hit nearer a surface by
 // its probe than the bias would test the probes' visibility from behind
 // that surface, and take the light beyond it.
 let reach=.75*min_spacing*DDGI_SELF_SHADOW_BIAS;
 let toward=select(.8*reach,min(.8*reach,viewer),viewer>0.);
 let bias=normal*(.2*reach)+view*toward;
 // What every probe shares: where the receiver's normal and sky-visibility
 // direction lie in each probe's irradiance map, and the depth moments' unit.
 let sky_dir=normalize(sky_direction);
 let normal_texels=ddgi_probe_oct_texels(DDGI_COLOR_RESOLUTION,normal_dir);
 let sky_texels=ddgi_probe_oct_texels(DDGI_COLOR_RESOLUTION,sky_dir);
 let separate_sky=any(abs(sky_texels-normal_texels)>vec2(1e-5));
 let inv_depth_unit=1./ddgi_depth_unit(spacing);
 // Evaluate the 8 cell corners explicitly in registers (matching ddgi_cell_offset
 // order 0..7) so Metal/WebGPU never spill dynamically-indexed local arrays.
 var total_raw=0.;
 var front_raw=0.;
 let s0=vec3(stored0.x,stored0.y,stored0.z);
 let s1=vec3(stored1.x,stored0.y,stored0.z);
 let s2=vec3(stored0.x,stored1.y,stored0.z);
 let s3=vec3(stored1.x,stored1.y,stored0.z);
 let s4=vec3(stored0.x,stored0.y,stored1.z);
 let s5=vec3(stored1.x,stored0.y,stored1.z);
 let s6=vec3(stored0.x,stored1.y,stored1.z);
 let s7=vec3(stored1.x,stored1.y,stored1.z);
 let c0=ddgi_eval_probe(layer,vec3(base_grid_coord.x,base_grid_coord.y,base_grid_coord.z),s0,origin,spacing,probes,position,normal,plane_normal,bias,alpha,vec3(0.,0.,0.),min_spacing,inv_size,inv_depth_unit,moving,&total_raw,&front_raw);
 let c1=ddgi_eval_probe(layer,vec3(next_grid_coord.x,base_grid_coord.y,base_grid_coord.z),s1,origin,spacing,probes,position,normal,plane_normal,bias,alpha,vec3(1.,0.,0.),min_spacing,inv_size,inv_depth_unit,moving,&total_raw,&front_raw);
 let c2=ddgi_eval_probe(layer,vec3(base_grid_coord.x,next_grid_coord.y,base_grid_coord.z),s2,origin,spacing,probes,position,normal,plane_normal,bias,alpha,vec3(0.,1.,0.),min_spacing,inv_size,inv_depth_unit,moving,&total_raw,&front_raw);
 let c3=ddgi_eval_probe(layer,vec3(next_grid_coord.x,next_grid_coord.y,base_grid_coord.z),s3,origin,spacing,probes,position,normal,plane_normal,bias,alpha,vec3(1.,1.,0.),min_spacing,inv_size,inv_depth_unit,moving,&total_raw,&front_raw);
 let c4=ddgi_eval_probe(layer,vec3(base_grid_coord.x,base_grid_coord.y,next_grid_coord.z),s4,origin,spacing,probes,position,normal,plane_normal,bias,alpha,vec3(0.,0.,1.),min_spacing,inv_size,inv_depth_unit,moving,&total_raw,&front_raw);
 let c5=ddgi_eval_probe(layer,vec3(next_grid_coord.x,base_grid_coord.y,next_grid_coord.z),s5,origin,spacing,probes,position,normal,plane_normal,bias,alpha,vec3(1.,0.,1.),min_spacing,inv_size,inv_depth_unit,moving,&total_raw,&front_raw);
 let c6=ddgi_eval_probe(layer,vec3(base_grid_coord.x,next_grid_coord.y,next_grid_coord.z),s6,origin,spacing,probes,position,normal,plane_normal,bias,alpha,vec3(0.,1.,1.),min_spacing,inv_size,inv_depth_unit,moving,&total_raw,&front_raw);
 let c7=ddgi_eval_probe(layer,vec3(next_grid_coord.x,next_grid_coord.y,next_grid_coord.z),s7,origin,spacing,probes,position,normal,plane_normal,bias,alpha,vec3(1.,1.,1.),min_spacing,inv_size,inv_depth_unit,moving,&total_raw,&front_raw);
 let covered=c0.covered || c1.covered || c2.covered || c3.covered || c4.covered || c5.covered || c6.covered || c7.covered;
 if total_raw<=0. {
  return DdgiCascadeLight(vec3(0.),0.,0.,0.,0.,covered);
 }
 let front_open=smoothstep(.002,.02,front_raw/total_raw);
 let back_floor=mix(1.,DDGI_BACK_PLANE_FLOOR,front_open);
 let w0=vec4(c0.weight,c1.weight,c2.weight,c3.weight)*mix(vec4(back_floor),vec4(1.),vec4(c0.plane_share,c1.plane_share,c2.plane_share,c3.plane_share));
 let w1=vec4(c4.weight,c5.weight,c6.weight,c7.weight)*mix(vec4(back_floor),vec4(1.),vec4(c4.plane_share,c5.plane_share,c6.plane_share,c7.plane_share));
 let total=((((((w0.x+w0.y)+w0.z)+w0.w)+w1.x)+w1.y)+w1.z)+w1.w;
 // A probe carrying no more than DDGI_LEAST_PROBE_SHARE of the cell's
 // weight, one a wall or the receiver's tangent plane hides, fetches no
 // irradiance and leaves the mean to the rest. The heaviest probe carries at
 // least an eighth, so a cell that lights the receiver always keeps one.
 let least=total*DDGI_LEAST_PROBE_SHARE;
 var sum_irradiance=vec3(0.);
 var sum_sky_visibility=0.;
 var sky_weight=0.;
 var sum_weight=0.;
 var max_visibility=vec2(0.);
 ddgi_accum_probe(layer,s0,probes,w0.x,least,vec2(c0.vis_x,c0.vis_y),c0.sky_conf,normal_texels,sky_texels,separate_sky,inv_size,&sum_irradiance,&sum_sky_visibility,&sky_weight,&sum_weight,&max_visibility);
 ddgi_accum_probe(layer,s1,probes,w0.y,least,vec2(c1.vis_x,c1.vis_y),c1.sky_conf,normal_texels,sky_texels,separate_sky,inv_size,&sum_irradiance,&sum_sky_visibility,&sky_weight,&sum_weight,&max_visibility);
 ddgi_accum_probe(layer,s2,probes,w0.z,least,vec2(c2.vis_x,c2.vis_y),c2.sky_conf,normal_texels,sky_texels,separate_sky,inv_size,&sum_irradiance,&sum_sky_visibility,&sky_weight,&sum_weight,&max_visibility);
 ddgi_accum_probe(layer,s3,probes,w0.w,least,vec2(c3.vis_x,c3.vis_y),c3.sky_conf,normal_texels,sky_texels,separate_sky,inv_size,&sum_irradiance,&sum_sky_visibility,&sky_weight,&sum_weight,&max_visibility);
 ddgi_accum_probe(layer,s4,probes,w1.x,least,vec2(c4.vis_x,c4.vis_y),c4.sky_conf,normal_texels,sky_texels,separate_sky,inv_size,&sum_irradiance,&sum_sky_visibility,&sky_weight,&sum_weight,&max_visibility);
 ddgi_accum_probe(layer,s5,probes,w1.y,least,vec2(c5.vis_x,c5.vis_y),c5.sky_conf,normal_texels,sky_texels,separate_sky,inv_size,&sum_irradiance,&sum_sky_visibility,&sky_weight,&sum_weight,&max_visibility);
 ddgi_accum_probe(layer,s6,probes,w1.z,least,vec2(c6.vis_x,c6.vis_y),c6.sky_conf,normal_texels,sky_texels,separate_sky,inv_size,&sum_irradiance,&sum_sky_visibility,&sky_weight,&sum_weight,&max_visibility);
 ddgi_accum_probe(layer,s7,probes,w1.w,least,vec2(c7.vis_x,c7.vis_y),c7.sky_conf,normal_texels,sky_texels,separate_sky,inv_size,&sum_irradiance,&sum_sky_visibility,&sky_weight,&sum_weight,&max_visibility);
 if sky_weight>0. {
  let horizon=mix(.5+.5*saturate(dot(sky_dir,plane_normal)),1.,saturate(sky_alpha));
  sum_sky_visibility=saturate(sum_sky_visibility/(sky_weight*horizon))*sum_weight;
 }
 return DdgiCascadeLight(sum_irradiance,sum_sky_visibility,sum_weight,max_visibility.x,max_visibility.y,covered);
}
// The cascades' light at `position` along `normal`, seen from `view` (toward
// the viewer): their irradiance / PI; their sky visibility a(n), the alpha
// of the irradiance tap blended with sky confidence, 1 where they have
// no share; and their share of the receiver's
// indirect diffuse: 0 where no cascade lights the frame.
//
// From finest to coarsest, accumulate placement shares independently
// for active coverage, physically visible light and the light assigned
// according to readiness. A warming fine cell can defer to coarser light,
// but a missing or hidden coarser estimate cannot dim a visible fine one.
// Coverage blocks open-sky fallback even in a provisional or hidden cell.
//
// A `probe_hit`, a dynamic GI probe ray's hit, takes the share the cascades'
// placement gives it (`reach`) whatever their probes hold, and the stack's own
// zero where no active cascade covered it (`reach - covered`), at a sky
// visibility of 1, as Wicked's and RTXGI's hits sample their volumes: the
// probes' bounce starts from their own light and never from the sky's
// fallback, while wall-occluded active cascades keep sky visibility out of
// their covered share. Any other receiver keeps its fallback outside
// `covered`. A `moving` receiver, on a moving instance, weighs dormant probes
// too.
fn dynamic_gi_irradiance_sky(position:vec3<f32>,geometry_normal:vec3<f32>,normal:vec3<f32>,sky_direction:vec3<f32>,sky_alpha:f32,view:vec3<f32>,viewer:f32,probe_hit:bool,moving:bool)->VolumeLight {
 var light=VolumeLight(vec3(0.),1.,0.);
 if (frame.flags&FRAME_DYNAMIC_GI)==0u {
  return light;
 }
 let count=min(frame.dynamic_gi_cascade_count,DDGI_MAX_CASCADES);
 var irradiance=vec3(0.);
 var sky_visibility=0.;
 var covered=0.;
 var visible=0.;
 var assigned=0.;
 // What their placement alone gives them, whatever their probes hold.
 var reach=0.;
 for (var layer=0u;layer<count;layer++) {
  let cascade=frame.dynamic_gi_cascades[layer];
  let cells=(position-cascade.origin)/cascade.spacing;
  let followed=layer+1u<count;
  let share=ddgi_cascade_share(cells,vec3<f32>(cascade.probes-vec3(1u)),cascade.fade,followed);
  if share<=0. {
   continue;
  }
  reach+=(1.-reach)*share;
  let lit=ddgi_cascade_light(layer,cells,position,geometry_normal,normal,sky_direction,sky_alpha,view,viewer,moving);
  if lit.covered {
   covered+=(1.-covered)*share;
  }
  if lit.weight>0. {
   visible+=(1.-visible)*share*lit.visibility;
   let take=(1.-assigned)*share*lit.ready_visibility;
   irradiance+=lit.irradiance/lit.weight*take;
   sky_visibility+=lit.sky_visibility/lit.weight*take;
   assigned+=take;
  }
  // Nothing is left the coarser cascades.
  if assigned>=1. {
   break;
  }
 }
 // Readiness affects relative weights only. Restore the visible fraction
 // for both receiver and bounce rays, never the part hidden by a wall.
 if assigned>0. && assigned<visible {
  let scale=visible/assigned;
  irradiance*=scale;
  sky_visibility*=scale;
 }
 if probe_hit {
  if reach<=0. {
   return light;
  }
  // What no active cascade covered is black, and sees the whole sky; occluded
  // active cascades keep sky visibility out of their covered share.
  return VolumeLight(irradiance/reach,(sky_visibility+max(reach-covered,0.))/reach,reach);
 }
 if covered<=0. {
  return light;
 }
 return VolumeLight(irradiance/covered,sky_visibility/covered,covered);
}
fn dynamic_gi_irradiance(position:vec3<f32>,geometry_normal:vec3<f32>,normal:vec3<f32>,view:vec3<f32>,viewer:f32,probe_hit:bool,moving:bool)->VolumeLight {
 return dynamic_gi_irradiance_sky(position,geometry_normal,normal,normal,1.,view,viewer,probe_hit,moving);
}
