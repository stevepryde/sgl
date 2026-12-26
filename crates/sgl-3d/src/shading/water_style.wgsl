// Adapted from Wobble FX Stylized Water (stylized-water/docs/surface.mjs and pond.mjs),
// revision 2b83681fc08ff58f6e9cf44ef2aee468f93d354f.
// Copyright (c) 2026 dxu (MIT License; see LICENSE-wobble-fx.txt).
// Hash adapted from "Hash without Sine" by David Hoskins, Copyright (c) 2014 (MIT License).
// Changed: translated to WGSL, basin-local coordinates, analytical ray-projected pixel
// footprint for WebGPU uniform control flow, named compile-time loop bounds (AR-12),
// and integration into SGL3D's linear HDR waterline resolve.

const BASIN_STYLIZED:u32=256u;
const BASIN_STYLE_CHANGED:u32=512u;

// Compile-time loop caps (AR-12): 3x3 Voronoi neighborhood, 3 sparkle octaves,
// 4 cover grit octaves, and 6 parallax crack-wall steps.
const WATER_STYLE_CELL_RADIUS:i32=1;
const WATER_STYLE_SPARK_OCTAVES:u32=3u;
const WATER_STYLE_GRIT_OCTAVES:u32=4u;
const WATER_STYLE_WALL_STEPS:u32=6u;

struct WaterStyle {
 surface_color:vec3f,
 transmission:f32,
 foam_color:vec3f,
 reflection_strength:f32,
 caustic_color:vec3f,
 surface_caustics:f32,
 caustic_core_color:vec3f,
 caustic_jitter:f32,
 caustic_under_color:vec3f,
 caustic_strength:f32,
 contour_color:vec3f,
 contour_lines:f32,
 emission_color:vec3f,
 emission:f32,
 cover_color:vec3f,
 floating_cover:f32,
 depth_bands:f32,
 flow_speed:f32,
 foam_emission:f32,
 foam_cutout:f32,
 caustic_scale:f32,
 caustic_sharpness:f32,
 caustic_glow:f32,
 caustic_spread:f32,
 caustic_warp:f32,
 caustic_roughness:f32,
 caustic_turn_radians:f32,
 caustic_base:f32,
 caustic_patches:f32,
 caustic_fine:f32,
 caustic_cutout:f32,
 caustic_under:f32,
 caustic_walls:f32,
 caustic_under_depth:f32,
 cell_plates:f32,
 contour_step:f32,
 contour_taper:f32,
 contour_highlight:f32,
 ripple_paint:f32,
 ripple_softness:f32,
 ripple_reach:f32,
 ripple_sparkle:f32,
 cover_scale:f32,
 cover_roughness:f32,
 cover_stretch:f32,
 cover_pieces:f32,
 cover_split:f32,
 cover_sheen:f32,
}

fn water_style_hash(p:vec2f)->vec2f {
 var q=fract(p.xyx*vec3f(0.1031,0.11369,0.13787));
 q+=dot(q,q.yzx+vec3f(19.19));
 return fract((q.xx+q.yz)*q.zy);
}

fn water_style_noise(p:vec2f)->f32 {
 let i=floor(p);
 let s=smoothstep(vec2f(0.),vec2f(1.),fract(p));
 let a=water_style_hash(i).x;
 let b=water_style_hash(i+vec2f(1.,0.)).x;
 let c=water_style_hash(i+vec2f(0.,1.)).x;
 let d=water_style_hash(i+vec2f(1.,1.)).x;
 return mix(mix(a,b,s.x),mix(c,d,s.x),s.y);
}

fn water_style_drift(clock:f32)->vec2f {
 return vec2f(0.052,-0.067)*clock;
}

// Nearest Voronoi cell ID (xy) and distance to the cell border (z).
fn water_style_cell_edge(p:vec2f,jitter:f32,clock:f32)->vec3f {
 let g=floor(p);
 let w=fract(p);
 var near=vec2f(0.);
 var least=8.;
 var next=8.;
 for(var j=-WATER_STYLE_CELL_RADIUS;j<=WATER_STYLE_CELL_RADIUS;j++){
  for(var i=-WATER_STYLE_CELL_RADIUS;i<=WATER_STYLE_CELL_RADIUS;i++){
   let cell=vec2f(f32(i),f32(j));
   let phase=6.2831853*water_style_hash(g+cell);
   let d=cell+0.5+jitter*sin(phase+clock*0.63)-w;
   let l=dot(d,d);
   if l<least {
    next=least;
    least=l;
    near=g+cell;
   } else {
    next=min(next,l);
   }
  }
 }
 return vec3f(near,sqrt(next)-sqrt(least));
}

fn water_style_caustic(style:WaterStyle,p:vec2f,clock:f32,cell_pixel:f32)->f32 {
 let h=water_style_cell_edge(p,style.caustic_jitter,clock).z;
 let dh=max(1e-4,1.4142136*cell_pixel);
 let sharp=mix(style.caustic_sharpness,min(style.caustic_sharpness,0.85/dh),style.surface_caustics);
 return exp(-sharp*h)+style.caustic_glow*exp(-style.caustic_spread*h);
}

fn water_style_meander(style:WaterStyle,q_in:vec2f,clock:f32,pixel_footprint:f32)->vec2f {
 var q=q_in;
 if style.caustic_turn_radians!=0. {
  let c=cos(style.caustic_turn_radians);
  let s=sin(style.caustic_turn_radians);
  q=vec2f(c*q.x-s*q.y,s*q.x+c*q.y);
 }
 if style.caustic_roughness>0. {
  let seen=vec2f(1.)-smoothstep(vec2f(0.012,0.0045),vec2f(0.035,0.013),vec2f(pixel_footprint));
  let coarse=vec2f(water_style_noise(q*11.),water_style_noise(q*11.+31.))-0.5;
  let fine=vec2f(water_style_noise(q*31.+7.),water_style_noise(q*31.+53.))-0.5;
  q+=style.caustic_roughness*(0.055*seen.x*coarse+0.03*seen.y*fine);
 }
 if style.caustic_warp>0. {
  let n=vec2f(water_style_noise(3.7*q-0.2*clock),water_style_noise(4.1*q+0.11*clock))-0.5;
  q+=style.caustic_warp*(0.088*n+0.037*sin(q.yx*8.+vec2f(0.7,-0.54)*clock)+0.012*sin(q.yx*16.-0.56*clock));
 }
 return q;
}

fn water_style_light_lines(style:WaterStyle,q:vec2f,clock:f32,pixel_footprint:f32)->f32 {
 let drift=water_style_drift(clock);
 let cell_pixel=pixel_footprint*style.caustic_scale;
 var line=water_style_caustic(style,q*style.caustic_scale+drift,clock,cell_pixel)
  *(style.caustic_base+style.caustic_patches*water_style_noise(q*2.+0.19*clock));
 if style.caustic_fine>0. {
  let fine_scale=style.caustic_scale*2.63;
  let fine_pixel=pixel_footprint*fine_scale;
  let seen=1.-smoothstep(0.10,0.34,fine_pixel);
  let fine=q*fine_scale+drift+4.7;
  line=max(line,style.caustic_fine*seen*water_style_caustic(style,fine,clock,fine_pixel)*1.5*smoothstep(0.42,0.78,water_style_noise(q*1.7+9.)));
 }
 return line*style.caustic_strength;
}

fn water_style_cut(value:f32,pixel_footprint:f32,scale:f32)->f32 {
 let soft=clamp(0.02+0.35*pixel_footprint*scale,0.02,0.25);
 return smoothstep(0.5-soft,0.5+soft,value);
}

fn water_style_billow(p:vec2f)->f32 {
 return 0.5*water_style_noise(p)
  +0.27*water_style_noise(p*2.1+5.)
  +0.15*water_style_noise(p*4.4+9.)
  +0.08*water_style_noise(p*9.1+2.);
}

// Height-stepped inked contour stripes; x is stripe coverage, y is lit edge highlight.
fn water_style_stripes(style:WaterStyle,x:vec2f,h:f32,slope_mag:f32,clock:f32,pixel_footprint:f32)->vec2f {
 let level=(h*1.6+0.30*x.y+0.05*x.x
  +0.42*mix(1.,0.6,style.contour_taper)*water_style_noise(x*vec2f(0.75,1.5)+vec2f(0.05,-0.08)*clock)
  +0.09*water_style_noise(x*vec2f(2.7,5.1)-0.11*clock))/style.contour_step;
 let width=pixel_footprint*(1.6*slope_mag+0.85)/style.contour_step;
 let thick=mix(0.36,-0.10+0.80*water_style_noise(x*vec2f(1.1,2.9)+3.),style.contour_taper);
 let side=(fract(level)-0.5)*2.;
 let edge_pad=max(0.002,1.6*width);
 let line=1.-smoothstep(thick,thick+edge_pad,abs(side));
 let lip=thick-0.30*smoothstep(0.05,0.5,thick);
 let lip_pad=max(0.001,0.8*width);
 let lit=line*smoothstep(lip-lip_pad,lip+lip_pad,side);
 return mix(vec2f(line,lit),vec2f(0.4,0.12),smoothstep(0.45,1.1,width));
}

// Blinking bioluminescent point sparks that average out smoothly at distance.
fn water_style_sparks(x:vec2f,clock:f32,pixel_footprint:f32)->f32 {
 var sum=0.;
 for(var i=0u;i<WATER_STYLE_SPARK_OCTAVES;i++){
  let freq=select(select(88.,43.,i==1u),21.,i==0u);
  let p=x*freq+f32(i)*7.;
  let cell=floor(p);
  let pick=water_style_hash(cell);
  let d=length(fract(p)-0.5-0.32*(pick-0.5)*2.);
  let pulse=0.5+0.5*sin(clock*(1.5+3.*pick.x)+40.*pick.y);
  let blink=0.35+0.65*pulse*pulse;
  let size=max(0.16,1.7*pixel_footprint*freq);
  sum+=blink*step(0.45,pick.y)*mix(3.4*exp(-d*d/(size*size*0.4)),0.42,smoothstep(0.5,1.4,size));
 }
 return sum;
}

struct WaterCover {
 color:vec3f,
 alpha:f32,
 normal:vec3f,
}

// Procedural floating rock plates, snow cover, or discrete duckweed pieces.
fn water_style_cover(style:WaterStyle,x_in:vec2f,slope:vec2f,broken:f32,sun:vec3f,pixel_footprint:f32)->WaterCover {
 var x=x_in;
 if style.cover_stretch>0. {
  x=vec2f(0.88*x.x+0.48*x.y,0.88*x.y-0.48*x.x)*vec2f(1.-0.6*style.cover_stretch,1.+1.2*style.cover_stretch);
 }
 let p=x*style.cover_scale;
 let body=water_style_billow(p);
 let edge=mix(0.86,0.16,style.floating_cover);
 var hides=smoothstep(edge-0.006,edge+0.016,body+0.12*water_style_noise(p*7.)+0.05*(water_style_noise(p*41.)-0.5)-0.6*broken);
 let e=0.12;
 let rise=vec2f(water_style_billow(p+vec2f(e,0.)),water_style_billow(p+vec2f(0.,e)))-body;
 var grit=vec2f(0.);
 var pits=0.;
 var often=8.;
 var share=1.7;
 for(var i=0u;i<WATER_STYLE_GRIT_OCTAVES;i++){
  let at=p*often+3.;
  let seen=1.-smoothstep(0.16,0.5,2.*pixel_footprint*style.cover_scale*often);
  let here=water_style_noise(at);
  grit+=seen*share*(vec2f(water_style_noise(at+vec2f(0.3,0.)),water_style_noise(at+vec2f(0.,0.3)))-here);
  pits+=select(0.18,0.5,i<2u)*mix(0.5,here,seen);
  often*=2.6;
  share*=0.72;
 }
 var tint=style.cover_color;
 if style.cover_pieces>0. {
  let q=p*24.;
  let grid=floor(q);
  let inside=fract(q);
  var off=vec2f(0.);
  var id=grid;
  var least=9.;
  for(var j=-WATER_STYLE_CELL_RADIUS;j<=WATER_STYLE_CELL_RADIUS;j++){
   for(var i=-WATER_STYLE_CELL_RADIUS;i<=WATER_STYLE_CELL_RADIUS;i++){
    let cell=vec2f(f32(i),f32(j));
    let pick=water_style_hash(grid+cell);
    let d=(cell+0.5+0.6*(pick-0.5)-inside)/(0.27+0.35*pick.y*pick.y+0.05*pick.x);
    let dist2=dot(d,d);
    if dist2<least {
     least=dist2;
     off=d;
     id=grid+cell;
    }
   }
  }
  let size=2.*pixel_footprint*style.cover_scale*24.;
  let far=smoothstep(0.32,0.95,size);
  let pick=water_style_hash(id+7.);
  let home=(id+0.5)/24.;
  let here=smoothstep(edge-0.01,edge+0.03,water_style_billow(home)+0.12*water_style_noise(home*7.)+0.16*(pick.x-0.5)-0.6*broken);
  let pad=max(0.002,size);
  let piece=here*(1.-smoothstep(1.-pad,1.+pad,sqrt(least)));
  hides=mix(hides,mix(piece,hides*0.86,far),style.cover_pieces);
  grit=mix(grit,mix(0.55*off+0.5*(pick-0.5),grit*0.4,far),style.cover_pieces);
  tint*=mix(vec3f(1.),mix(vec3f(0.62,0.72,0.55),vec3f(1.32,1.22,1.05),pick.y),style.cover_pieces*(1.-0.7*far));
 }
 let up=normalize(vec3f(-slope.x-style.cover_roughness*(7.*rise.x+grit.x),1.,-slope.y-style.cover_roughness*(7.*rise.y+grit.y)));
 let light=0.30+0.95*max(0.,dot(up,sun));
 let color=tint*light*mix(1.,0.45+0.55*body+0.75*pits*pits,min(1.,style.cover_roughness));
 return WaterCover(color,hides,up);
}

// Per-cell faceted normal tilt for lava crust and cracked ice plates.
fn water_style_plate_normal(style:WaterStyle,local_xz:vec2f,normal:vec3f,clock:f32,pixel_footprint:f32)->vec3f {
 if style.cell_plates<=0. {
  return normal;
 }
 let slope=-normal.xz/max(normal.y,0.05);
 let paint_at=local_xz+0.35*slope;
 let cell=water_style_cell_edge(water_style_meander(style,paint_at,clock,pixel_footprint)*style.caustic_scale+water_style_drift(clock),style.caustic_jitter,clock).xy;
 let tilted=slope+0.13*style.cell_plates*(water_style_hash(cell+3.)-0.5);
 return normalize(vec3f(-tilted.x,1.,-tilted.y));
}

struct WaterStyleResult {
 color:vec3f,
 covered:f32,
 cover_up:vec3f,
}

fn water_style_apply(
 style:WaterStyle,
 local_xz:vec2f,
 wave_height:f32,
 slope:vec2f,
 ray:vec3f,
 base_ref:vec3f,
 sun_dir:vec3f,
 clock:f32,
 pixel_footprint:f32,
 foam:f32,
 base_color:vec3f,
 reflected:vec3f,
 fresnel_weight:f32,
 env_diffuse:vec3f,
)->WaterStyleResult {
 var col=mix(style.surface_color,base_color,style.transmission);
 let slope_mag=length(slope);
 let paint_at=local_xz+0.35*slope;
 let drift=water_style_drift(clock);

 // 1. Height-stepped inked contour lines across waves.
 if style.contour_lines>0. {
  let band=water_style_stripes(style,local_xz+0.2*slope,wave_height,slope_mag,clock,pixel_footprint);
  col=mix(mix(col,style.contour_color,style.contour_lines*band.x),style.foam_color,style.contour_lines*style.contour_highlight*band.y);
 }

 // 2. Faceted Voronoi cell plates.
 if style.cell_plates>0. {
  let cell=water_style_cell_edge(water_style_meander(style,paint_at,clock,pixel_footprint)*style.caustic_scale+drift,style.caustic_jitter,clock).xy;
  col*=mix(1.,0.62+0.76*water_style_hash(cell).x,style.cell_plates);
 }

 // 3. Parallax crack walls descending beneath surface (ice).
 if style.caustic_walls>0. {
  let lean=base_ref.xz/max(0.3,-base_ref.y)*style.caustic_under_depth;
  var above=water_style_cell_edge(water_style_meander(style,paint_at,clock,pixel_footprint)*style.caustic_scale+drift,style.caustic_jitter,clock);
  var wall=0.;
  for(var i=1u;i<=WATER_STYLE_WALL_STEPS;i++){
   let frac=f32(i)/f32(WATER_STYLE_WALL_STEPS);
   let below=water_style_cell_edge(water_style_meander(style,paint_at+lean*frac,clock,pixel_footprint)*style.caustic_scale+drift,style.caustic_jitter,clock);
   if any(above.xy!=below.xy) {
    let deep=(f32(i)-1.+above.z/max(1e-4,above.z+below.z))/f32(WATER_STYLE_WALL_STEPS);
    let hit=paint_at+lean*deep;
    let frost=0.35+0.65*water_style_noise(vec2f(dot(hit,vec2f(23.,17.)),deep*3.))*(0.6+0.8*water_style_noise(hit*61.+deep*9.));
    wall=(1.-deep)*(1.-deep)*frost;
    break;
   }
   above=below;
  }
  col=mix(col,style.caustic_under_color,style.caustic_walls*wall);
 }

 // 4. Second parallax caustic layer below surface (Wind Waker foam depth).
 if style.caustic_under>0. {
  let offset=paint_at+ray.xz/max(0.3,-ray.y)*style.caustic_under_depth;
  let second=water_style_light_lines(style,water_style_meander(style,offset,clock,pixel_footprint),clock,pixel_footprint);
  let shaped=mix(min(1.,second),water_style_cut(second,pixel_footprint,style.caustic_scale),style.caustic_cutout);
  col=mix(col,style.caustic_under_color,style.caustic_under*shaped);
 }

 // 5. Lifted surface caustics.
 var line=0.;
 var painted=0.;
 if style.surface_caustics>0. {
  let q=water_style_meander(style,paint_at,clock,pixel_footprint);
  let focused=water_style_light_lines(style,q,clock,pixel_footprint);
  line=focused*style.surface_caustics;
  painted=mix(min(1.,line),water_style_cut(line,pixel_footprint,style.caustic_scale),style.caustic_cutout);
 }

 // 6. Procedural floating cover (lava crust, snow, swamp duckweed).
 var covered=0.;
 var cover_up=vec3f(0.,1.,0.);
 if style.floating_cover>0. {
  let broken=smoothstep(0.02,0.5,foam)+smoothstep(0.5,1.4,slope_mag);
  let cover_at=mix(paint_at,local_xz,style.cover_pieces)+drift/style.caustic_scale;
  let top=water_style_cover(style,cover_at,slope,broken,sun_dir,pixel_footprint);
  covered=top.alpha*(1.-min(1.,1.6*painted)*style.cover_split);
  cover_up=top.normal;
  painted*=1.-covered;
  col=mix(col,top.color,covered);
 }

 // Paint surface caustic lines and HDR core glow after cover splits them.
 if line>0. {
  let ink=mix(style.caustic_color,style.caustic_core_color,smoothstep(0.6,2.2,line)*(1.-style.caustic_cutout));
  col=mix(col,ink,painted)+0.6*ink*max(0.,line-1.)*(1.-style.caustic_cutout)*(1.-covered);
 }

 // 7. Reflections scaled by reflection_strength and occluded by floating cover.
 let reflect_mix=clamp(fresnel_weight*style.reflection_strength,0.,1.)*(1.-covered);
 col=mix(col,reflected,reflect_mix);

 // 8. Slope-weighted ripple paint and emissive glow (bioluminescence, lava, neon).
 if style.emission>0. || style.ripple_paint>0. {
  let ramp=mix(max(0.002,0.04*pixel_footprint),style.ripple_softness,smoothstep(0.03,0.10,style.ripple_softness));
  let least=mix(0.14,0.025,style.ripple_reach);
  let span=max(0.002,ramp*mix(1.,0.5,style.ripple_reach));
  var motion=smoothstep(least,least+span,slope_mag);
  if style.ripple_sparkle>0. {
   motion*=mix(1.,0.2+water_style_sparks(local_xz,clock,pixel_footprint),style.ripple_sparkle);
  }
  col=mix(col,style.emission_color,style.ripple_paint*min(1.,motion))+style.emission_color*style.emission*motion;
 }

 // 9. Styled breaker foam (tinted, optional cutout, optional bioluminescent sparkle & glow).
 if foam>0. {
  var styled_foam=mix(foam,smoothstep(0.15,0.18,foam),style.foam_cutout);
  if style.ripple_sparkle>0. {
   styled_foam*=mix(1.,min(1.2,0.10+0.9*water_style_sparks(local_xz*1.3+5.,clock,pixel_footprint)),0.85*style.ripple_sparkle);
  }
  let foam_lit=mix(env_diffuse*style.foam_color,style.foam_color,style.foam_cutout);
  col=mix(col,foam_lit,styled_foam)+style.foam_color*style.foam_emission*styled_foam;
 }

 return WaterStyleResult(max(col,vec3f(0.)),covered,cover_up);
}
