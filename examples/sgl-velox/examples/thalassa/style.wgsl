// Thalassa Sanctum. Adapted from sgl-tech, MIT, Copyright (c) 2026 Steve Pryde.
// See ../../LICENSE-Thalassa. The example owns every location and material ID.
// Functions implement the sgl_velox::DEFAULT_STYLE interface.

// Signed relief across the sunward rim and the opposite inner wall.
fn crater(q:vec2f)->f32 {
    let cell=floor(q);
    let center=.29+.42*vec2f(hash2(cell),hash2(cell+2.9));
    let delta=fract(q)-center;
    let d=length(delta)/(.085+.15*hash2(cell+17.));
    let rim=exp(-43.*(d-1.)*(d-1.));
    let slope=dot(delta,vec2f(-.81,.58))/max(.001,length(delta));
    return (.23+.29*slope)*rim-(.23+.16*slope)*(1.-smoothstep(.49,1.,d));
}

fn satellite(sky:vec3f,ray:vec3f,axis:vec3f,radius:f32,rings:bool)->vec3f {
    if dot(ray,axis)<.8 {return sky;}
    let right=normalize(cross(axis,vec3f(0.,1.,0.)));
    let up=cross(right,axis);
    let p=vec2f(dot(ray,right),dot(ray,up))/radius;
    let r=length(p);
    if r>select(1.05,2.4,rings) {return sky;}
    var c=sky;
    if r<1.05 {
        let h=sqrt(max(0.,1.-r*r));
        let q=p+vec2f(.28,-.19)*h+axis.xy;
        let mare=smoothstep(.32,.68,clouds(q*4.9));
        let relief=crater(q*6.7)+.46*crater(q*14.3);
        let albedo=max(.11,.28+.65*mare+.21*noise(q*46.)+relief);
        let mu=dot(vec3f(p,h),normalize(vec3f(-.7,.48,.38)));
        let day=smoothstep(-.042,.069,mu)*(.21+1.73*max(0.,mu));
        let night=vec3f(.075,.13,.22)+.28*sky;
        let ice=night+vec3f(.69,.83,1.)*albedo*(day+.095);
        let lit_limb=smoothstep(-.15,.45,mu);
        let limb_fade=1.-smoothstep(.995,1.045,r);
        let limb=vec3f(.12,.26,.47)*exp(-32.*abs(1.-r))*lit_limb*limb_fade;
        c=mix(sky,ice,1.-smoothstep(.991,1.006,r))+limb;
    }
    if rings {
        let q=mat2x2f(.937,-.35,.35,.937)*p;
        let u=length(q*vec2f(1.,5.1));
        let span=smoothstep(1.21,1.34,u)*(1.-smoothstep(2.19,2.33,u));
        let gap=smoothstep(.026,.088,abs(u-1.85));
        let bands=.73+.21*cos(24.*u)+.06*cos(47.*u);
        let front=select(smoothstep(.98,1.,r),1.,q.y<0.);
        c+=vec3f(1.32,1.21,1.05)*front*span*bands*gap;
    }
    return c;
}

fn sky_layer(base:vec3f,ray:vec3f)->vec3f {

    if ray.y<=.04 {return base;}
    let east=normalize(vec3f(.109,.366,-1.));
    let west=normalize(vec3f(-.259,.345,1.));
    var sky=satellite(base,ray,east,.054,false);
    sky=satellite(sky,ray,normalize(vec3f(-.226,.29,-1.)),.019,true);
    sky=satellite(sky,ray,west,.139,false);

    let p=ray.xz/(ray.y+.09)*1.81+cam.eye.w*.003;
    let vapor=clouds(p*3.9+cam.eye.w*.006);
    let q=p+vapor*.23;
    let billow=1.-abs(2.*noise(q*13.+vapor)-1.);
    // Broad breaks in the cloud deck leave moving wisps across both moons.
    let opening=max(smoothstep(.971,.998,dot(ray,east)),smoothstep(.931,.996,dot(ray,west)));
    let cover=clouds(q)+.28*(vapor-.5)+.072*(billow-.5)-.22*opening;
    let toward=sun.xz;
    let near=clouds(q+.096*toward);
    let far=clouds(q+.27*toward);
    let rim=max(0.,cover-near)+.42*max(0.,near-far);
    let light=smoothstep(.25,.74,.57*cover+.43*vapor+.94*rim-.36*(far-.5));
    let cloud=mix(vec3f(.22,.32,.49),vec3f(3.24,2.83,2.29),light);
    let forward=pow(max(0.,dot(ray,sun)),6.);
    let lining=vec3f(1.,.71,.37)*rim*(.93+5.4*forward);
    let opacity=.79*smoothstep(.39,.74,cover);
    let color=mix(sky,cloud+lining,opacity);
    return mix(base,color,smoothstep(.04,.13,ray.y));
}
fn coast_distance(x:vec2f)->f32{
return 16.*textureSampleLevel(coast,linear,(x+vec2f(176.,256.))/320.,0.).x;
}
fn whitewash(x:vec2f,t:f32,swell:f32,dist:f32)->f32 {
    // Headlands flanking the lagoon also face open water on their outer sides.
    let exposure=max(swell,smoothstep(42.,77.,abs(x.x)));
    if exposure<=0. {return 0.;}
    let d=coast_distance(x);
    let falls=vec2f(abs(x.x)-16.,x.y+95.6);
    let r2=dot(falls,falls);
    if d>6.5 && r2>81. {return 0.;}
    let detail=1.-smoothstep(26.,135.,dist);
    let phase=t*(6.2831853/48.);
    let drift=vec2f(cos(5.*phase),sin(5.*phase));
    let eddy=mix(.52,clouds(.83*x+.51*drift),.35+.65*detail);
    let surge=sin(12.*phase+1.45*d+4.*eddy+dot(x,vec2f(.31,-.42)));
    let reach=d-.65*surge-2.1*(eddy-.5);
    let wash=1.-smoothstep(.45,4.5,reach);
    let plunge=exp(-.086*r2);
    let froth=mix(.5,noise(3.4*x+2.6*eddy-drift),detail);
    let lace=(1.-smoothstep(.02,.18+.16*(1.-detail),abs(froth-.5)))*detail;
    let body=smoothstep(.36,.86,eddy+.28*lace+.15*froth+.18*plunge);
    return exposure*max(wash,plunge)*body;
}

fn filter_roughness(r:f32,v:f32)->f32{return sqrt(sqrt(r*r*r*r+v));}
// A simplex corner contributes a C2 height and its analytic XYZ gradient.
// Differencing the final height in screen quads gave adjacent pixels the
// same slope, especially conspicuous in the wet, grazing highlights.
fn corner(cell:vec3f,d:vec3f)->vec4f {
    var h=fract(cell*vec3f(.1031,.11369,.13787));
    h+=dot(h,h.yzx+33.33);
    let g=normalize(fract((h.xxy+h.yzz)*h.zyx)*2.-.999);
    let a=max(0.,.5-dot(d,d));
    let v=dot(g,d);
    return a*a*a*vec4f(a*v,a*g-8.*v*d);
}

fn mineral(p:vec3f,scale:vec3f,pixel:f32)->vec4f {
    let q=p*scale;
    let cell=floor(q+dot(q,vec3f(1./3.)));
    let d=q-cell+dot(cell,vec3f(1./6.));
    let order=step(d.yzx,d);
    let i=min(order,1.-order.zxy);
    let j=max(order,1.-order.zxy);
    let v=corner(cell,d)+corner(cell+i,d-i+1./6.)
        +corner(cell+j,d-j+1./3.)+corner(cell+1.,d-.5);
    let bandwidth=pixel*max(max(scale.x,scale.y),scale.z);
    return vec4f(.5,0.,0.,0.)+v*vec4f(1.,scale)*(32.*(1.-smoothstep(.14,.58,bandwidth)));
}

fn rock_normal(n:vec3f,slope:vec3f)->vec3f {
    let tangent=slope-n*dot(n,slope);
    return normalize(n-tangent*inverseSqrt(1.+dot(tangent,tangent)));
}
// Surface gradient of a height in metres. The two screen derivatives span
// the triangle regardless of its UV seams, winding or orientation.
fn relief(ctx:SurfaceContext,n:vec3f,height:f32)->vec3f {
    let x=ctx.position_dx;
    let y=ctx.position_dy;
    let a=cross(y,n);
    let b=cross(n,x);
    let det=dot(x,a);
    let slope=sign(det)*(a*dpdx(height)+b*dpdy(height))/max(abs(det),1e-10);
    return normalize(n-slope*inverseSqrt(1.+dot(slope,slope)));
}

fn spray(uv:vec2f,t:f32)->f32 {
    let q=vec2f(uv.x*8.,uv.y*6.-t*2.61);
    let curl=clouds(q*vec2f(.56,1.3))-.5;
    let flow=q+vec2f(curl*(.56+uv.y*2.2),curl*.57);
    let veins=clouds(flow*vec2f(2.1,.61));
    let strands=noise(flow*vec2f(12.,2.4));
    let billow=noise(flow*vec2f(.43,3.7));
    return clamp(.82*veins+.34*strands+.38*billow+.34*curl-.23,.015,1.);
}
fn ray_color(uv:vec2f,state:vec4f,t:f32)->vec3f {
    if state.w>0. {
        let a=spray(uv,t);
        return state.xyz*a*(.38+.82*a);
    }
    // Exported V runs from one at the root to zero at the tip.
    let growth=1.-uv.y;
    if state.w<0. {
        let veins=noise(vec2f(uv.x*8.,growth*4.));
        let tip=smoothstep(.64,1.,growth+.072*(veins-.5));
        // 9 exact cycles per 48 s tour so the bioluminescent pulse wraps cleanly.
        let pulse=1.+.092*sin(t*1.1780972-3.6*growth+veins);
        let light=(.29+.42*growth+2.17*tip)*pulse;
        return state.xyz*light*mix(vec3f(1.),vec3f(1.11,1.21,1.06),tip);
    }
    // Only the underside and outer lip of each cap carry a gill material.
    let gill=pow(abs(sin(uv.x*87.9646)),6.);
    let rim=smoothstep(.18,.39,growth);
    return state.xyz*(.48+.41*gill+.42*rim+.17*exp(-14.*growth));
}
// The nearest hexagonal cell is in the 3 by 3 neighborhood.
const CELL_RADIUS=1;
fn column_joint(x:vec2f)->vec3f {
    var near=vec3f(8.);
    var next=near;
    for (var j=-CELL_RADIUS;j<=CELL_RADIUS;j++) {
        for (var i=-CELL_RADIUS;i<=CELL_RADIUS;i++) {
            let k=vec2f(f32(i),f32(j));
            let cell=floor(x)+k;
            let seed=vec2f(hash2(cell),hash2(cell+8.21));
            let d=fract(x)-k-.17-.66*seed;
            let r=vec3f(length(d),d);
            next=select(next,select(r,near,r.x<near.x),r.x<next.x);
            near=select(near,r,r.x<near.x);
        }
    }
    let gap=next.x-near.x;
    let grad=next.yz/max(.01,next.x)-near.yz/max(.01,near.x);
    return vec3f(gap,grad*smoothstep(0.,.065,gap));
}

fn rock(s:MaterialSurface,ctx:SurfaceContext)->MaterialSurface {
    var o=s;
    let pos=ctx.position;
    let n=ctx.geometry_normal;
    let pixel=ctx.world_pixel_size;
    let q=pos+vec3f(.092*pos.y,.114*pos.z-.079*pos.x,.048*pos.y);
    let coarse=mineral(q,vec3f(.49,.16,.44),pixel);
    let medium=mineral(q,vec3f(1.74,1.18,1.81),pixel);
    let fine=mineral(q,vec3f(6.9),pixel);
    let micro=mineral(q,vec3f(24.),pixel);
    let fbm=.29*coarse+.141*medium+.052*fine;
    let warp=fbm.x-.2415;
    let column=column_joint(.67*q.xz+vec2f(warp,-.69*warp));
    let flutes=mineral(q,vec3f(3.2,.36,3.4),pixel);
    let block=coarse.x;
    let chips=medium.x;
    let grit=fine.x;
    let grain=micro.x;
    let flute=flutes.x;
    let layer=fract(.49*q.y+.38*block+warp)-.5;
    let strata=abs(layer);
    let split=exp(-12.*column.x);
    let seam=exp(-28.*strata)*smoothstep(.12,.61,block);
    let crack=max(split,seam);
    let ledge=exp(-7.*strata);
    let joint=.67*vec3f(column.y,0.,column.z)+fbm.yzw*(column.y-.69*column.z);
    let bedding=vec3f(0.,.49,0.)+.38*coarse.yzw+fbm.yzw;
    let veins=joint*(1.12*split+.46*exp(-4.1*column.x))
        +bedding*(.64*ledge+1.53*seam)*layer*inverseSqrt(.0009+layer*layer);
    let slope=veins*(1.-smoothstep(.027,.21,pixel))+.21*coarse.yzw
        +.098*medium.yzw+.084*flutes.yzw+.019*fine.yzw+.004*micro.yzw;

    // Evaluate spray along the falling sheets, from the pool to the lip.
    // In the outer pair the curtain runs along X instead of Z.
    let h=clamp(pos.y,0.,26.);
    let inner=vec2f(abs(pos.x)-16.-.45*h,pos.z+select(61.,42.,pos.x>0.));
    let outer=vec2f(pos.z+95.6-.49*h,abs(pos.x)-16.);
    let distance_to_fall=min(length(inner),length(outer));
    let spray=(1.-smoothstep(3.8,6.6,distance_to_fall+1.6*(flute-.5)))
        *(1.-smoothstep(24.,27.,pos.y));
    let wet=max(spray,1.-smoothstep(3.,3.65,pos.y-.64*flute-.39*split));
    let colony=.53*block+.27*chips+.2*grit;
    let pocket=smoothstep(.45,.72,colony+.28*crack);
    let moss=smoothstep(.49,.84,n.y*.77+.58*pocket+.18*(grain-.5))*
        smoothstep(.03,.38,n.y)*(1.-wet);

    let flecks=.76*(chips-.5)+.52*(flute-.5)+.83*(grit-.5)+.39*(grain-.5);
    let slate=clamp(s.base_color.rgb*(.68+.56*block+flecks),vec3f(.025),vec3f(.065));
    let velvet=mix(vec3f(.009,.028,.014),vec3f(.047,.078,.017),colony)
        *(.21+.83*grit+.61*grain)+vec3f(.024,.037,.006)*smoothstep(.61,.87,grain);
    // The lips shade the interior of narrow joints even in direct sun.
    let cavity=1.-.62*crack-.21*ledge;
    o.base_color=vec4f(mix(slate*(1.-.55*wet)*cavity,velvet,moss),1.);
    o.occlusion=s.occlusion*(1.-.86*crack)*(.36+.41*chips+.23*flute);
    let dry=clamp(s.roughness+.14*(grit-.5),.62,.85);
    // Fold subpixel slope energy into the specular lobe as each band
    // drops out. Keep the broad reflected sky on the splash line.
    let distant=smoothstep(5.,81.,ctx.view_depth);
    let variance=.023*smoothstep(.002,.024,pixel)+.049*smoothstep(.021,.11,pixel)
        +.036*distant;
    // SGL adds variance to squared GGX alpha. Convert the slope
    // spread above from alpha to alpha squared.
    let film=.104+.139*flute+.045*crack;
    let wet_rough=filter_roughness(film,variance*(2.*film*film+variance));
    o.roughness=mix(mix(dry,wet_rough,wet),.88+.08*grit,moss);
    o.specular=mix(.46,.98-.27*distant,wet)*(1.-moss);
    o.ior=mix(1.51,1.333,wet);
    let facets=rock_normal(n,slope*(.93-.44*distant)*(1.-.23*wet));
    o.normal=normalize(mix(facets,s.normal,(.21-.1*wet)*(1.-.66*distant)));
    return o;
}
fn trail(s:MaterialSurface,ctx:SurfaceContext)->MaterialSurface {
    var o=s;
    let n=ctx.geometry_normal;
    let pos=ctx.position;
    let top=smoothstep(.93,.999,n.y);
    // Roughness encodes the pool in the baked material. Only the flat crown
    // retains standing water. Damp edges keep their porous normals.
    let pool=top*(1.-smoothstep(.042,.22,s.roughness));
    let grain=1.-smoothstep(.002,.009,ctx.world_pixel_size);
    let grit=mix(.5,noise(pos.xz*137.+pos.y),grain);
    let pore=smoothstep(.61,.92,grit);
    let patina=noise(pos.xz*5.3+.4*grit);
    let moss=(1.-top)*smoothstep(.38,.78,patina+.19*pore);
    let basalt=mix(s.base_color.rgb,vec3f(.014,.039,.009)*patina,moss);
    o.base_color=vec4f(basalt*mix(.79+.39*grit-.43*pore,.53,pool),1.);
    o.occlusion=s.occlusion*(.46+.54*top)*(1.-.47*pore*(1.-pool));
    // A fading ring stays inside its cell, with staggered impacts in the mist.
    // 30 exact cycles per 48 s tour (30/48 = 0.625) so raindrop rings wrap cleanly.
    let tile=pos.xz*4.3;
    let seed=hash2(floor(tile));
    let age=fract(.625*ctx.time+seed);
    let r=length(fract(tile)-.36-.28*vec2f(seed,hash2(floor(tile)+4.9)));
    let front=r-.34*age;
    let ring=sin(109.*front)*exp(-630.*front*front)*age*(1.-age)*grain;
    let stone=relief(ctx,s.normal,-.0014*pore);
    let puddle=relief(ctx,vec3f(0.,1.,0.),.00019*ring);
    o.normal=normalize(mix(stone,puddle,pool));
    o.roughness=mix(mix(max(.23,s.roughness),.94,moss),clamp(s.roughness,.015,.035),pool);
    o.specular=1.-moss;
    o.ior=mix(s.ior,1.333,pool);
    return o;
}
fn bed(s:MaterialSurface,ctx:SurfaceContext)->MaterialSurface {
    var o=s;
    let pos=ctx.position;
    let area=smoothstep(.16,.84,-pos.y)*(1.-smoothstep(12.,38.,ctx.view_depth));
    let lines=caustic_lines(pos,ctx.time);
    let rock=1.-smoothstep(.14,.32,ctx.color.r);
    let n=ctx.geometry_normal;
    let pixel=ctx.world_pixel_size;
    let coarse=mineral(pos,vec3f(5.1,2.6,4.2),pixel);
    let medium=mineral(pos,vec3f(13.),pixel);
    let fine=mineral(pos,vec3f(48.),pixel);
    let crag=coarse.x;
    let crust=medium.x;
    let grit=fine.x;
    let pit=smoothstep(.58,.83,grit+.12*crag);
    let joint=exp(-26.*abs(crag+.11*crust-.55));
    let algae=smoothstep(.48,.76,.58*crag+.42*crust+.21*n.y+.18*joint);
    let crystal=smoothstep(.69,.88,grit)*smoothstep(.37,.76,crust);
    let stone=vec3f(.063,.072,.056)*crystal+mix(vec3f(.027,.036,.042),vec3f(.094,.148,.041),algae)
        *(.11+1.41*crust)*(.35+1.21*grit)*(1.-max(.63*pit,.74*joint));
    let slope=.032*coarse.yzw+.012*medium.yzw+.003*fine.yzw;
    let detail=1.-smoothstep(8.,37.,ctx.view_depth);
    o.normal=normalize(mix(s.normal,rock_normal(n,slope*detail),rock*.91));
    o.roughness=mix(s.roughness,.52+.34*algae+.09*(1.-detail),rock);
    o.occlusion*=1.-rock*max(.68*pit,.84*joint);
    let sand=mix(s.base_color.rgb,vec3f(.016,.048,.055),smoothstep(55.,69.,-pos.z));
    o.base_color=vec4f(mix(sand,stone,rock)*(vec3f(1.)+area*lines*mix(vec3f(5.3,4.1,2.3),vec3f(3.3,4.6,3.5),crag)),s.base_color.a);
    return o;
}
fn flow(s:MaterialSurface,ctx:SurfaceContext,tint:vec4f)->MaterialSurface {
    var o=s;
    let t=ctx.time;
    let veil=ctx.color.r;
    let uv=ctx.uv;
    let f=spray(uv+vec2f(ctx.color.g*1.57,0.),t);
    let along=vec2f(uv.x*6.+ctx.color.g*17.,uv.y*13.-t*4.4);
    let curl=noise(along)-.5;
    let ragged=noise(along*vec2f(4.9,3.7)+curl*2.1);
    let fringe=min(uv.x,1.-uv.x);
    let spray_width=.14*curl+.082*(ragged-.5)+.045*veil;
    let edge=smoothstep(.0,.081,fringe)*smoothstep(-.046,.31,fringe-spray_width);
    let eddy=noise(along.yx*2.6+vec2f(curl,ragged)*2.7+t*.47);
    let vapour=(1.-smoothstep(.05,.32,fringe))*(.61*ragged+.39*eddy);
    let thread=noise(along*vec2f(24.,.77)+vec2f(1.84*curl+.39*eddy,ragged));
    let strands=smoothstep(.52,.89,thread)*(1.-smoothstep(.025,.12,ctx.world_pixel_size));

    var air=clamp(f*.81+veil*.15+.17*uv.y+.24*strands,0.,1.);
    var alpha=edge*smoothstep(.11+.32*veil,.69+.25*veil,f)*(1.-veil*.18);
    alpha=mix(alpha,.39*edge,veil*vapour)+.11*strands*edge*(1.-alpha);
    air=mix(air,.94,.51*vapour);
    // Dissolve the falling water in the churn. The reflected stream must
    // not continue beneath the surface as a sharp, inverted fringe.
    alpha*=smoothstep(0.,.34+.22*f,ctx.position.y);
    if ctx.color.b<.5 {
        let d=length((uv-.5)*2.);
        let q=ctx.position.xz;
        let crest=clouds(q*1.67+vec2f(t*.16,-t*.26));
        let lace=noise(q*11.+crest*3.+t*.46);
        let ring=sin(d*39.-t*4.3+crest*11.);
        air=clamp(.36+.56*crest+.37*lace,0.,1.);
        let reach=select(.94,.54,ctx.position.y>4.);
        alpha=(1.-smoothstep(.27,reach,d))*smoothstep(.2,.72,crest+.41*lace+.18*ring+.36-d);
    }
    if ctx.color.b>.5 && ctx.position.y>6. {
        // Separate the two cascades with a turbulent, broken shelf lip.
        let lip=1.-uv.y;
        let spray_edge=1.-smoothstep(.008,.15,lip+.043*curl);
        alpha*=smoothstep(.0,.039,lip)*(1.-spray_edge*(1.-f*ragged));
        air*=1.-.23*spray_edge;
    }
    // Clear strands let the background through the sheet.
    alpha*=mix(.78,1.,smoothstep(.32,.83,air));
    let rim=ctx.color.b*vapour*(.33+.67*strands)*(.4+max(0.,dot(-ctx.view,sun)));
    let base_foam=mix(vec3f(.058,.17,.19),vec3f(.86,.94,.96),air*air);
    o.base_color=vec4f(base_foam+vec3f(.24,.15,.06)*rim,alpha);
    o.roughness=.13+air*.46;
    o.emission=tint.xyz*air*(.38+.82*air);
    return o;
}
fn bark(s:MaterialSurface,ctx:SurfaceContext)->MaterialSurface {
    var o=s;
    let q=ctx.uv;
    let fleck=mix(noise(q*vec2f(114.,97.)),.5,smoothstep(.004,.021,ctx.world_pixel_size));
    let growth=noise(q*vec2f(13.,6.)+.52*fleck);
    let moss=smoothstep(.29,.81,ctx.geometry_normal.y)*smoothstep(.33,.67,growth+.26*fleck);
    let lichen=mix(vec3f(.017,.039,.009),vec3f(.087,.125,.021),fleck);
    let grain=noise(q*vec2f(82.,19.)+.63*fleck);
    let wood=s.base_color.rgb*vec3f(1.11,1.03,.96)*mix(.84,1.16,grain);
    o.base_color=vec4f(mix(wood,lichen,moss),1.);
    o.specular=.29*(1.-moss);
    o.roughness=mix(clamp(s.roughness,.68,.88),.94,moss);
    return o;
}
fn wax(s:MaterialSurface,ctx:SurfaceContext)->MaterialSurface {
    var o=s;
    let q=ctx.uv*vec2f(49.,73.);
    let cell=floor(q);
    let seed=hash2(cell);
    let center=.21+.58*vec2f(hash2(cell+13.4),hash2(cell+39.5));
    let r=length(fract(q)-center);
    let resolved=1.-smoothstep(.001,.005,ctx.world_pixel_size);
    let bead=resolved*(1.-smoothstep(.024,.08+.13*seed,r))*step(.66,seed);
    let pores=mix(.5,noise(ctx.uv*vec2f(176.,138.)),resolved);
    o.normal=relief(ctx,s.normal,.0017*bead+.00014*pores);
    o.roughness=mix(clamp(s.roughness+.044*(pores-.5),.18,.32),.055,bead);
    o.coat_roughness=filter_roughness(mix(.185+.1*pores,.06,bead),.0008*(1.-resolved));
    o.clearcoat=mix(.23+.15*pores,.87,bead);
    return o;
}
fn kelp(s:MaterialSurface,ctx:SurfaceContext)->MaterialSurface {
    var o=s;
    let uv=ctx.uv;
    let vein=exp(-94.*abs(uv.x-.5));
    let folds=sin(48.*uv.x+2.5*noise(uv*vec2f(8.,11.)));
    let freckle=smoothstep(.65,.92,noise(uv*vec2f(23.,145.)));
    let blade=mix(vec3f(.31,.51,.24),vec3f(1.),smoothstep(.03,.79,1.-uv.y));
    o.base_color=vec4f(s.base_color.rgb*ctx.instance.xyz*blade*(.89+.12*folds-.47*freckle+.38*vein),1.);
    o.normal=normalize(s.normal+.14*folds*vec3f(.89,.26,.37));
    let rim=pow(1.-clamp(abs(dot(o.normal,ctx.view)),0.,1.),3.);
    let edge=smoothstep(.33,.5,abs(uv.x-.5));
    o.roughness=mix(s.roughness,.32,.38+.42*edge);
    o.emission+=vec3f(.17,.24,.093)*rim*(.26+.74*edge)*(1.-uv.y);
    return o;
}
fn light(s:MaterialSurface,ctx:SurfaceContext,tint:vec4f)->MaterialSurface {
    var o=s;
    o.emission=ray_color(ctx.uv,tint,ctx.time);
    if tint.w<0. {
        let tint=ctx.instance.xyz;
        let branch=max(ctx.color.b,max(ctx.color.r,ctx.color.g));
        o.base_color=vec4f(mix(s.base_color.rgb,tint*branch,.64),s.base_color.a);
    }
    return o;
}

// Two waterfall spray volumes and fixed integration samples per shaft.
const FALL_COUNT=2;
const AIR_STEPS=36;
const SEA_STEPS=24;
fn mist_bow(ctx:EffectContext,sun:vec3f)->vec3f {
    let angle=-dot(ctx.ray,sun);
    let above=smoothstep(0.,.12,ctx.eye.y);
    if angle<.69 || angle>.82 || above<=0. {return vec3f(0.);}
    var spray=0.;
    for(var i=0;i<FALL_COUNT;i++) {
        let center=select(vec3f(15.9,1.08,-42.),vec3f(-15.9,1.08,-61.),i==1);
        let along=dot(center-ctx.eye,ctx.ray);
        let d=(ctx.eye+ctx.ray*along-center)*vec3f(.29,.41,.29);
        spray+=exp(-dot(d,d))*smoothstep(-3.,3.,along)*smoothstep(-3.,3.,ctx.distance-along);
    }
    let band=(angle-vec3f(.743,.754,.766))/.017;
    return vec3f(.11,.091,.078)*exp(-band*band)*spray*above;
}

fn atmosphere(ctx:EffectContext)->vec3f{
var c=vec3f(0.);
    let ray=ctx.ray;

    c+=mist_bow(ctx,sun);
    // Integrate light through gaps in the canopy. Points along the same
    // sun ray project onto the same opening, including as the camera moves.
    let above=smoothstep(0.,.12,ctx.eye.y);
    if above>0. && ctx.eye.z> -54. {
        let span=min(ctx.distance,30.);
        let phase=pow(max(0.,dot(sun,ray)),3.);
        var beam=0.;
        for(var i=0; i<AIR_STEPS; i++) {
            let p=ctx.eye+ray*(f32(i)+.5)*span/36.;
            let q=p.xz-sun.xz*(p.y/sun.y);
            let canopy=(p-vec3f(.7,3.8,-13.))*vec3f(.24,.32,.19);
            let fall=(p-vec3f(14.,4.,-42.))*vec3f(.19,.22,.16);
            let air=exp(-dot(canopy,canopy))+exp(-dot(fall,fall))*.82;
            let gaps=noise(q*vec2f(1.62,.78)+vec2f(0.,.038*ctx.time));
            let leaves=noise(q*vec2f(4.6,1.75)+.05*ctx.time);
            beam+=smoothstep(.76,.96,gaps+.11*leaves)*air*(.32+.68*leaves);
        }
        c+=vec3f(1.,.71,.39)*beam*span/36.*(.021+.218*phase)*above;
    }
    if ctx.eye.z> -15.{
        let delta=spot-ctx.eye;
        let z=dot(delta,ray);
        let d=length(delta-z*ray);
        let halo=exp(-d*2.3)*1.85+exp(-d*d*135.)*12.;
        c+=vec3f(1.,.72,.32)*halo*smoothstep(-1.,1.,z)*smoothstep(-5.,0.,ctx.distance-z);
    }
    let entry=max(ctx.eye.y,0.)/max(-ray.y,.00001);
    let exit=select(14.,max(-ctx.eye.y,0.)/max(ray.y,.00001),ray.y>0.);
    let span=min(min(ctx.distance,14.),exit)-entry;
    if span>0. && ctx.eye.z> -88. {
        var beam=vec3f(0.);
        let jitter=.5+.19*(hash2(floor(ctx.pixel))-.5);
        for(var i=0; i<SEA_STEPS; i++) {
            let s=entry+(f32(i)+jitter)*span/24.;
            let p=ctx.eye+s*ray;
            let uv=p.xz+p.y*vec2f(.42,.53);
            let ripples=noise(uv*1.51+vec2f(ctx.time*.41,0.));
            let focus=smoothstep(.49,.91,noise(uv*1.04+vec2f(0.,ripples*.31)))*(.46+.84*ripples);
            let scatter=mix(vec3f(.044,.34,.33),vec3f(.37,.51,.36),exp(.85*min(p.y,0.)));
            beam+=scatter*focus*exp(-.084*s+.48*p.y);
        }
        let submerged=smoothstep(0.,1.6,-ctx.eye.y);
        let strength=mix(.24*smoothstep(.017,.26,-ray.y),1.,submerged);
        let caustic=ctx.eye.xz+ctx.eye.y*vec2f(.42,.53);
        let ray_plane=ray.xz+ray.y*vec2f(.42,.53);
        let ray_dir=ray_plane*inverseSqrt(max(1e-8,dot(ray_plane,ray_plane)));
        let shaft=noise(ray_dir*vec2f(19.,27.)+ctx.time*.14+caustic*.37);
        let fan=smoothstep(.43,.78,shaft)*smoothstep(-.42,.49,ray.y);
        c+=beam*span/24.*strength*(.29+.56*fan)*vec3f(.82,.91,1.31);
    }
return c;
}

fn extra_irradiance(p:vec3f)->vec3f {
 let lagoon=smoothstep(9.,24.,-p.z)*exp(-abs(p.y)*.31);
 return vec3f(.018,.29,.27)*lagoon;
}
fn pulse(e:Emitter)->f32 {return 1.+.09*sin(cam.eye.w*1.178+e.color.w);}
fn displace(v:Vertex)->vec3f {
 let t=cam.eye.w;
 var p=v.p;
 if mat.x==11.{
  let curl=sin(v.uv.y*25.-t*8.+v.uv.x*14.+v.color.g*12.);
  if v.color.b<.5 {p.y+=.049*curl+.061*sin(37.*v.uv.x+t*6.);}
  else {p.x+=.078*curl;p.z+=.083*cos(v.uv.x*19.+t*7.+v.uv.y*21.);}
 }
 if mat.x==12.{p.x+=.12*max(p.y,0.)*sin(t*1.65-2.3*p.y);}
 return p;
}
fn finish_surface(input:MaterialSurface,ctx:SurfaceContext)->MaterialSurface {
 var s=input;
 switch u32(mat.x) {
 case 1u:{return rock(s,ctx);}
 case 2u:{return trail(s,ctx);}
 case 3u:{return bed(s,ctx);}
 case 4u:{return bark(s,ctx);}
 case 5u,6u:{return wax(s,ctx);}
 case 7u,8u:{
  let tint=select(vec3f(8.8,2.62,.115),vec3f(.078,5.69,7.82),mat.x==8.);
  return light(s,ctx,vec4f(tint*(1.+.045*sin(cam.eye.w*1.178+ctx.position.z)),0.));
 }
 case 9u,10u:{
  s.roughness=.38;s.specular=.53;s.clearcoat=.23;
  return light(s,ctx,select(vec4f(1.07,.29,.022,-1.),vec4f(.083,.17,.52,-1.),mat.x==10.));
 }
 case 11u:{return flow(s,ctx,vec4f(.72,.85,.92,1.));}
 case 12u:{return kelp(s,ctx);}
 case 13u:{s.emission=vec3f(.011,.001,.024);}
 case 14u:{s.specular=0.;}
 case 15u,16u,17u:{s.specular=.36;}
 case 18u:{s.specular=.43;}
 default:{}
 }
 return s;
}
fn transmission()->vec3f {
 var trans=vec3f(0.);
 switch u32(mat.x){
 case 5u:{trans=.24*vec3f(1.,.54,.08);}
 case 6u:{trans=.11*vec3f(.36,.75,.53);}
 case 15u:{trans=.42*vec3f(1.,.70,.17);}
 case 16u:{trans=.25*vec3f(.51,.81,.29);}
 case 17u:{trans=.25*select(vec3f(.53,.14,.65),vec3f(.25,.55,.14),mat.z>.5);}
 case 18u:{trans=.31*vec3f(.71,.18,.89);}
 default:{}
 }
 return trans;
}
fn ambient_scale(p:vec3f)->f32 {
 let canopy=(1.-smoothstep(10.,20.,-p.z))*(1.-smoothstep(4.,8.,p.y));
 return 1.-.61*canopy;
}
fn finish_light(input:vec3f,s:MaterialSurface,p:vec3f,view:vec3f,rough:f32)->vec3f {
 var rgb=input;
 let n=s.normal;
 if mat.x==1. {
   let env=reflect(-view,n);
   rgb+=mix(vec3f(.002,.012,.013),vec3f(.035,.05,.069),smoothstep(-.45,.8,env.y))*(1.-smoothstep(.15,.49,rough))*s.occlusion;
 }
 if p.y<0. {
  let depth=max(0.,-p.y);
  rgb*=mix(vec3f(1.),vec3f(.47,.88,.81),saturate(depth*.4));
  if mat.x==9.||mat.x==10.{
   rgb+=s.emission*vec3f(1.45,.15,1.3);
  }
 }
 if mat.x==2.{rgb*=.9;}
 return rgb;
}
fn mirrored_surface()->bool {return mat.x==2.;}
fn swell_at(x:vec2f)->f32 {return smoothstep(62.,110.,-x.y);}
fn local_wave(x:vec2f,t:f32)->vec3f {
 let local=1.-smoothstep(2.,6.,distance(x,vec2f(8.,-45.)));
 return local*vec3f(.029*sin(dot(x,vec2f(3.8,3.1))+t*5.2),.04*cos(3.*x.y+t*4.),.034*sin(6.*x.x+t*5.));
}
fn churn_at(x:vec2f)->f32 {return min(distance(x,vec2f(15.9,-42.)),distance(x,vec2f(-15.9,-61.)));}
fn sprite_color(v:Particle)->vec4f{
 let r=length(v.uv);let x=v.uv.x;let y=v.uv.y;
 var a=v.color.a;var c=v.color.rgb;
 switch v.kind{
 case 0u:{
  let u=abs(x)*1.12;
  let edge=.12-1.59*u+1.66*u*u-.26*pow(u,8.);
  let wing=min(y-edge,edge+(.31+.26*u)*(1.-u)-y);
  let body=.10-length(vec2f(u,(y-.23)*.33));
  a*=smoothstep(-.05,.05,max(body,wing));
  c=vec3f(.022,.029,.043)+vec3f(1.,.66,.31)*max(0.,1.-18.*abs(y-edge));
 }
 case 1u:{a*=exp(-21.*r*r)+.18*exp(-4.6*r*r);}
 case 2u:{let h=v.uv+vec2f(.38,.54);a*=exp(-190.*(r-.81)*(r-.81))*(.12+.43*pow(abs(y),4.))+exp(-42.*dot(h,h))+.016;}
 case 4u:{
  let body=length(vec2f((x-.11)*1.51,y*2.55));
  let tail=abs(y+.12*sin(cam.eye.w*14.))-.86*max(0.,-x-.39);
  a*=max(1.-smoothstep(.81,1.,body),(1.-smoothstep(-.05,.05,tail))*step(x,-.39));
  c*=.24+.66*exp(-31.*(y+.07)*(y+.07));
 }
 default:{a*=pow(max(0.,1.-r*r),2.)*(.34+.63*noise(v.uv*5.)+.28*noise(v.uv*16.));}
 }
 return vec4f(c,a*saturate((1.-r)*12.));
}
