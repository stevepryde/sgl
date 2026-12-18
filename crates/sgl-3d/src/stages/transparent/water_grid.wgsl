// Match material_vertex at all three vertices, including the spectrum's
// footprint at rest. The top is a height field, with no horizontal chop.
@group(0) @binding(14) var<storage,read> basin_sea:OceanSurface;
@group(0) @binding(15) var basin_shore:texture_2d<f32>;

fn wave_vertex(cell:vec2f)->vec4f {
    var sea=vec4f(0.);
    if (basin.flags&4u)!=0u {
        let xz=basin.grid_origin+(cell+.5)*basin.spacing;
        let sample=basin_sea_sample(vec3f(xz.x,basin.high.y,xz.y),basin.spacing);
        sea=vec4f(sample.displacement.y,-sample.slope,sample.foam);
    }
    if basin.side==0u {return sea;}
    let sides=vec4f(cell+.5,f32(basin.side)-.5-cell).xzyw;
    let open=select(vec4f(3.),sides,(vec4u(basin.flags)&vec4u(16u,32u,64u,128u))!=vec4u(0u));
    let edge=min(min(open.x,open.y),min(open.z,open.w));
    if edge<=.5 {return sea;}
    let p=vec2u(clamp(cell,vec2f(0.),vec2f(f32(basin.side-1u))));
    let local=waves[p.x+basin.side*p.y];
    var shore=-1.;
    if (basin.flags&8u)!=0u {
        shore=textureLoad(basin_shore,p,0).x;
    }
    return sgl_water_wave(local,sea,edge,shore,basin.spacing);
}

fn grid_cell(xz:vec2f)->vec2f {
    return (xz-basin.grid_origin)/basin.spacing-.5;
}

struct Wave {
    height:f32,
    normal:vec3f,
    foam:f32,
}
fn vertex_normal(wave:vec4f)->vec3f {
    return normalize(vec3f(wave.y,1.,wave.z));
}
fn wave_at(world:vec3f)->Wave {
    if basin.spacing==0. {return Wave(0.,vec3f(0.,1.,0.),0.);}
    let cell=grid_cell(world.xz);
    let first=floor(cell);
    let f=cell-first;
    let upper=f.x+f.y>1.;
    let a=wave_vertex(select(first,first+1.,upper));
    let b=wave_vertex(first+vec2f(1.,0.));
    let c=wave_vertex(first+vec2f(0.,1.));
    let weights=select(vec3f(1.-f.x-f.y,f),vec3f(f.x+f.y-1.,1.-f.yx),upper);
    let values=a.xw*weights.x+b.xw*weights.y+c.xw*weights.z;
    // material_shaded_vertex normalizes before raster interpolation.
    let normal=vertex_normal(a)*weights.x+vertex_normal(b)*weights.y+vertex_normal(c)*weights.z;
    return Wave(values.x,normalize(normal),values.y);
}
