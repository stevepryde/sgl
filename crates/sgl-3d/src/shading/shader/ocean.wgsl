// One instantiation per physical binding. Only the generated accessors
// see it. Both axes wrap, including the neighbour across the tile edge.
fn $FIELD_mix(a:OceanCell,b:OceanCell,t:f32) -> OceanCell {
    return OceanCell(mix(a.displacement,b.displacement,t),mix(a.gradient,b.gradient,t));
}

fn $FIELD_bilinear(start:u32, cell:vec2u, t:vec2f) -> OceanCell {
    let next = (cell+1u) % $SIDEu;
    let top = start+cell.y*$SIDEu;
    let bottom = start+next.y*$SIDEu;
    return $FIELD_mix(
        $FIELD_mix($FIELD.cells[top+cell.x],$FIELD.cells[top+next.x],t.x),
        $FIELD_mix($FIELD.cells[bottom+cell.x],$FIELD.cells[bottom+next.x],t.x),t.y);
}

fn $FIELD_sample(p:vec3f, spacing:f32) -> OceanSample {
    let up = vec3f(0.,1.,0.);
    if arrayLength(&$FIELD.cells) == 1u {
        return OceanSample(vec3f(),up,vec2f(),0.,0.);
    }
    let tile = $FIELD.header.tile;
    let eye = $FIELD.header.eye;
    let options = $FIELD.header.options;
    // Project the transverse pixel interval onto the rest plane by
    // dividing by |ray.y|. A horizontal ray has no finite footprint.
    var pixel = eye.w;
    if options.z != 0u {
        let ray = p-eye.xyz;
        pixel = select(tile.z, dot(ray,ray)*eye.w/max(abs(ray.y),1e-10),ray.y!=0.);
    }
    let interval = max(pixel,spacing);
    var period = tile.z;
    var displacement = vec4f();
    var gradient = vec4f();
    // Finest supported quality, stop at Nyquist even if count is corrupt.
    for (var band=0u; band<$BANDSu; band++) {
        let wavelength = period / $RADIUS.;
        if band >= options.x || 2.*interval >= wavelength {
            break;
        }
        let weight = 1.-smoothstep(0.25,0.5,interval/wavelength);
        let at = fract((p.xz+tile.xy)/period)*$SIDE.;
        let cell = vec2u(at) % $SIDEu;
        let value = $FIELD_bilinear(band*($SIDEu*$SIDEu),cell,fract(at));
        displacement += weight*value.displacement;
        gradient += weight*value.gradient;
        period /= $RATIO.;
    }
    // Wicked Engine 4323a33 shaders/oceanUpdateGradientFoldingCS.hlsl
    // (MIT, ../../LICENSE-wicked.txt), using summed analytic derivatives.
    let tx = vec3f(1.+gradient.y,displacement.w,gradient.z);
    let tz = vec3f(gradient.z,gradient.x,1.+gradient.w);
    let area = cross(tz,tx);
    let fold = max(1.-area.y,0.);
    var normal = up;
    if area.y > 0. && dot(area,area) > 1e-12 {
        normal = normalize(area);
    }
    var foam = 0.;
    if options.y != 0u {
        foam = smoothstep(0.5,1.,fold);
    }
    let offset = displacement.xyz * min(1.,tile.w/max(length(displacement.xyz),1e-10));
    return OceanSample(offset,normal,vec2f(displacement.w,gradient.x),fold,foam);
}
