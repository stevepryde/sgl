// Exact squared Euclidean distance, separable lower envelope as in
// Felzenszwalb & Huttenlocher (2012), doi:10.4086/toc.2012.v008a019.
// One lane owns a line. X holds squared horizontal cost. YZ hold a
// parabola's row and first winning integer. No inter-lane atomics.
@group(0) @binding(1) var<storage,read_write> shore_lines:array<vec4i>;
@group(0) @binding(2) var shore_metres:texture_storage_2d<r32float,write>;
// Mask installation limits the side to WebGPU's baseline dimension.
// Each scan visits one line. Each envelope step pushes or pops a row,
// at most once each. Invalid dimensions leave the texture dry of waves.
const SHORE_SIDE=8192u;
const ENVELOPE_STEPS=2u*SHORE_SIDE;

@compute @workgroup_size(64)
fn shore_rows(@builtin(global_invocation_id) gid:vec3u) {
    let n=step_data.side;
    if gid.x>=n || n>SHORE_SIDE {return;}
    let base=gid.x*n;
    var distance=i32(n);
    for(var x=0u;x<SHORE_SIDE;x++){
        if x>=n {break;}
        distance=select(distance+1,0,closed(vec2u(x,gid.x)));
        shore_lines[base+x].x=distance;
    }
    distance=i32(n);
    for(var k=0u;k<SHORE_SIDE;k++){
        if k>=n {break;}
        let i=base+n-1u-k;
        distance=min(distance+1,shore_lines[i].x);
        shore_lines[i].x=distance*distance;
    }
}

@compute @workgroup_size(64)
fn shore_columns(@builtin(global_invocation_id) gid:vec3u) {
    let n=step_data.side;
    let x=gid.x;
    if x>=n || n>SHORE_SIDE {return;}
    var count=0u;
    var row=0u;
    for(var step_index=0u;step_index<ENVELOPE_STEPS;step_index++){
        if row>=n {break;}
        let cost=shore_lines[row*n+x].x;
        if cost>=i32(n*n) {
            row++;
            continue;
        }
        var first=0;
        if count>0u {
            let last=shore_lines[(count-1u)*n+x];
            let other=shore_lines[u32(last.y)*n+x].x;
            let y=i32(row);
            // First integer no worse than the previous parabola.
            let delta=cost+y*y-other-last.y*last.y;
            let divisor=2*(y-last.y);
            first=(max(0,delta)+divisor-1)/divisor;
            if first<=last.z {
                count--;
                continue;
            }
        }
        shore_lines[count*n+x].y=i32(row);
        shore_lines[count*n+x].z=first;
        count++;
        row++;
    }
    // Evaluate backwards. Each step emits one cell or discards one
    // parabola. Empty columns use the diagonal as a finite no-shore value.
    var remaining=n;
    for(var step_index=0u;step_index<ENVELOPE_STEPS;step_index++){
        if remaining==0u {break;}
        let y=i32(remaining-1u);
        var squared=i32(2u*n*n);
        if count>0u {
            let last=shore_lines[(count-1u)*n+x];
            if y<last.z {
                count--;
                continue;
            }
            let dy=y-last.y;
            squared=shore_lines[u32(last.y)*n+x].x+dy*dy;
        }
        textureStore(shore_metres,vec2i(i32(x),y),vec4f(sqrt(f32(squared))*step_data.spacing));
        remaining--;
    }
}
