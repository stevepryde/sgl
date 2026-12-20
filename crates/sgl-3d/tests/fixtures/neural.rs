//! Sparse two-expert SGLM v1 example shared by CPU and allocator tests.
use serde_json::{Value, json};

pub fn header() -> Value {
    json!({
        "x":38, "y":19, "z":1, "rate":60, "carry":0.5, "goal":true, "experts":2,
        "joint_names":["hip","knee"], "effector_names":["foot"], "skill_names":["walk"],
        "actions":["stride"], "commands":{"stride":["walk",5]},
        "layout":{
            "future_frames":[4,8,12], "trajectory":["dx","dy","dz","fx","fz"],
            "effectors":["px","py","pz","vx","vy","vz"], "hip":["vx","vy","vz"],
            "tags":1, "anchor":["active","dx","dy","dz","fx","fz"], "action_tags":1,
            "clock":["side","u","sin","cos","sin2","cos2"]
        },
        "networks":{
            "gate":[[1,2,4]], "decoder":[[2,2,39],[2,20,2]],
            "stepper":[[1,39,53]], "projector":[[1,39,38]]
        }
    })
}

pub fn file(header: &Value) -> Vec<u8> {
    let json = serde_json::to_vec(header).unwrap();
    let mut bytes = b"SGLM\x01\x00\x00\x00".to_vec();
    bytes.extend((json.len() as u32).to_le_bytes());
    bytes.extend(json);
    let mut xm = [0f32; 38];
    xm[0] = 10.;
    xm[18] = 1.;
    xm[21..26].copy_from_slice(&[3., -1., 4., 1., 0.75]);
    let mut xs = [1f32; 38];
    xs[0] = 2.;
    xs[24] = 0.5;
    let mut ym = [0f32; 19];
    ym[..12].copy_from_slice(&[0., 2., 0., -3., 4., 0., 2., 0., 0., 1., 0., 3.]);
    ym[12..].copy_from_slice(&[10., 0., 3., 1., 2., 3., 0.5]);
    let mut ys = [1f32; 19];
    ys[12] = 2.;
    for block in [&xm[..], &xs, &ym, &ys, &[1.], &[2.]] {
        bytes.extend(block.iter().copied().flat_map(f32::to_le_bytes));
    }
    // Binary16 words. All weights precede all biases in each layer.
    const ONE: u16 = 0x3c00;
    const NEG: u16 = 0xbc00;
    const TWO: u16 = 0x4000;
    let mut gate = [0u16; 10];
    gate[4..].copy_from_slice(&[ONE, ONE, 0x4600, ONE, 0x5640, 0x5640]); // 1,1,6,1; 100,100
    let mut hidden = [0u16; 160];
    hidden[38] = 0xc000; // -2 z
    hidden[39] = ONE; // x0
    hidden[116] = ONE; // z
    hidden[117] = ONE; // x0
    let mut output = [0u16; 120];
    for k in 0..2 {
        output[k * 40 + 24] = [ONE, TWO][k];
        output[k * 40 + 27] = ONE;
        output[80 + k * 20 + 12] = [ONE, NEG][k];
        output[80 + k * 20 + 19] = NEG;
    }
    let mut stepper = [0u16; 39 * 54];
    stepper[39] = ONE; // next skill
    let mut projector = [0u16; 39 * 39];
    projector[0] = ONE;
    projector[38 * 38] = 0x3800; // 0.5 x0
    for layer in [&gate[..], &hidden, &output, &stepper, &projector] {
        bytes.extend(layer.iter().copied().flat_map(u16::to_le_bytes));
    }
    bytes
}
