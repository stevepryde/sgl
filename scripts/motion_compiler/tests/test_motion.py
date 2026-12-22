import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import physics
import sgmm
import train_transitions as trainer
from sources import Take, bvh, exp, inv, local, log, yaw
from synthesis import Posture, cadence, curve, match_transition, transition


def skating(rig):
    n = 121
    root = np.zeros((n, 4))
    root[:, 2] = np.linspace(0, 0.1, n)
    hip = np.tile(rig.rest[0], (n, 1))
    rot = np.tile(local(rig.bind, rig.parents), (n, 1, 1, 1))
    # Bent legs with a single left swing. Lower the standing sole by 12 mm.
    swing = np.zeros(n)
    swing[40:81] = np.sin(np.linspace(0, np.pi, 41)) ** 2
    for side, knee in enumerate(rig.knees):
        bend = 0.26 + (0.55 if side == 0 else 0) * swing
        rot[:, knee - 1] = Rotation.from_euler("x", -bend[:, None]).as_matrix() @ rot[:, knee - 1]
        rot[:, knee] = Rotation.from_euler("x", 2 * bend[:, None]).as_matrix() @ rot[:, knee]
        rot[:, knee + 1] = Rotation.from_euler("x", -bend[:, None]).as_matrix() @ rot[:, knee + 1]
    t = Take(root, hip, rot)
    hip[:, 1] -= physics.sole_points(rig, t)[0, ..., 1].min() + 0.012
    return t


@pytest.mark.parametrize("side", [0, 1])
def test_contact_loss_matches_a_small_sole_displacement(rig, side):
    # Different outsole thicknesses change the lever arms in the training loss.
    if side == 1:
        rig.sole = np.stack([rig.sole, rig.sole + [0., -0.018, 0.01]])
    # Check the offline derivative against a real FK perturbation in a
    # turned, bent pose. Only the first of two samples bears weight.
    take = skating(rig)
    take.root[:, 3] = 1.1
    take.contacts = np.zeros((len(take), 2))
    take.contacts[54, side] = 1
    start = 40
    frames = np.array([[54, 55]])
    v = log(take.rot[frames] @ inv(take.rot[start]))
    truth = np.concatenate([np.zeros((1, 2, 3)), v.reshape(1, 2, -1)], axis=-1)
    chains = list(trainer.support_chains(rig))
    ids = chains[side]
    geometry = list(trainer.support_geometry(rig, take, chains))[side]
    rng = np.random.default_rng(24)
    bend = rng.normal(size=(1, len(rig.names) + 1, 2, 3))
    # Isolate the first coefficient of each active channel.
    basis = np.array([[1., 0.], [0., 1.]])
    q = trainer.contact_loss(geometry, ids, frames, truth, truth, bend, basis)[0]
    direction = rng.normal(size=len(ids))
    weights = np.zeros(4 * len(ids))
    weights[::4] = direction
    predicted = weights @ q[:, :-1] @ weights

    def point(step):
        pose = take.slice([54])
        delta = 0.1 * step * direction[:, None] * bend[0, ids, 0]
        pose.hip += delta[0]
        local_v = v[0, 0].copy()
        local_v[np.array(ids[1:]) - 1] += delta[1:]
        pose.rot[0] = exp(local_v) @ take.rot[start]
        sole = physics.sole_points(rig, pose)[0, side]
        return sole[sole[:, 1].argmin()]

    epsilon = 1e-5
    velocity = (point(epsilon) - point(-epsilon)) / (2 * epsilon)
    assert predicted == pytest.approx(velocity @ velocity / 2, rel=1e-5)


def test_stance_lock_and_swing(rig):
    original = skating(rig)
    cleaned = physics.clean(rig, original)
    before, after = (physics.sole_points(rig, x) for x in (original, cleaned))
    assert before[..., 1].min() < -0.01
    assert after[..., 1].min() > -0.001

    # Measure a fixed ball point in the known stance. Never use the algorithm's mask.
    def drift(points):
        return np.abs(np.diff(points[:35, 0, 1, 2])).mean()

    assert drift(after) < drift(before) * 0.5

    def speed(points):
        return np.linalg.norm(np.diff(points[48:73, 0, 1], axis=0), axis=-1).max()

    assert abs(speed(after) / speed(before) - 1) < 0.05
    assert cleaned.contacts[60, 0] < 0.32 and cleaned.contacts[60, 1] > 0.65
    np.testing.assert_allclose(
        rig.fk(cleaned)[1][:, rig.feet], rig.fk(original)[1][:, rig.feet], atol=1e-6
    )


def test_singular_ik_and_antiparallel_align():
    # Straight chain (0,0,0) -> (0,0,0.5) -> (0,0,1.0) targeting (0,0,0.75) with parallel pole.
    a = np.array([[0.0, 0.0, 0.0]])
    b = np.array([[0.0, 0.0, 0.5]])
    c = np.array([[0.0, 0.0, 1.0]])
    target = np.array([[0.0, 0.0, 0.75]])
    pole = np.array([[0.0, 0.0, 1.0]])
    u, v = physics.solve_leg(a, b, c, target, pole)
    new_b = a + (u @ (b - a)[..., None])[..., 0]
    new_c = new_b + (v @ (c - b)[..., None])[..., 0]
    np.testing.assert_allclose(new_c, target, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(new_b - a, axis=-1), 0.5, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(new_c - new_b, axis=-1), 0.5, atol=1e-6)

    # 180-degree antiparallel align must flip the vector instead of returning identity.
    r180 = physics.align(np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 0.0, -1.0]]))[0]
    np.testing.assert_allclose(r180 @ np.array([0.0, 0.0, 1.0]), [0.0, 0.0, -1.0], atol=1e-6)
    assert np.isclose(np.linalg.det(r180), 1.0, atol=1e-6)


def test_airborne_flight_preservation_and_ballistic_arc(rig):
    base = skating(rig)
    # Fully airborne take keeps contacts=None through clean() and SGMT serialization.
    full_air = Take(base.root[:20].copy(), base.hip[:20].copy(), base.rot[:20].copy(), None)
    cleaned_air = physics.clean(rig, full_air, preserve_flight=True)
    assert cleaned_air.contacts is None
    blob = sgmm.action(cleaned_air)
    # First frame contact flag byte (header 16B + 7 floats 28B = offset 44) must be 0.
    assert blob[44] == 0

    # Mixed grounded/airborne take preserves absent contacts on flight span and forms ballistic arc.
    mixed = Take(base.root[:40].copy(), base.hip[:40].copy(), base.rot[:40].copy(), None)
    cleaned_mixed = physics.clean(rig, mixed, airborne=[(10, 26)], ballistic=True)
    assert np.isnan(cleaned_mixed.contacts[10:26]).all()
    assert np.isfinite(cleaned_mixed.contacts[:10]).all()
    assert np.isfinite(cleaned_mixed.contacts[26:]).all()
    # Second finite difference of hip Y on interior flight frames matches -g / HZ^2.
    y = cleaned_mixed.root[9:27, 1] + cleaned_mixed.hip[9:27, 1]
    accel = np.diff(y, n=2) * (60.0**2)
    np.testing.assert_allclose(accel, -9.81, atol=1e-4)
    sgmt = sgmm.action(cleaned_mixed)
    offset = 16
    flags = []
    for _ in range(40):
        flag = sgmt[offset + 28]
        flags.append(flag)
        offset += 29 + (8 if flag else 0) + 16 * len(rig.names)
    assert offset == len(sgmt)
    assert all(f == 1 for f in flags[:10])
    assert all(f == 0 for f in flags[10:26])
    assert all(f == 1 for f in flags[26:])


def test_mirror_chirality_and_empty_take_rejection(rig):
    base = curve(skating(rig), 30)
    mirrored = rig.mirror(base)
    np.testing.assert_allclose(mirrored.root[:, 0], -base.root[:, 0], atol=1e-6)
    np.testing.assert_allclose(mirrored.root[:, 3], -base.root[:, 3], atol=1e-6)
    dets = np.linalg.det(mirrored.rot)
    np.testing.assert_allclose(dets, 1.0, atol=1e-6)
    with pytest.raises(ValueError):
        sgmm.encode(rig, [])
    short = base.slice(slice(0, 1))
    with pytest.raises(ValueError):
        sgmm.action(short)


def test_despike_repairs_only_single_tick():
    keys = yaw([0.0, 0.0, 0.6, 0.0, 0.0, 0.45, 0.46, 0.47])[:, None]
    repaired = physics.despike(keys)
    np.testing.assert_allclose(repaired[2, 0], np.eye(3), atol=1e-10)
    np.testing.assert_allclose(repaired[4:], keys[4:])


def test_cycle_retiming_and_posture(rig):
    base = skating(rig)
    fast = cadence(base, speed=2, cycles=2)
    # Two complete swings in the original time, with no seam pause.
    np.testing.assert_allclose(np.diff(fast.root[:, 2]), 0.2 / 120)
    for peak in (30, 90):
        np.testing.assert_allclose(fast.rot[peak], base.rot[60], atol=1e-8)
    bent = Posture({"J_Bip_C_Chest": [20, 0, 0]}).augment(rig, fast)
    p, _ = rig.fk(fast)
    q, _ = rig.fk(bent)
    assert (q[:, 5, 2] > p[:, 5, 2]).all()
    np.testing.assert_allclose(q[:, rig.feet], p[:, rig.feet])


def test_match_transition_chooses_compatible_phase(rig):
    loop = skating(rig)
    # The outgoing knee is at peak flexion. The incoming loop starts
    # with a straight stance and reaches that pose halfway through.
    outgoing = loop.slice(slice(0, 61))
    merged = match_transition(outgoing, loop, cycle_b=120)
    flexion = log(merged.rot[:, rig.knees[0]])[:, 0]
    assert flexion.max() > 1.5
    assert flexion[-30:].max() < 0.65


def test_inertial_seam_and_world_fk(rig):
    a = curve(skating(rig), 45)
    b = skating(rig)
    a.rot[:, 0] = yaw(np.arange(len(a)) * 0.004)
    b.root[:, 2] *= 20
    b.rot[:, 0] = yaw(0.4 - np.arange(len(b)) * 0.003)
    merged = transition(a, b)
    i = len(a) - 1
    for values in [merged.root, merged.hip]:
        assert np.linalg.norm(values[i + 1] - 2 * values[i] + values[i - 1]) < 1e-8
    rates = log(merged.rot[1:] @ inv(merged.rot[:-1]))
    np.testing.assert_allclose(rates[i], rates[i - 1], atol=1e-8)
    np.testing.assert_allclose(merged.rot[-1], b.rot[-1], atol=1e-7)
    # Difference independently reconstructed world positions across the seam,
    # both before and after physics cleanup.
    for candidate in (merged, physics.clean(rig, merged)):
        ankle = rig.fk(candidate, world=True)[0][:, rig.feet[0]]
        expected = yaw(-candidate.root[i, 3]) @ (ankle[i + 1] - ankle[i - 1]) * 30
        np.testing.assert_allclose(sgmm.features(rig, candidate)[i, 15:18], expected, atol=1e-6)


def test_style_cut_downsample_and_rest(tmp_path):
    path = tmp_path / "Stride_FW.bvh"
    path.write_text("""HIERARCHY
ROOT Hips
{
OFFSET 0 0 0
CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
}
MOTION
Frames: 6
Frame Time: 0.00833333
0 0 0 0 0 90
0 0 1 0 0 90
0 0 2 0 0 105
0 0 3 0 0 110
0 0 4 0 0 120
0 0 5 0 0 130
""")
    csv = tmp_path / "Frame_Cuts.csv"
    csv.write_text("STYLE_NAME,FW_START,FW_STOP\nNeutral,0,2\nStride,2,6\n")
    hip, rot = bvh(
        {"path": str(tmp_path / "{style}_{}.bvh"), "style": "Stride", "cuts": csv, "t_pose": True},
        "FW",
        ["Hips"],
    )
    np.testing.assert_allclose(hip[:, 2], [0.02, 0.04])
    np.testing.assert_allclose(rot[:, 0], yaw(np.deg2rad([15, 30])), atol=1e-7)


def test_forward_decoder_cannot_represent_sideways_or_reverse_travel():
    from train_actions import forward_only

    root = np.zeros((121, 4))
    root[:, 2] = np.linspace(0, 1, 121)
    root[:, 3] = np.pi / 2  # Walking along world Z now requires local X.
    assert not forward_only(root)
    root[:, 3] = 0
    root[:, 2] = np.linspace(0, -0.1, 121)
    assert not forward_only(root)


def test_details_must_supervise_the_right_action():
    from train_actions import train

    slots = [
        dict(name="speak", frames=2, morphs=[["face", "mouth"]]),
        dict(name="rest", frames=2),
    ]
    with pytest.raises(ValueError, match="speak"):
        train([range(2), range(2)], slots, None, [None, lambda x: x[:, :1]])
