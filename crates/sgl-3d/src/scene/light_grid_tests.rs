// A reversed copy order can smear a light across a stripe boundary, and
// an uncleared entering slice can leave a ghost light after walking back.
// Inspect the actual GPU storage after overlapping moves in both directions.
use super::*;
use crate::test_support;

#[test]
fn scrolling_keeps_only_lights_in_the_world_overlap() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&device, &queue);
    let mut grid = LightGrid {
        origin: Vec3::ZERO,
        cell_size: Vec3::ONE,
        cells: [40, 3, 4],
        step: 0.,
    };
    scene.set_light_grid(&device, &queue, Some(grid)).unwrap();
    let lights = [LightCell {
        irradiance: [2., 0., 0.],
        sky_visibility: 0.,
    }; 2];
    for x in [0., 17.] {
        let region = PreparedLightRegion::new(Vec3::new(x, 1., 2.), [2, 1, 1], &lights).unwrap();
        scene.write_light_cells(&queue, &region).unwrap();
    }
    grid.origin = Vec3::new(3., -1., 1.);
    scene.set_light_grid(&device, &queue, Some(grid)).unwrap();
    scene.move_origin(&device, &queue, Vec3::X * 16.).unwrap();
    grid.origin = -Vec3::X * 16.;
    scene.set_light_grid(&device, &queue, Some(grid)).unwrap();
    let bytes = test_support::read(&device, &queue, scene.light_grid.view().texture(), 8);
    let lit: Vec<_> = bytes
        .chunks_exact(8)
        .enumerate()
        .filter_map(|(i, cell)| {
            cell.iter()
                .any(|&byte| byte != 0)
                .then_some((i % 40, i / 40 % 3, i / 120))
        })
        .collect();
    assert_eq!(lit, [(17, 1, 2), (18, 1, 2)]);
}
