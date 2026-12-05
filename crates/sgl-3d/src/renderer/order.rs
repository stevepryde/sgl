//! The order of a frame's views (the architecture's Frame, "Render
//! textures"): which of the listed views the frame renders, a view that
//! draws a render texture only where another rendered view shows it, and
//! in which order, each such producer before the views that sample its
//! picture.
use super::reflected::Shown;
use super::view::{ViewFrame, ViewOutput};
use crate::Scene;
use crate::content::identity::RenderTextureId;
use crate::scene::named_surfaces::Gathered;
use crate::scene::render_textures::Screen;
use crate::view::culling::Frustum;
use glam::Mat4;

/// What ordering a frame's views gathers and works in, kept from frame to
/// frame so that a frame whose views draw render textures allocates
/// nothing once each list has grown (AR-14).
#[derive(Default)]
pub(super) struct Scratch {
    /// Each view's render texture, if it draws one.
    targets: Vec<Option<RenderTextureId>>,
    /// The scene's screens.
    screens: Gathered<RenderTextureId>,
    /// For each view, the views it samples: as many lists as the most
    /// views a frame has had, of which a frame uses its own.
    samples: Vec<Vec<usize>>,
    /// The render textures one view samples.
    sampled: Vec<RenderTextureId>,
    /// Which views render whatever samples them.
    always: Vec<bool>,
    work: Work,
    /// The frame's order.
    order: Vec<usize>,
}

/// The lists `order` works in.
#[derive(Default)]
struct Work {
    rendered: Vec<bool>,
    /// Whether view `from` samples view `to`, at `from * count + to`.
    reaches: Vec<bool>,
    remaining: Vec<usize>,
}

/// The views of `views` the frame of `scene` renders, as indices in render
/// order, gathered in `scratch`; none for a frame none of whose views draws
/// a render texture, which renders them all as listed.
///
/// # Panics
///
/// For a view that draws a render texture the scene does not hold or one
/// of another size or format than its own, and for two views that draw one
/// render texture.
pub(super) fn of<'a>(
    scene: &Scene,
    views: &[ViewFrame<'_>],
    reflections: &[Vec<Shown>],
    scratch: &'a mut Scratch,
) -> Option<&'a [usize]> {
    if views
        .iter()
        .all(|frame| matches!(frame.output, ViewOutput::Texture(_)))
    {
        return None;
    }
    let Scratch {
        targets,
        screens,
        samples,
        sampled,
        always,
        work,
        order: ordered,
    } = scratch;
    targets.clear();
    targets.extend(views.iter().map(|frame| match frame.output {
        ViewOutput::Texture(_) => None,
        ViewOutput::RenderTexture(id) => Some(id),
    }));
    for (index, (frame, target)) in views.iter().zip(targets.iter()).enumerate() {
        let Some(id) = *target else { continue };
        let held = scene
            .render_textures
            .get(id)
            .expect("a view draws a render texture of the frame's scene");
        assert!(
            frame.view.sizes.output == held.description.size
                && frame.view.output_format == held.description.format(),
            "a view that draws a render texture has its size and format (`RenderTexture::format`, `View::new`, `View::resize`)"
        );
        assert!(
            !targets[..index].contains(target),
            "one view draws a render texture in a frame"
        );
    }
    scene.screens(screens);
    // For each view, the listed views whose render textures it samples.
    if samples.len() < views.len() {
        samples.resize_with(views.len(), Vec::new);
    }
    let samples = &mut samples[..views.len()];
    for ((frame, reflections), samples) in views.iter().zip(reflections).zip(samples.iter_mut()) {
        sample(frame, &screens.surfaces, reflections, sampled);
        samples.clear();
        samples.extend(
            (0..views.len())
                .filter(|&producer| targets[producer].is_some_and(|id| sampled.contains(&id))),
        );
    }
    always.clear();
    always.extend(
        targets
            .iter()
            .enumerate()
            .map(|(index, target)| index == 0 || target.is_none()),
    );
    order(always, samples, work, ordered);
    Some(ordered)
}

/// The render textures a surface of `screens` samples within `frame`'s
/// view, into `sampled`: in its visibility mask and its frustum, which is
/// widened by a render pixel on each side, more than antialiasing's jitter
/// moves it, or in the frustum of one of its reflected views
/// (`reflections`: the planar reflectors it shows), which render within
/// its frame and show the screen in a mirror.
fn sample(
    frame: &ViewFrame<'_>,
    screens: &[Screen],
    reflections: &[Shown],
    sampled: &mut Vec<RenderTextureId>,
) {
    let camera = &frame.input.camera;
    let widen = crate::view::culling::widening(frame.view.sizes.render);
    let widened = Mat4::from_scale(widen.extend(1.)) * camera.projection;
    sampled.clear();
    for screen in screens {
        let reaches = |view: Mat4, projection: Mat4| {
            Frustum::new(view, projection, screen.pose, [0.; 2]).reaches(screen.bounds)
        };
        if screen.enabled(frame.input.visibility_mask)
            && !sampled.contains(&screen.name)
            && (reaches(camera.view, widened)
                || reflections
                    .iter()
                    .any(|shown| reaches(shown.input.camera.view, shown.raster_projection())))
        {
            sampled.push(screen.name);
        }
    }
}

/// The views a frame renders, in render order, into `ordered`. View `v`
/// renders whatever samples it where `always[v]`; any other is a producer,
/// and renders where a rendered view other than itself samples it
/// (`samples[v]` lists the views `v` samples). Each step takes the first
/// listed view all of whose producers still to render sample it in turn,
/// directly or through other views: one that waits on no one, or one of a
/// loop of views that feed each other, once everything the loop samples
/// from outside has rendered. So only a view inside a loop ever samples a
/// picture of the frame before.
fn order(always: &[bool], samples: &[Vec<usize>], work: &mut Work, ordered: &mut Vec<usize>) {
    let count = always.len();
    let Work {
        rendered,
        reaches,
        remaining,
    } = work;
    rendered.clear();
    rendered.extend_from_slice(always);
    loop {
        let more = (0..count).find(|&producer| {
            !rendered[producer]
                && (0..count).any(|consumer| {
                    consumer != producer
                        && rendered[consumer]
                        && samples[consumer].contains(&producer)
                })
        });
        match more {
            Some(producer) => rendered[producer] = true,
            None => break,
        }
    }
    // Whether view `a` samples view `b`, directly or through other views.
    reaches.clear();
    reaches.resize(count * count, false);
    for (consumer, producers) in samples.iter().enumerate() {
        for &producer in producers {
            reaches[consumer * count + producer] = true;
        }
    }
    for through in 0..count {
        for from in 0..count {
            for to in 0..count {
                reaches[from * count + to] |=
                    reaches[from * count + through] && reaches[through * count + to];
            }
        }
    }
    remaining.clear();
    remaining.extend((0..count).filter(|&view| rendered[view]));
    ordered.clear();
    while !remaining.is_empty() {
        let next = remaining.iter().position(|&view| {
            samples[view].iter().all(|&producer| {
                producer == view
                    || !remaining.contains(&producer)
                    || reaches[producer * count + view]
            })
        });
        // A view of a loop nothing still to render feeds from outside
        // always qualifies.
        ordered.push(remaining.remove(next.expect("a view waits on no view outside its loop")));
    }
}

#[cfg(test)]
mod tests {
    /// The order of views `always` renders and `samples` samples.
    fn order(always: &[bool], samples: &[Vec<usize>]) -> Vec<usize> {
        let mut ordered = Vec::new();
        super::order(always, samples, &mut super::Work::default(), &mut ordered);
        ordered
    }

    /// A main view (0) shows a monitor fed by view 1: the producer renders
    /// first though it is listed second.
    #[test]
    fn a_producer_renders_before_the_view_that_shows_it() {
        assert_eq!(order(&[true, false], &[vec![1], vec![]]), [1, 0]);
    }

    /// Nothing rendered samples view 1, so it is left out; view 2, a
    /// producer view 0 samples, is not.
    #[test]
    fn a_producer_nothing_rendered_samples_is_left_out() {
        assert_eq!(
            order(&[true, false, false], &[vec![2], vec![], vec![]]),
            [2, 0]
        );
    }

    /// View 1 samples only itself: no other view shows it.
    #[test]
    fn a_producer_only_it_samples_is_left_out() {
        assert_eq!(order(&[true, false], &[vec![], vec![1]]), [0]);
    }

    /// View 0 shows view 1, which shows view 2, which nothing else shows:
    /// the chain renders deepest first.
    #[test]
    fn a_chain_renders_deepest_first() {
        assert_eq!(
            order(&[true, false, false], &[vec![1], vec![2], vec![]]),
            [2, 1, 0]
        );
    }

    /// Views 1 and 2 show each other and view 0, listed first, shows
    /// both: the loop renders in listed order, and the view outside it
    /// after both, so it samples this frame's picture of each.
    #[test]
    fn a_loop_renders_in_listed_order_before_the_views_that_show_it() {
        assert_eq!(
            order(&[true, false, false], &[vec![1, 2], vec![2], vec![1]]),
            [1, 2, 0]
        );
    }

    /// As above, but view 0 shows view 1 alone: it waits for view 1 only.
    #[test]
    fn a_view_waits_only_for_the_producers_it_samples() {
        assert_eq!(
            order(&[true, false, false], &[vec![1], vec![2], vec![1]]),
            [1, 0, 2]
        );
    }

    /// The loop of views 1 and 2 samples view 3 from outside: view 3
    /// renders before the loop's view that samples it, and the loop's other
    /// view, which waits only on its loop, need not wait for it.
    #[test]
    fn a_loop_follows_what_it_samples_from_outside() {
        assert_eq!(
            order(
                &[true, false, false, false],
                &[vec![1], vec![2, 3], vec![1], vec![]]
            ),
            [2, 3, 1, 0]
        );
    }

    /// A view that samples its own picture among others waits for the
    /// others only.
    #[test]
    fn a_view_that_samples_itself_waits_for_no_one() {
        assert_eq!(order(&[true, false], &[vec![1], vec![1]]), [1, 0]);
    }

    /// Two consumers of one producer: it renders once, before both.
    #[test]
    fn two_consumers_follow_one_producer() {
        assert_eq!(
            order(&[true, true, false], &[vec![2], vec![2], vec![]]),
            [2, 0, 1]
        );
    }

    /// Without samples the views render as listed.
    #[test]
    fn views_that_sample_nothing_render_as_listed() {
        assert_eq!(
            order(&[true, true, true], &[vec![], vec![], vec![]]),
            [0, 1, 2]
        );
    }

    /// The lists `order` works in are kept from frame to frame (AR-14): a
    /// frame orders its views as fresh lists would, whatever frames of
    /// other views came before. A loop's views reach each other; were that
    /// kept, a later producer would seem to wait on its consumer.
    #[test]
    fn kept_lists_order_as_fresh_ones() {
        let frames: [(&[bool], &[Vec<usize>]); 4] = [
            (&[true, false, false], &[vec![1], vec![2], vec![1]]),
            (&[true, false], &[vec![1], vec![]]),
            (&[true], &[vec![]]),
            (&[true, false, true], &[vec![1], vec![], vec![1]]),
        ];
        let (mut work, mut ordered) = (super::Work::default(), Vec::new());
        for (always, samples) in frames {
            super::order(always, samples, &mut work, &mut ordered);
            assert_eq!(ordered, order(always, samples), "{samples:?}");
        }
    }
}
