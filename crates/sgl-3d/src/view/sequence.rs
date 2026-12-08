//! The low-discrepancy sequence the stages that draw a sample a frame
//! share: its point for a frame is the same at every pixel, so it is
//! computed once on the CPU and each pixel offsets it on the GPU (traced
//! shadows, world-space reflections).

/// The permuted 2D Sobol (0, 2)-sequence's point for `seed`: the radical
/// inverse in x and the second Sobol dimension's direction numbers in y,
/// over an index whose low two bits rotate every four frames, so both
/// stride-1 frames and a period-4 block turn stratify the unit square.
pub(crate) fn sobol2(seed: u32) -> [u32; 2] {
    let pt = (seed & !3) | (seed.wrapping_add(seed >> 2) & 3);
    let x = pt.reverse_bits();
    let mut y = 0u32;
    let mut v = 0x8000_0000u32;
    let mut m = pt;
    while m != 0 {
        if (m & 1) != 0 {
            y ^= v;
        }
        m >>= 1;
        v ^= v >> 1;
    }
    [x, y]
}
