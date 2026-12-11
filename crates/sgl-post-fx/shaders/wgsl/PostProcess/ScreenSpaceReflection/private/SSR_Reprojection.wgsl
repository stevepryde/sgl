// Adapted from DiligentFX SSR_ComputeTemporalAccumulation.fx at
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b. Copyright Diligent Graphics LLC,
// Apache License 2.0 (vendor/DiligentFX/License.txt).
// Camera and motion transport both end in the previous jittered pixel grid.
#include "BasicStructures.fxh"
#include "PostFX_Common.fxh"

// WGSL: one uniform holds the constant buffer's two cameras, so the upstream
// g_CurrCamera and g_PrevCamera read as cbCameraAttribs.g_CurrCamera and
// cbCameraAttribs.g_PrevCamera. PROVENANCE.md DFX-70: with the transform
// from the current camera's clip space to the previous one's
// (FrameCameraAttribs, src/structures.rs).
struct CameraAttribsPair
{
    g_CurrCamera: CameraAttribs,
    g_PrevCamera: CameraAttribs,
    mCurrClipToPrevClip: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> cbCameraAttribs: CameraAttribsPair;
// cbuffer cbScreenSpaceReflectionAttribs, with what the host computed from it (DFX-70, DFX-71).
@group(0) @binding(1) var<uniform> g_SSR: SSRConstants;

fn IsCurrentBackground(Depth: f32) -> bool
{
    return IsBackground(Depth, g_SSR.Attribs.FarPlaneDepth);
}

fn IsPreviousBackground(Depth: f32) -> bool
{
    return IsBackground(Depth, g_SSR.PrevFarPlaneDepth);
}

// PROVENANCE.md DFX-71: the motion vectors' texel with XY in NDC.
fn NdcMotion(Motion: vec4<f32>) -> vec4<f32>
{
    return vec4<f32>(Motion.xy * g_SSR.Attribs.MotionScale, Motion.zw);
}

// Matrices include their frame's jitter. A current depth texel already lies
// on the jittered grid: reproject directly in homogeneous clip space so
// infinite reversed-Z depth 0.0 (directions at infinity) never divides by w=0.
fn PreviousCameraPixel(PixelCenter: vec2<f32>, Depth: f32) -> vec2<f32>
{
    let Texcoord = PixelCenter * cbCameraAttribs.g_CurrCamera.f4ViewportSize.zw;
    let PrevClip = cbCameraAttribs.mCurrClipToPrevClip
        * vec4<f32>(TexUVToNormalizedDeviceXY(Texcoord), DepthToNormalizedDeviceZ(Depth), 1.0);
    // PROVENANCE.md DFX-31: a point on or behind the previous camera's plane
    // was not on its screen. It lies a screen off, where ComputeReprojection
    // rejects it, rather than mirrored onto the screen by dividing by negative w.
    if (!(PrevClip.w > 0.0)) {
        return -cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy;
    }
    return NormalizedDeviceXYToTexUV(PrevClip.xy / PrevClip.w)
        * cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy;
}

// G-buffer motion is unjittered current minus previous NDC. The difference
// between the sampling grids is added exactly once.
fn PreviousMotionPixel(Pixel: vec2<f32>, MotionNDC: vec2<f32>) -> vec2<f32>
{
    let Curr = cbCameraAttribs.g_CurrCamera;
    let Prev = cbCameraAttribs.g_PrevCamera;
    return Pixel - (MotionNDC + Curr.f2Jitter - Prev.f2Jitter) * F3NDC_XYZ_TO_UVD_SCALE.xy * Curr.f4ViewportSize.xy;
}

fn PixelFootprintOverlap(A: vec2<f32>, B: vec2<f32>) -> f32
{
    let Extent = max(vec2<f32>(1.0) - abs(A - B), vec2<f32>(0.0));
    return Extent.x * Extent.y;
}

// Project the same reflected image with and without its estimated physical
// translation; a point behind the camera supplies no visible correspondence.
fn VirtualImageOverlap(ImageWS: vec3<f32>, Translation: vec3<f32>, SampleOffset: vec2<f32>) -> f32
{
    let Prev = cbCameraAttribs.g_PrevCamera;
    let Before = Prev.mViewProj * vec4<f32>(ImageWS, 1.0);
    let After = Before + Prev.mViewProj * vec4<f32>(Translation, 0.0);
    if (!(Before.w > 0.0 && After.w > 0.0)) { return 0.0; }
    let Offset = (After.xy / After.w - Before.xy / Before.w) * F3NDC_XYZ_TO_UVD_SCALE.xy * Prev.f4ViewportSize.xy;
    return PixelFootprintOverlap(SampleOffset, Offset);
}

// Exact algebraic equivalents of exp(-diff) > SSR_DISOCCLUSION_THRESHOLD (0.9)
// and exp(-diff) > SSR_DISOCCLUSION_THRESHOLD / 2.0 (0.45):
// -ln(0.9) = 0.10536051565782628, -ln(0.45) = 0.7985076962177716.
const SSR_DISOCCLUSION_REL_LIMIT = 0.10536051565782628;
const SSR_DISOCCLUSION_HALF_REL_LIMIT = 0.7985076962177716;

fn DepthRelDiff(CurrCameraZ_: f32, PrevCameraZ_: f32) -> f32
{
    let CurrCameraZ = abs(CurrCameraZ_);
    let PrevCameraZ = abs(PrevCameraZ_);
    return abs(CurrCameraZ - PrevCameraZ) / max(max(CurrCameraZ, PrevCameraZ), 1e-6);
}

fn ComputeDisocclusion(CurrCameraZ_: f32, PrevCameraZ_: f32) -> f32
{
    return exp(-DepthRelDiff(CurrCameraZ_, PrevCameraZ_));
}

// Evaluates depth disocclusion against `PrevDepthTex` at `PrevDepthPos`
// (in pixels on the previous frame's jittered depth grid, where texel (ix, iy)
// has center (ix + 0.5, iy + 0.5)). Always evaluates the nearest texel
// (preserving sharp silhouette cliffs and background boundaries) and, when
// all four bilinear taps are continuous non-background surfaces (no depth
// cliff > 2x across one texel), also evaluates the plane-exact bilinear
// device depth (device depth is affine in screen coordinates on any 3D plane
// under perspective projection, in both standard-Z and reversed-Z), taking
// the higher agreement (matches SGL3D D-152).
fn PreviousDepthDisocclusion(PrevDepthTex: texture_depth_2d, PrevDepthPos: vec2<f32>, ExpectedCamZ: f32) -> f32
{
    let Dim = vec2<i32>(textureDimensions(PrevDepthTex));
    let Last = Dim - vec2<i32>(1);
    let Pos = PrevDepthPos - vec2<f32>(0.5);
    let Base = vec2<i32>(floor(Pos));
    let Frac = Pos - floor(Pos);
    let D00 = LoadPreviousDepth(PrevDepthTex, clamp(Base, vec2<i32>(0), Last));
    let D10 = LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(1, 0), vec2<i32>(0), Last));
    let D01 = LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(0, 1), vec2<i32>(0), Last));
    let D11 = LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(1, 1), vec2<i32>(0), Last));
    return PreviousTapsDisocclusion(D00, D10, D01, D11, Frac, ExpectedCamZ);
}

// PreviousDepthDisocclusion of the 2x2 previous depths D00 (its lower
// corner), D10, D01 and D11 about a position `Frac` beyond D00's centre.
fn PreviousTapsDisocclusion(D00: f32, D10: f32, D01: f32, D11: f32, Frac: vec2<f32>, ExpectedCamZ: f32) -> f32
{
    let Prev = cbCameraAttribs.g_PrevCamera;
    let NearX0 = select(D00, D10, Frac.x >= 0.5);
    let NearX1 = select(D01, D11, Frac.x >= 0.5);
    let Nearest = select(NearX0, NearX1, Frac.y >= 0.5);
    var BestDiff = 1e30;
    if (!IsPreviousBackground(Nearest)) {
        BestDiff = DepthRelDiff(ExpectedCamZ, DepthToCameraZ(Nearest, Prev.mProj));
    }
    if (!IsPreviousBackground(D00) && !IsPreviousBackground(D10) && !IsPreviousBackground(D01) && !IsPreviousBackground(D11))
    {
        let Z00 = abs(DepthToCameraZ(D00, Prev.mProj));
        let Z10 = abs(DepthToCameraZ(D10, Prev.mProj));
        let Z01 = abs(DepthToCameraZ(D01, Prev.mProj));
        let Z11 = abs(DepthToCameraZ(D11, Prev.mProj));
        let MinZ = min(min(Z00, Z10), min(Z01, Z11));
        let MaxZ = max(max(Z00, Z10), max(Z01, Z11));
        if (MinZ > 0.0 && MaxZ <= MinZ * 2.0)
        {
            let InterpD = mix(mix(D00, D10, Frac.x), mix(D01, D11, Frac.x), Frac.y);
            let InterpZ = DepthToCameraZ(InterpD, Prev.mProj);
            BestDiff = min(BestDiff, DepthRelDiff(ExpectedCamZ, InterpZ));
        }
    }
    return select(0.0, exp(-BestDiff), BestDiff < 1e29);
}

// Fast exact predicate for PreviousDepthDisocclusion(...) > exp(-MaxRelDiff):
// checks the nearest previous-depth texel first (1 load, 1 DepthToCameraZ,
// 0 exp), loading the other three bilinear corners only when the nearest tap
// fails and plane-exact bilinear depth is needed.
fn PreviousDepthAgrees(PrevDepthTex: texture_depth_2d, PrevDepthPos: vec2<f32>, ExpectedCamZ: f32, MaxRelDiff: f32) -> bool
{
    let Prev = cbCameraAttribs.g_PrevCamera;
    let Dim = vec2<i32>(textureDimensions(PrevDepthTex));
    let Last = Dim - vec2<i32>(1);
    let Pos = PrevDepthPos - vec2<f32>(0.5);
    let Base = vec2<i32>(floor(Pos));
    let Frac = Pos - floor(Pos);
    let NearOffset = vec2<i32>(select(0, 1, Frac.x >= 0.5), select(0, 1, Frac.y >= 0.5));
    let NearDepth = LoadPreviousDepth(PrevDepthTex, clamp(Base + NearOffset, vec2<i32>(0), Last));
    if (!IsPreviousBackground(NearDepth)
        && DepthRelDiff(ExpectedCamZ, DepthToCameraZ(NearDepth, Prev.mProj)) < MaxRelDiff)
    {
        return true;
    }
    if (IsPreviousBackground(NearDepth)) {
        return false;
    }
    let D00 = select(LoadPreviousDepth(PrevDepthTex, clamp(Base, vec2<i32>(0), Last)), NearDepth, all(NearOffset == vec2<i32>(0, 0)));
    let D10 = select(LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(1, 0), vec2<i32>(0), Last)), NearDepth, all(NearOffset == vec2<i32>(1, 0)));
    let D01 = select(LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(0, 1), vec2<i32>(0), Last)), NearDepth, all(NearOffset == vec2<i32>(0, 1)));
    let D11 = select(LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(1, 1), vec2<i32>(0), Last)), NearDepth, all(NearOffset == vec2<i32>(1, 1)));
    if (!IsPreviousBackground(D00) && !IsPreviousBackground(D10) && !IsPreviousBackground(D01) && !IsPreviousBackground(D11))
    {
        let Z00 = abs(DepthToCameraZ(D00, Prev.mProj));
        let Z10 = abs(DepthToCameraZ(D10, Prev.mProj));
        let Z01 = abs(DepthToCameraZ(D01, Prev.mProj));
        let Z11 = abs(DepthToCameraZ(D11, Prev.mProj));
        let MinZ = min(min(Z00, Z10), min(Z01, Z11));
        let MaxZ = max(max(Z00, Z10), max(Z01, Z11));
        if (MinZ > 0.0 && MaxZ <= MinZ * 2.0)
        {
            let InterpD = mix(mix(D00, D10, Frac.x), mix(D01, D11, Frac.x), Frac.y);
            let InterpZ = DepthToCameraZ(InterpD, Prev.mProj);
            return DepthRelDiff(ExpectedCamZ, InterpZ) < MaxRelDiff;
        }
    }
    return false;
}

// Fast exact predicate for PreviousSourceDepthDisocclusion(...) > SSR_DISOCCLUSION_THRESHOLD:
// checks the nearest previous-depth texel first (1 load, 1 DepthToCameraZ, 0 exp),
// loading the remaining 3 corners of the 2x2 footprint only at silhouette edges.
fn PreviousSourceDepthAgrees(PrevDepthTex: texture_depth_2d, PrevDepthPos: vec2<f32>, ExpectedCamZ: f32) -> bool
{
    let Prev = cbCameraAttribs.g_PrevCamera;
    let Dim = vec2<i32>(textureDimensions(PrevDepthTex));
    let Last = Dim - vec2<i32>(1);
    let Pos = PrevDepthPos - vec2<f32>(0.5);
    let Base = vec2<i32>(floor(Pos));
    let Frac = Pos - floor(Pos);
    let NearOffset = vec2<i32>(select(0, 1, Frac.x >= 0.5), select(0, 1, Frac.y >= 0.5));
    let NearDepth = LoadPreviousDepth(PrevDepthTex, clamp(Base + NearOffset, vec2<i32>(0), Last));
    if (!IsPreviousBackground(NearDepth)
        && DepthRelDiff(ExpectedCamZ, DepthToCameraZ(NearDepth, Prev.mProj)) < SSR_DISOCCLUSION_REL_LIMIT)
    {
        return true;
    }
    let D00 = select(LoadPreviousDepth(PrevDepthTex, clamp(Base, vec2<i32>(0), Last)), NearDepth, all(NearOffset == vec2<i32>(0, 0)));
    let D10 = select(LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(1, 0), vec2<i32>(0), Last)), NearDepth, all(NearOffset == vec2<i32>(1, 0)));
    let D01 = select(LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(0, 1), vec2<i32>(0), Last)), NearDepth, all(NearOffset == vec2<i32>(0, 1)));
    let D11 = select(LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(1, 1), vec2<i32>(0), Last)), NearDepth, all(NearOffset == vec2<i32>(1, 1)));
    let B00 = IsPreviousBackground(D00);
    let B10 = IsPreviousBackground(D10);
    let B01 = IsPreviousBackground(D01);
    let B11 = IsPreviousBackground(D11);
    var Z00 = 0.0;
    var Z10 = 0.0;
    var Z01 = 0.0;
    var Z11 = 0.0;
    if (!B00) {
        Z00 = DepthToCameraZ(D00, Prev.mProj);
        if (DepthRelDiff(ExpectedCamZ, Z00) < SSR_DISOCCLUSION_REL_LIMIT) { return true; }
    }
    if (!B10) {
        Z10 = DepthToCameraZ(D10, Prev.mProj);
        if (DepthRelDiff(ExpectedCamZ, Z10) < SSR_DISOCCLUSION_REL_LIMIT) { return true; }
    }
    if (!B01) {
        Z01 = DepthToCameraZ(D01, Prev.mProj);
        if (DepthRelDiff(ExpectedCamZ, Z01) < SSR_DISOCCLUSION_REL_LIMIT) { return true; }
    }
    if (!B11) {
        Z11 = DepthToCameraZ(D11, Prev.mProj);
        if (DepthRelDiff(ExpectedCamZ, Z11) < SSR_DISOCCLUSION_REL_LIMIT) { return true; }
    }
    if (!B00 && !B10 && !B01 && !B11)
    {
        let A00 = abs(Z00);
        let A10 = abs(Z10);
        let A01 = abs(Z01);
        let A11 = abs(Z11);
        let MinZ = min(min(A00, A10), min(A01, A11));
        let MaxZ = max(max(A00, A10), max(A01, A11));
        if (MinZ > 0.0 && MaxZ <= MinZ * 2.0)
        {
            let InterpD = mix(mix(D00, D10, Frac.x), mix(D01, D11, Frac.x), Frac.y);
            let InterpZ = DepthToCameraZ(InterpD, Prev.mProj);
            if (DepthRelDiff(ExpectedCamZ, InterpZ) < SSR_DISOCCLUSION_REL_LIMIT) {
                return true;
            }
        }
    }
    return false;
}

// Like PreviousDepthDisocclusion, for reflected-source visibility validation
// (SourceHistoryWeight): at a stationary silhouette edge under raster jitter,
// `PrevDepthPos` can shift across the sub-pixel boundary onto a background
// texel while an adjacent tap in its 2x2 bilinear footprint still holds the
// same surface depth. Taking the best agreement among the 2x2 taps (plus the
// plane-exact bilinear depth on continuous surfaces) avoids false history
// discards along jittered silhouettes while still rejecting newly appearing
// surfaces whose entire 2x2 footprint held background or another depth.
fn PreviousSourceDepthDisocclusion(PrevDepthTex: texture_depth_2d, PrevDepthPos: vec2<f32>, ExpectedCamZ: f32) -> f32
{
    let Prev = cbCameraAttribs.g_PrevCamera;
    let Dim = vec2<i32>(textureDimensions(PrevDepthTex));
    let Last = Dim - vec2<i32>(1);
    let Pos = PrevDepthPos - vec2<f32>(0.5);
    let Base = vec2<i32>(floor(Pos));
    let Frac = Pos - floor(Pos);
    let D00 = LoadPreviousDepth(PrevDepthTex, clamp(Base, vec2<i32>(0), Last));
    let D10 = LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(1, 0), vec2<i32>(0), Last));
    let D01 = LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(0, 1), vec2<i32>(0), Last));
    let D11 = LoadPreviousDepth(PrevDepthTex, clamp(Base + vec2<i32>(1, 1), vec2<i32>(0), Last));
    var Weight = 0.0;
    if (!IsPreviousBackground(D00)) { Weight = max(Weight, ComputeDisocclusion(ExpectedCamZ, DepthToCameraZ(D00, Prev.mProj))); }
    if (!IsPreviousBackground(D10)) { Weight = max(Weight, ComputeDisocclusion(ExpectedCamZ, DepthToCameraZ(D10, Prev.mProj))); }
    if (!IsPreviousBackground(D01)) { Weight = max(Weight, ComputeDisocclusion(ExpectedCamZ, DepthToCameraZ(D01, Prev.mProj))); }
    if (!IsPreviousBackground(D11)) { Weight = max(Weight, ComputeDisocclusion(ExpectedCamZ, DepthToCameraZ(D11, Prev.mProj))); }
    if (!IsPreviousBackground(D00) && !IsPreviousBackground(D10) && !IsPreviousBackground(D01) && !IsPreviousBackground(D11))
    {
        let Z00 = abs(DepthToCameraZ(D00, Prev.mProj));
        let Z10 = abs(DepthToCameraZ(D10, Prev.mProj));
        let Z01 = abs(DepthToCameraZ(D01, Prev.mProj));
        let Z11 = abs(DepthToCameraZ(D11, Prev.mProj));
        let MinZ = min(min(Z00, Z10), min(Z01, Z11));
        let MaxZ = max(max(Z00, Z10), max(Z01, Z11));
        if (MinZ > 0.0 && MaxZ <= MinZ * 2.0)
        {
            let InterpD = mix(mix(D00, D10, Frac.x), mix(D01, D11, Frac.x), Frac.y);
            let InterpZ = DepthToCameraZ(InterpD, Prev.mProj);
            Weight = max(Weight, ComputeDisocclusion(ExpectedCamZ, InterpZ));
        }
    }
    return Weight;
}
