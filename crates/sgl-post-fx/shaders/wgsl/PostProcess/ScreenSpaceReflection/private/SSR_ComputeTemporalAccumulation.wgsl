// WGSL port of DiligentFX Shaders/PostProcess/ScreenSpaceReflection/private/SSR_ComputeTemporalAccumulation.fx
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.
// DFX-63 takes the surface's previous depth from its depth motion and orders
// the fallback search from the reprojected position outwards, as AMD's
// FFX_DNSR_Reflections_PickReprojection (FidelityFX-Denoiser d7dfecb, MIT) and Wicked Engine's
// ssr_temporalCS do.

#include "ScreenSpaceReflectionStructures.fxh"
#include "SSR_Common.fxh"
#include "SSR_TileLists.fxh"
#include "BasicStructures.fxh"

#include "SSR_Reprojection.fxh"

@group(0) @binding(2) var g_TextureMotion: texture_2d<f32>;
// PROVENANCE.md DFX-72: the current variance, the source's motion
// disagreement and the resolved (hit) depth in R, G and B.
@group(0) @binding(3) var g_TextureCurrVarianceDepth: texture_2d<f32>;
// PROVENANCE.md DFX-62, DFX-72: the roughness and eligibility mask.
@group(0) @binding(4) var g_TextureMask: texture_2d<f32>;

@group(0) @binding(5) var g_TextureCurrRadiance: texture_2d<f32>;

// PROVENANCE.md DFX-65: the caller's previous depth buffer, a depth texture.
@group(0) @binding(7) var g_TexturePrevDepth: texture_depth_2d;
@group(0) @binding(8) var g_TexturePrevRadiance: texture_2d<f32>;
@group(0) @binding(9) var g_TexturePrevVariance: texture_2d<f32>;

// WGSL: g_TexturePrevDepth_sampler is only declared upstream (depth is loaded).
@group(0) @binding(10) var g_TexturePrevRadiance_sampler: sampler;
// PROVENANCE.md DFX-29, DFX-73: the tiles the denoiser passes work on.
@group(0) @binding(12) var<storage, read> g_TileList: TileList;
// PROVENANCE.md DFX-49: 1 on a frame whose histories were reset (DFX-12).
@group(0) @binding(13) var<uniform> g_HistoryReset: u32;
// PROVENANCE.md DFX-63: this frame's depth, which the depth motion starts from.
@group(0) @binding(14) var g_TextureDepth: texture_depth_2d;
@group(0) @binding(15) var g_TextureNormal: texture_2d<f32>;

@group(0) @binding(16) var g_OutputRadiance: texture_storage_2d<rgba16float, write>;
#if SSR_OPTION_COMPACT_FORMATS
@group(0) @binding(17) var g_OutputVariance: texture_storage_2d<r16float, write>;
#else
@group(0) @binding(17) var g_OutputVariance: texture_storage_2d<r32float, write>;
#endif

// The radiance of a workgroup's tile and of SSR_STATISTIC_RADIUS pixels
// around it, which ComputePixelStatistic's neighbourhoods reach.
#define SSR_STATISTIC_RADIUS 1
const SSR_STATISTIC_SIDE = SSR_TILE_SIZE + 2 * SSR_STATISTIC_RADIUS;
const SSR_STATISTIC_PIXELS = SSR_STATISTIC_SIDE * SSR_STATISTIC_SIDE;
var<workgroup> g_CurrRadiance: array<vec4<f32>, SSR_STATISTIC_PIXELS>;

struct ProjectionDesc
{
    Color:     vec4<f32>,
    PrevCoord: vec2<f32>,
    IsSuccess: bool,
}

struct PixelStatistic
{
    Mean:     vec4<f32>,
    Variance: vec4<f32>,
    StdDev:   vec4<f32>,
}

struct Accumulation
{
    Radiance: vec4<f32>,
    Variance: f32,
}

// PROVENANCE.md DFX-63: the surface's own depth in the previous camera's
// device depth. Where the motion's depth motion is valid (W > 0) it is the
// surface's view Z now plus that motion (previous minus current view Z,
// NRD's viewZprev = viewZ + motion.z), which holds the surface's own
// movement as well as the camera's, so a surface the camera follows keeps
// its depth; on or behind the previous camera's plane it is that camera's
// near-plane depth, which ComputeReprojection rejects (DFX-32). Elsewhere it
// is the surface's depth reprojected through the cameras (ReprojectDepth,
// DFX-70), which moves the surface with the camera alone, as TAA's adaptive
// test falls back to it. `Depth` is the pixel's own depth.
fn LoadExpectedPrevDepth(PixelCoord: vec2<i32>, Depth: f32, DepthMotion: vec2<f32>) -> f32
{
    if (!(DepthMotion.y > 0.0)) {
        let UV = (vec2<f32>(PixelCoord) + 0.5) * cbCameraAttribs.g_CurrCamera.f4ViewportSize.zw;
        return ReprojectDepth(UV, Depth, cbCameraAttribs.mCurrClipToPrevClip, cbCameraAttribs.g_PrevCamera.fNearPlaneDepth);
    }
    let PrevProj = cbCameraAttribs.g_PrevCamera.mProj;
    let PrevCamZ = DepthToCameraZ(Depth, cbCameraAttribs.g_CurrCamera.mProj) + DepthMotion.x;
    if (!(PrevProj[2][3] * PrevCamZ + PrevProj[3][3] > 0.0)) {
        return cbCameraAttribs.g_PrevCamera.fNearPlaneDepth;
    }
    return CameraZToDepth(PrevCamZ, PrevProj);
}

fn LoadPrevDepth(PixelCoord: vec2<i32>) -> f32
{
    return LoadPreviousDepth(g_TexturePrevDepth, PixelCoord);
}

// The current radiance `Offset` pixels from the pixel `Local` of the tile.
fn LoadCurrRadiance(Local: vec2<i32>, Offset: vec2<i32>) -> vec4<f32>
{
    let Cell = Local + Offset + SSR_STATISTIC_RADIUS;
    return g_CurrRadiance[Cell.y * SSR_STATISTIC_SIDE + Cell.x];
}

fn LoadPrevRadiance(PixelCoord: vec2<i32>) -> vec4<f32>
{
    return HlslLoad(g_TexturePrevRadiance, PixelCoord, 0);
}

fn LoadPrevVariance(PixelCoord: vec2<i32>) -> f32
{
    return HlslLoad(g_TexturePrevVariance, PixelCoord, 0).x;
}

fn SamplePrevRadianceLinear(PixelCoord: vec2<f32>) -> vec4<f32>
{
    let Texcoord = PixelCoord * cbCameraAttribs.g_CurrCamera.f4ViewportSize.zw;
    return textureSampleLevel(g_TexturePrevRadiance, g_TexturePrevRadiance_sampler, Texcoord, 0.0);
}

// PROVENANCE.md DFX-72: when adapter-specific storage formats are available,
// variance is R16Float (filterable in hardware, 2 B/px); otherwise R32Float
// (4 B/px, filtered manually because core WebGPU does not filter R32Float).
#if SSR_OPTION_COMPACT_FORMATS
fn SamplePrevVarianceLinear(PixelCoord: vec2<f32>) -> f32
{
    let Texcoord = PixelCoord * cbCameraAttribs.g_CurrCamera.f4ViewportSize.zw;
    return textureSampleLevel(g_TexturePrevVariance, g_TexturePrevRadiance_sampler, Texcoord, 0.0).x;
}
#else
fn SamplePrevVarianceLinear(PixelCoord: vec2<f32>) -> f32
{
    var FetchCoords: vec4<i32>;
    var Weights: vec4<f32>;
    GetBilinearSamplingInfoUC(PixelCoord, vec2<i32>(textureDimensions(g_TexturePrevVariance)), &FetchCoords, &Weights);
    return dot(Weights, vec4<f32>(LoadPrevVariance(FetchCoords.xy), LoadPrevVariance(FetchCoords.zy),
                                  LoadPrevVariance(FetchCoords.xw), LoadPrevVariance(FetchCoords.zw)));
}
#endif

// TODO: Use normals to compute disocclusion
// Welford's online algorithm:
// https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance
fn ComputePixelStatistic(Local: vec2<i32>) -> PixelStatistic
{
    var Desc: PixelStatistic;
    var M1 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var M2 = vec4<f32>(0.0, 0.0, 0.0, 0.0);

    for (var x = -SSR_STATISTIC_RADIUS; x <= SSR_STATISTIC_RADIUS; x++)
    {
        for (var y = -SSR_STATISTIC_RADIUS; y <= SSR_STATISTIC_RADIUS; y++)
        {
            let SampleColor = LoadCurrRadiance(Local, vec2<i32>(x, y));

            M1 += SampleColor;
            M2 += SampleColor * SampleColor;
        }
    }

    Desc.Mean = M1 / 9.0;
    Desc.Variance = (M2 / 9.0) - (Desc.Mean * Desc.Mean);
    Desc.StdDev = sqrt(max(Desc.Variance, vec4<f32>(0.0f)));
    return Desc;
}

// Whether the fallback search's bilinear corner at `FetchCoord` holds the
// surface: its previous depth agrees with `CurrCamZ` to half the threshold.
fn SearchCornerPasses(FetchCoord: vec2<i32>, JitterDeltaPixels: vec2<f32>, CurrCamZ: f32) -> bool
{
    return PreviousDepthAgrees(g_TexturePrevDepth, vec2<f32>(FetchCoord) + 0.5 + JitterDeltaPixels, CurrCamZ, SSR_DISOCCLUSION_HALF_REL_LIMIT);
}

// PROVENANCE.md DFX-70: SearchCornerPasses of a corner, once. The nine
// search positions are the reprojected one and its neighbours, whole pixels
// apart, so their bilinear corners lie on the 4x4 grid of fetch coordinates
// from `Origin`, and each of those that two to four positions share is
// tested once: bit y * 4 + x of `Known` says whether Origin + (x, y) was
// tested and of `Passed` whether it passed. The result depends on the
// coordinate alone, so it is the test's own; a corner off the grid (a
// clamped one) is tested where it is read.
fn SearchCornerWeight(FetchCoord: vec2<i32>, Origin: vec2<i32>, Known: ptr<function, u32>, Passed: ptr<function, u32>,
                      JitterDeltaPixels: vec2<f32>, CurrCamZ: f32) -> f32
{
    let Cell = FetchCoord - Origin;
    if (any(Cell < vec2<i32>(0)) || any(Cell > vec2<i32>(3))) {
        return select(0.0, 1.0, SearchCornerPasses(FetchCoord, JitterDeltaPixels, CurrCamZ));
    }
    let Bit = 1u << u32(Cell.y * 4 + Cell.x);
    if ((*Known & Bit) == 0u) {
        *Known |= Bit;
        if (SearchCornerPasses(FetchCoord, JitterDeltaPixels, CurrCamZ)) {
            *Passed |= Bit;
        }
    }
    return select(0.0, 1.0, (*Passed & Bit) != 0u);
}

// PrevColor is the history already sampled at PrevPos (PROVENANCE.md DFX-66).
fn ComputeReprojection(PrevPos: vec2<f32>, PrevColor: vec4<f32>, CurrDepth: f32) -> ProjectionDesc
{
    let Curr = cbCameraAttribs.g_CurrCamera;
    let Prev = cbCameraAttribs.g_PrevCamera;
    let NdcToPixels = F3NDC_XYZ_TO_UVD_SCALE.xy * Curr.f4ViewportSize.xy;
    let JitterDeltaPixels = (Prev.f2Jitter - Curr.f2Jitter) * NdcToPixels;

    // DFX-43, DFX-63: CurrDepth is the surface's expected depth in the
    // previous camera (LoadExpectedPrevDepth).
    let CurrCamZ = DepthToCameraZ(CurrDepth, Prev.mProj);

    var Desc: ProjectionDesc;

    {
        Desc.PrevCoord = PrevPos;
        Desc.Color     = PrevColor;
        Desc.IsSuccess = PreviousDepthAgrees(g_TexturePrevDepth, PrevPos + JitterDeltaPixels, CurrCamZ, SSR_DISOCCLUSION_REL_LIMIT);
    }

    let DepthDim = vec2<i32>(textureDimensions(g_TextureDepth));
    if (!Desc.IsSuccess)
    {
        // DFX-70: the corners' tests, each made once (SearchCornerWeight).
        let Origin = vec2<i32>(floor(PrevPos - 0.5)) - vec2<i32>(1);
        var Known = 0u;
        var Passed = 0u;
        var BestWeights     = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var BestFetchCoords = vec4<i32>(0, 0, 0, 0);
        var BestTotalWeight = 0.0;

        // PROVENANCE.md DFX-63: the reprojected position first, then its
        // four edge neighbours, then its corners, and only a strictly better
        // weight replaces the best so far, so a tie keeps the nearer
        // position, as AMD's and Wicked's searches keep their reprojected
        // one. Upstream's rows from -1 took the upper-left neighbour on a
        // uniform surface. Nine positions: a fixed list, no data extends it.
        const SearchOffsets = array<vec2<f32>, 9>(
            vec2<f32>(0.0, 0.0),
            vec2<f32>(0.0, -1.0), vec2<f32>(-1.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
            vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 1.0),
        );
        const BestTotalWeightEarlyExitThreshold = 0.9;
        for (var i = 0; i < 9; i++)
        {
            let Location = PrevPos + SearchOffsets[i];

            var FetchCoords: vec4<i32>;
            var Weights: vec4<f32>;
            GetBilinearSamplingInfoUC(Location, DepthDim, &FetchCoords, &Weights);

            Weights.x *= SearchCornerWeight(FetchCoords.xy, Origin, &Known, &Passed, JitterDeltaPixels, CurrCamZ);
            Weights.y *= SearchCornerWeight(FetchCoords.zy, Origin, &Known, &Passed, JitterDeltaPixels, CurrCamZ);
            Weights.z *= SearchCornerWeight(FetchCoords.xw, Origin, &Known, &Passed, JitterDeltaPixels, CurrCamZ);
            Weights.w *= SearchCornerWeight(FetchCoords.zw, Origin, &Known, &Passed, JitterDeltaPixels, CurrCamZ);

            let TotalWeight = dot(Weights, vec4<f32>(1.0, 1.0, 1.0, 1.0));
            if (TotalWeight > BestTotalWeight)
            {
                BestTotalWeight = TotalWeight;
                BestWeights     = Weights;
                BestFetchCoords = FetchCoords;
                Desc.PrevCoord  = Location;
            }

            if (BestTotalWeight > BestTotalWeightEarlyExitThreshold) {
                break;
            }
        }

        Desc.IsSuccess = BestTotalWeight > 0.1;
        if (Desc.IsSuccess)
        {
            Desc.Color = (
                LoadPrevRadiance(BestFetchCoords.xy) * BestWeights.x +
                LoadPrevRadiance(BestFetchCoords.zy) * BestWeights.y +
                LoadPrevRadiance(BestFetchCoords.xw) * BestWeights.z +
                LoadPrevRadiance(BestFetchCoords.zw) * BestWeights.w
            ) / BestTotalWeight;
        }
    }

    Desc.IsSuccess = Desc.IsSuccess && IsInsideScreen_f2(Desc.PrevCoord, Curr.f4ViewportSize.xy);
    // PROVENANCE.md DFX-32: a surface the previous camera could not see (its
    // reprojected depth at or nearer than that camera's near plane) has no
    // history.
    Desc.IsSuccess = Desc.IsSuccess && !IsAtOrNearerThanNearPlane(CurrDepth, Prev.fNearPlaneDepth, Prev.fFarPlaneDepth);
    return Desc;
}

// The previous plane is measured at the history sample that passed depth
// testing. A mirror image translates twice the plane's offset along N.
// A plane sliding tangentially remains the same plane.
fn VirtualPlaneSupport(Position: vec2<f32>, Depth: f32, HitDepth: f32, RasterHit: vec2<f32>, SampleOffset: vec2<f32>) -> f32
{
    let Curr = cbCameraAttribs.g_CurrCamera;
    let Prev = cbCameraAttribs.g_PrevCamera;
    let SamplePixel = vec2<i32>(RasterHit);
    let OldDepth = LoadPrevDepth(SamplePixel);
    let N = HlslLoad(g_TextureNormal, vec2<i32>(Position), 0).xyz;
    if (IsPreviousBackground(OldDepth) || !(abs(dot(N, N) - 1.0) <= SSR_NORMAL_LENGTH_SQ_TOLERANCE)) { return 0.0; }
    let UV = Position * Curr.f4ViewportSize.zw;
    let CurrentWS = InvProjectPosition(vec3<f32>(UV, Depth), Curr.mViewProjInv);
    let OldUV = (vec2<f32>(SamplePixel) + 0.5) * Prev.f4ViewportSize.zw;
    let OldWS = InvProjectPosition(vec3<f32>(OldUV, OldDepth), Prev.mViewProjInv);
    let Normal = normalize(N);
    let Translation = 2.0 * dot(OldWS - CurrentWS, Normal) * Normal;
    let HitClip = vec4<f32>(TexUVToNormalizedDeviceXY(UV), DepthToNormalizedDeviceZ(HitDepth), 1.0);
    let InvW = max((Curr.mViewProjInv * HitClip).w, 0.0);
    let Before = cbCameraAttribs.mCurrClipToPrevClip * HitClip;
    let After = Before + InvW * (Prev.mViewProj * vec4<f32>(Translation, 0.0));
    if (!(Before.w > 0.0 && After.w > 0.0)) { return 0.0; }
    let Offset = (After.xy / After.w - Before.xy / Before.w) * F3NDC_XYZ_TO_UVD_SCALE.xy * Prev.f4ViewportSize.xy;
    return PixelFootprintOverlap(SampleOffset, Offset);
}

// The histories of the pixel `Pixel`, the pixel `Local` of the workgroup's tile.
fn Accumulate(Pixel: vec2<i32>, Local: vec2<i32>) -> Accumulation
{
    let Position = vec2<f32>(Pixel) + 0.5;
    let Current = LoadCurrRadiance(Local, vec2<i32>(0));
    // PROVENANCE.md DFX-49: a reset history is no history, as where reprojection fails: the
    // frame takes the current radiance, as TAA's resolve does on a reset. DFX-70: nothing of
    // the history is read then.
    if (g_HistoryReset != 0u) {
        return Accumulation(Current, 1.0);
    }

    // Secondary reprojection based on ray lengths:
    // https://www.ea.com/seed/news/seed-dd18-presentation-slides-raytracing (Slide 45)
    // The variance (R), the source's motion disagreement (G) and the hit's depth (B).
    let CurrVarianceDepth = HlslLoad(g_TextureCurrVarianceDepth, Pixel, 0);
    let HitDepth = CurrVarianceDepth.b;
    let CurrentLuminance = Luminance(Current.rgb);
    let Motion = NdcMotion(HlslLoad(g_TextureMotion, Pixel, 0));
    let Curr = cbCameraAttribs.g_CurrCamera;
    let Prev = cbCameraAttribs.g_PrevCamera;
    let NdcToPixels = F3NDC_XYZ_TO_UVD_SCALE.xy * Curr.f4ViewportSize.xy;
    // Both bilinear history reads use the stable Diligent history grid. For
    // projection, add the current jitter before unprojecting and remove the
    // previous jitter when returning to that grid.
    let PrevIncidentPoint = Position - Motion.xy * NdcToPixels;
    let PrevReflectionHit = PreviousCameraPixel(Position + Curr.f2Jitter * NdcToPixels, HitDepth)
                            - Prev.f2Jitter * NdcToPixels;

    // PROVENANCE.md DFX-57: a clamp-to-edge sample outside the previous
    // viewport is not a candidate, even when its luminance fits better.
    // This also excludes DFX-31's behind-camera sentinel.
    let IncidentInside = IsInsideScreen_f2(PrevIncidentPoint, cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy);
    let HitInside = IsInsideScreen_f2(PrevReflectionHit, cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy);
    let SurfaceDepth = HlslLoadDepth(g_TextureDepth, Pixel, 0);
    // A zero or unresolvable secondary distance puts the virtual image at
    // the receiver's stored depth. Prefer its measured motion when on-screen.
    // Compare in the format used for the virtual depth (DFX-59).
#if SSR_OPTION_INVERTED_DEPTH
    let HasSeparateHit = RoundToBinary16(HitDepth) != RoundToBinary16(SurfaceDepth);
#else
    let HasSeparateHit = HitDepth != SurfaceDepth;
#endif
    var UseIncidentPoint = !HitInside || (IncidentInside && !HasSeparateHit);
    var PrevColor = vec4<f32>(0.0);
    if (UseIncidentPoint) {
        if (IncidentInside) {
            PrevColor = SamplePrevRadianceLinear(PrevIncidentPoint);
        }
    } else if (!IncidentInside) {
        PrevColor = SamplePrevRadianceLinear(PrevReflectionHit);
    } else {
        let PrevColorIncidentPoint = SamplePrevRadianceLinear(PrevIncidentPoint);
        let PrevColorReflectionHit = SamplePrevRadianceLinear(PrevReflectionHit);
        let PrevDistanceIncidentPoint = abs(Luminance(PrevColorIncidentPoint.rgb) - CurrentLuminance);
        let PrevDistanceReflectionHit = abs(Luminance(PrevColorReflectionHit.rgb) - CurrentLuminance);
        UseIncidentPoint = PrevDistanceIncidentPoint < PrevDistanceReflectionHit;
        PrevColor = select(PrevColorReflectionHit, PrevColorIncidentPoint, UseIncidentPoint);
    }
    let PrevCoord = select(PrevReflectionHit, PrevIncidentPoint, UseIncidentPoint);
    let ExpectedPrevDepth = LoadExpectedPrevDepth(Pixel, SurfaceDepth, Motion.zw);
    let Reprojection = ComputeReprojection(PrevCoord, PrevColor, ExpectedPrevDepth);

    var Output: Accumulation;
    if (Reprojection.IsSuccess)
    {
        // DFX-70: the neighbourhood's statistics, which only a history clamps to.
        let PixelStat = ComputePixelStatistic(Local);
        let ColorMin = PixelStat.Mean - SSR_TEMPORAL_VARIANCE_GAMMA * PixelStat.StdDev;
        let ColorMax = PixelStat.Mean + SSR_TEMPORAL_VARIANCE_GAMMA * PixelStat.StdDev;
        let PrevRadiance = clamp(Reprojection.Color, ColorMin, ColorMax);
        let PrevVariance = SamplePrevVarianceLinear(Reprojection.PrevCoord);
        // A moving receiver can still carry valid history when its reflected
        // image follows it. Otherwise measure how much of the previous pixel the
        // camera alone would have covered. An offscreen alternative supplies no
        // competing correspondence; keep the candidate that passed depth testing.
        var ReceiverWeight = 1.0;
        if (HasSeparateHit && IncidentInside && HitInside) {
            // The measured depth belongs to the raster pixel. Both sides of
            // this comparison must include the same jitter displacement.
            let StaticSurface = PreviousCameraPixel(Position, SurfaceDepth);
            let MeasuredSurface = PreviousMotionPixel(Position, Motion.xy);
            ReceiverWeight = max(PixelFootprintOverlap(MeasuredSurface, StaticSurface),
                                 PixelFootprintOverlap(PrevIncidentPoint, PrevReflectionHit));
            if (!UseIncidentPoint && Motion.w > 0.0 && ReceiverWeight < 1.0) {
                let RasterHit = Reprojection.PrevCoord + Prev.f2Jitter * NdcToPixels;
                if (IsInsideScreen_f2(RasterHit, Prev.f4ViewportSize.xy)) {
                    let PlaneSupport = VirtualPlaneSupport(Position, SurfaceDepth, HitDepth, RasterHit,
                                                          Reprojection.PrevCoord - PrevReflectionHit);
                    ReceiverWeight = max(ReceiverWeight, PlaneSupport);
                }
            }
        }
        let SourceWeight = 1.0 - CurrVarianceDepth.g;
        Output.Radiance = mix(Current, PrevRadiance,
                              g_SSR.Attribs.TemporalRadianceStabilityFactor * ReceiverWeight * SourceWeight);
        Output.Variance = mix(CurrVarianceDepth.r, PrevVariance, g_SSR.Attribs.TemporalVarianceStabilityFactor);
    }
    else
    {
        Output.Radiance = Current;
        Output.Variance = 1.0f;
    }
    return Output;
}

// Dispatched over the tiles of the denoiser's list.
@compute @workgroup_size(SSR_TILE_SIZE, SSR_TILE_SIZE)
fn ComputeTemporalAccumulationCS(@builtin(workgroup_id) WorkGroup: vec3<u32>,
                                 @builtin(local_invocation_id) LocalId: vec3<u32>,
                                 @builtin(local_invocation_index) LocalIndex: u32)
{
    let Tile = LoadListedTile(WorkGroup);
    let Size = vec2<i32>(textureDimensions(g_OutputRadiance));
    if (Tile.Active) {
        // SSR_STATISTIC_PIXELS texels among the workgroup's 64 invocations.
        for (var Index = i32(LocalIndex); Index < SSR_STATISTIC_PIXELS; Index += SSR_TILE_SIZE * SSR_TILE_SIZE)
        {
            let Cell = vec2<i32>(Index % SSR_STATISTIC_SIDE, Index / SSR_STATISTIC_SIDE);
            g_CurrRadiance[Index] = textureLoad(g_TextureCurrRadiance, ClampScreenCoord(Tile.Origin + Cell - SSR_STATISTIC_RADIUS, Size), 0);
        }
    }
    workgroupBarrier();

    let Local = vec2<i32>(LocalId.xy);
    let Pixel = Tile.Origin + Local;
    if ((Tile.Active || Tile.Retired) && all(Pixel < Size)) {
        // DFX-29, DFX-51: pixels outside the mask and the tiles beyond the
        // active ones, a retired tile's written here once, hold no history:
        // zero radiance, so no older reflection returns with the hits or is
        // read by the next frame's bilinear reprojection, and variance 1, as
        // where reprojection finds no history.
        var Output = Accumulation(vec4<f32>(0.0), 1.0);
        if (Tile.Active && IsMaskedReflectionSample(HlslLoad(g_TextureMask, Pixel, 0))) {
            Output = Accumulate(Pixel, Local);
        }
        textureStore(g_OutputRadiance, Pixel, Output.Radiance);
        textureStore(g_OutputVariance, Pixel, vec4<f32>(Output.Variance));
    }
}
