// WGSL port of DiligentFX Shaders/PostProcess/ScreenSpaceReflection/private/SSR_ComputeIntersection.fx
// (https://github.com/DiligentGraphics/DiligentFX, revision
// f26cfe5b901bf180c4a3c9bbd4d5df0b96536d4b). Copyright Diligent Graphics LLC,
// licensed under the Apache License, Version 2.0 (vendor/DiligentFX/License.txt).
// Modified: translated from HLSL to WGSL; see crates/sgl-post-fx/README.md.
// DFX-18 adds the depth-tolerance pass-through of Godot Engine's
// servers/rendering/renderer_rd/shaders/effects/screen_space_reflection.glsl
// (https://github.com/godotengine/godot, revision
// d851ae838de54a0bd3dde9043912f39c74265cdd), MIT licensed (LICENSE-godot.txt).
// DFX-20 traces the mirror direction at full importance-sample bias, as that
// file does (revision ed1daf0bf001b61586d9930840f2f1394092c079, 4.7.2-stable).
// DFX-54 counts each mip's cells as that file's compute_cell_count does
// (revision d851ae838de54a0bd3dde9043912f39c74265cdd).

#include "ScreenSpaceReflectionStructures.fxh"
#include "BasicStructures.fxh"
#include "PBR_Common.fxh"
#include "SSR_Common.fxh"
#include "SSR_TileLists.fxh"

#include "SSR_Reprojection.fxh"

struct TracedRay
{
    Specular:     vec4<f32>,
    DirectionPDF: vec4<f32>,
    SourceMotionDisagreement: f32,
}

@group(0) @binding(2) var g_TextureRadiance: texture_2d<f32>;
@group(0) @binding(3) var g_TextureNormal: texture_2d<f32>;
// PROVENANCE.md DFX-62, DFX-72: the full-resolution roughness and eligibility mask, which chooses
// the pixels traced and, at half resolution, each block's.
@group(0) @binding(4) var g_TextureMask: texture_2d<f32>;
@group(0) @binding(5) var g_TextureMotion: texture_2d<f32>;

@group(0) @binding(6) var g_TextureBlueNoise: texture_2d<f32>;
@group(0) @binding(7) var g_TextureDepthHierarchy: texture_2d<f32>;
// PROVENANCE.md DFX-65: the caller's previous depth buffer, a depth texture.
@group(0) @binding(9) var g_TexturePreviousDepth: texture_depth_2d;
// PROVENANCE.md DFX-73: the tiles of rays that hold a pixel to trace.
@group(0) @binding(8) var<storage, read> g_TileList: TileList;

@group(0) @binding(10) var g_OutputRadiance: texture_storage_2d<rgba16float, write>;
@group(0) @binding(11) var g_OutputRayDirectionPDF: texture_storage_2d<rgba16float, write>;
#if SSR_OPTION_COMPACT_FORMATS
@group(0) @binding(12) var g_OutputSourceMotionDisagreement: texture_storage_2d<r8unorm, write>;
#else
@group(0) @binding(12) var g_OutputSourceMotionDisagreement: texture_storage_2d<r32float, write>;
#endif
// Mip 0 of the depth hierarchy is the scene depth buffer itself, saving a
// full-resolution R32F copy every frame.
@group(0) @binding(13) var g_TextureDepth: texture_depth_2d;
// DFX-29, DFX-73: per denoiser tile, whether any ray in the tile found a
// confident hit (recorded here directly with zero workgroup barriers,
// eliminating ClassifyDenoiserTilesCS).
@group(0) @binding(14) var<storage, read_write> g_TileHits: array<atomic<u32>>;

// PROVENANCE.md DFX-54: a mip's cells are its texels, max(1, size >> mip) a side, as Godot's
// compute_cell_count counts them, not size / 2^mip, which addresses past the last texel.
// DFX-70: that size and its reciprocal, as the host computed them for the hierarchy.
fn GetMipResolution(MipLevel: i32) -> vec4<f32>
{
    return g_SSR.DepthHierarchyMips[MipLevel];
}

fn LoadRandomVector2D(PixelCoord: vec2<i32>) -> vec2<f32>
{
    return HlslLoad(g_TextureBlueNoise, PixelCoord & vec2<i32>(127), 0).xy;
}

// The roughness (R) and eligibility (G) of a pixel.
fn LoadMask(PixelCoord: vec2<i32>) -> vec4<f32>
{
    return HlslLoad(g_TextureMask, PixelCoord, 0);
}

fn LoadNormalWS(PixelCoord: vec2<i32>) -> vec3<f32>
{
    return HlslLoad(g_TextureNormal, PixelCoord, 0).xyz;
}

fn LoadDepthHierarchy(PixelCoord: vec2<i32>, MipLevel: i32) -> f32
{
    if (MipLevel == 0) {
        return HlslLoadDepth(g_TextureDepth, PixelCoord, 0);
    }
    return HlslLoad(g_TextureDepthHierarchy, PixelCoord, MipLevel - 1).x;
}

#if SSR_OPTION_PREVIOUS_FRAME
fn LoadMotion(PixelCoord: vec2<i32>) -> vec2<f32>
{
    return NdcMotion(HlslLoad(g_TextureMotion, PixelCoord, 0)).xy * F3NDC_XYZ_TO_UVD_SCALE.xy;
}
#endif

// PROVENANCE.md DFX-46: +infinity reads as HALF_MAX, so spatial
// reconstruction's tone map (DFX-16) makes no inf / inf.
fn LoadRadiance(PixelCoord: vec2<i32>) -> vec3<f32>
{
    return clamp(HlslLoad(g_TextureRadiance, PixelCoord, 0).xyz, vec3<f32>(0.0), vec3<f32>(HALF_MAX));
}

fn InitialAdvanceRay(Origin: vec3<f32>,
                     Direction: vec3<f32>,
                     InvDirection: vec3<f32>,
                     NegOriginInvDir: vec3<f32>,
                     CurrentMipResolution: vec2<f32>,
                     InvCurrentMipResolution: vec2<f32>,
                     FloorOffset: vec2<f32>,
                     UVOffset: vec2<f32>,
                     Position: ptr<function, vec3<f32>>,
                     CurrentT: ptr<function, f32>)
{
    let CurrentMipPosition = CurrentMipResolution * Origin.xy;

    // Intersect ray with the half box that is pointing away from the ray origin.
    var XYPlane = floor(CurrentMipPosition) + FloorOffset;
    XYPlane = XYPlane * InvCurrentMipResolution + UVOffset;

    // o + d * t = p' => t = (p' - o) / d
    let T = XYPlane * InvDirection.xy + NegOriginInvDir.xy;
    *CurrentT = min(T.x, T.y);
    *Position = Origin + *CurrentT * Direction;
}

fn AdvanceRay(Origin: vec3<f32>,
              Direction: vec3<f32>,
              InvDirection: vec3<f32>,
              NegOriginInvDir: vec3<f32>,
              CurrentMipPosition: vec2<f32>,
              InvCurrentMipResolution: vec2<f32>,
              FloorOffset: vec2<f32>,
              UVOffset: vec2<f32>,
              SurfaceDepth: f32,
              Position: ptr<function, vec3<f32>>,
              CurrentT: ptr<function, f32>) -> bool
{
    // Create boundary planes
    var XYPlane = floor(CurrentMipPosition) + FloorOffset;
    XYPlane = XYPlane * InvCurrentMipResolution + UVOffset;
    let BoundaryPlanes = vec3<f32>(XYPlane, SurfaceDepth);

    // Intersect ray with the half box that is pointing away from the ray origin.
    // o + d * t = p' => t = (p' - o) / d
    var T = BoundaryPlanes * InvDirection + NegOriginInvDir;

    // Prevent using z plane when shooting out of the depth buffer.
#if SSR_OPTION_INVERTED_DEPTH
    T.z = select(FLT_MAX, T.z, Direction.z < 0.0);
#else
    T.z = select(FLT_MAX, T.z, Direction.z > 0.0);
#endif

    // Choose nearest intersection with a boundary.
    let TMin = min(min(T.x, T.y), T.z);

#if SSR_OPTION_INVERTED_DEPTH
    // Larger z means closer to the camera.
    let AboveSurface = SurfaceDepth < (*Position).z;
#else
    // Smaller z means closer to the camera.
    let AboveSurface = SurfaceDepth > (*Position).z;
#endif

    // Decide whether we are able to advance the ray until we hit the xy boundaries or if we had to clamp it at the surface.
    // We use the asuint comparison to avoid NaN / Inf logic, also we actually care about bitwise equality here to see if t_min is the t.z we fed into the min3 above.
    let SkippedTile = bitcast<u32>(TMin) != bitcast<u32>(T.z) && AboveSurface;

    // Make sure to only advance the ray if we're still above the surface.
    *CurrentT = select(*CurrentT, TMin, AboveSurface);

    // Advance ray
    *Position = Origin + *CurrentT * Direction;

    return SkippedTile;
}

// DFX-18: whether a ray at the most detailed mip is behind the depth surface by at least the depth
// buffer thickness, the distance at which ValidateHit's confidence reaches zero.
// DFX-72: both points lie on the view ray through the screen position, so their distance is that of
// their camera Z times the ray's length at camera Z 1 (ScreenXYDepthToViewSpace's X and Y there).
fn IsBehindSurfaceThickness(Position: vec3<f32>, SurfaceDepth: f32) -> bool
{
#if SSR_OPTION_INVERTED_DEPTH
    let BelowSurface = Position.z < SurfaceDepth;
#else
    let BelowSurface = Position.z > SurfaceDepth;
#endif
    if (!BelowSurface || IsCurrentBackground(SurfaceDepth)) {
        return false;
    }
    let Proj = cbCameraAttribs.g_CurrCamera.mProj;
    let SurfaceZ = DepthToCameraZ(SurfaceDepth, Proj);
    let RayZ = DepthToCameraZ(Position.z, Proj);
    let NDC = TexUVToNormalizedDeviceXY(Position.xy);
    let ViewRay = vec3<f32>((NDC.x - Proj[2][0]) / Proj[0][0], (NDC.y - Proj[2][1]) / Proj[1][1], 1.0);
    let Delta = RayZ - SurfaceZ;
    let Threshold = g_SSR.Attribs.DepthBufferThickness * (SurfaceZ + FLT_EPS);
    return Delta * Delta * dot(ViewRay, ViewRay) >= Threshold * Threshold;
}

// PROVENANCE.md DFX-69: whether a non-background depth cell faces away from the ray
// (dot(HitNormalWS, RayDirectionWS) > 0), which ValidateHit rejects. Passing through at the most
// detailed mip lets reflection rays over stepped geometry (e.g. horizontal voxel top faces)
// continue to the front-facing vertical step behind them instead of falling back to the sky.
fn IsBackFacingSurface(SurfaceDepth: f32, TexelCoords: vec2<i32>, RayDirectionWS: vec3<f32>) -> bool
{
    if (IsCurrentBackground(SurfaceDepth)) {
        return false;
    }
    return dot(LoadNormalWS(TexelCoords), RayDirectionWS) > 0.0;
}

// Requires origin and direction of the ray to be in screen space [0, 1] x [0, 1]
fn HierarchicalRaymarch(Origin: vec3<f32>, Direction: vec3<f32>, RayDirectionWS: vec3<f32>, ScreenSize: vec2<f32>, MostDetailedMip: i32, MaxTraversalIntersections: u32, ValidHit: ptr<function, bool>) -> vec3<f32>
{
    let InvDirection = vec3<f32>(
                    select(FLT_MAX, 1.0 / Direction.x, Direction.x != 0.0),
                    select(FLT_MAX, 1.0 / Direction.y, Direction.y != 0.0),
                    select(FLT_MAX, 1.0 / Direction.z, Direction.z != 0.0));
    let NegOriginInvDir = -Origin * InvDirection;

    // Start on mip with highest detail.
    var CurrentMip = MostDetailedMip;

    let MostDetailedMipResolution = GetMipResolution(MostDetailedMip);

    // Offset to the bounding boxes uv space to intersect the ray with the center of the next pixel.
    // This means we ever so slightly over shoot into the next region.
    var UVOffset = 0.005 * f32(1i << u32(MostDetailedMip)) / ScreenSize;
    UVOffset.x = select(UVOffset.x, -UVOffset.x, Direction.x < 0.0f);
    UVOffset.y = select(UVOffset.y, -UVOffset.y, Direction.y < 0.0f);

    // Offset applied depending on current mip resolution to move the boundary to the left/right upper/lower border depending on ray direction.
    var FloorOffset: vec2<f32>;
    FloorOffset.x = select(1.0f, 0.0f, Direction.x < 0.0f);
    FloorOffset.y = select(1.0f, 0.0f, Direction.y < 0.0f);

    // Initially advance ray to avoid immediate self intersections.
    var CurrentT: f32;
    var Position: vec3<f32>;
    InitialAdvanceRay(Origin, Direction, InvDirection, NegOriginInvDir, MostDetailedMipResolution.xy, MostDetailedMipResolution.zw, FloorOffset, UVOffset, &Position, &CurrentT);

    // DFX-52: the hierarchy's top mip, SSR_DEPTH_HIERARCHY_MAX_MIP (screen_space_reflection.rs)
    // or lower where the screen's longer side is under 64 pixels.
    let TopMip = i32(g_SSR.DepthHierarchyTopMip);

    // DFX-30: at most SSR_MAX_TRAVERSAL_INTERSECTIONS lookups.
    let MostIntersections = min(MaxTraversalIntersections, u32(SSR_MAX_TRAVERSAL_INTERSECTIONS));
    var Idx = 0u;
    while (Idx < MostIntersections && CurrentMip >= MostDetailedMip)
    {
        // DFX-22: stop at the viewport boundary before loading another tile.
        if (any(Position.xy < vec2<f32>(0.0)) || any(Position.xy >= vec2<f32>(1.0))) {
            break;
        }
        // DFX-26: stop at the far plane, where a ray can only miss, as AMD's
        // hybrid traversal does, instead of descending every mip there.
        // DFX-61: here a ray that a cell-boundary step carried to or past it.
        if (IsCurrentBackground(Position.z)) {
            break;
        }
        // DFX-54: as Godot does, per lookup; nearly every lookup changes the mip. DFX-70: read,
        // not measured or divided.
        let CurrentMipSize = GetMipResolution(CurrentMip);
        let CurrentMipResolution = CurrentMipSize.xy;
        let InvCurrentMipResolution = CurrentMipSize.zw;
        let CurrentMipPosition = CurrentMipResolution * Position.xy;
        let SurfaceDepth = LoadDepthHierarchy(vec2<i32>(CurrentMipPosition), CurrentMip);

        // DFX-18: as Godot's hierarchical SSR does, a ray behind the surface by more than the
        // thickness passes through to the next cell at the same mip instead of ending there.
        if (CurrentMip == MostDetailedMip && IsBehindSurfaceThickness(Position, SurfaceDepth))
        {
            var XYPlane = floor(CurrentMipPosition) + FloorOffset;
            XYPlane = XYPlane * InvCurrentMipResolution + UVOffset;
            let T = XYPlane * InvDirection.xy + NegOriginInvDir.xy;
            CurrentT = min(T.x, T.y);
            Position = Origin + CurrentT * Direction;
            Idx += 1u;
            continue;
        }

        let SkippedTile = AdvanceRay(Origin, Direction, InvDirection, NegOriginInvDir, CurrentMipPosition, InvCurrentMipResolution, FloorOffset, UVOffset, SurfaceDepth, &Position, &CurrentT);

        // DFX-61: a cell that holds only background is the far plane; a ray stopped at it rather
        // than at the cell's edge reached the plane (DFX-26). Its depth there is the far plane's
        // up to rounding, which DFX-48 must read as background.
        if (!SkippedTile && IsCurrentBackground(SurfaceDepth)) {
            Position.z = DepthFarPlane;
            break;
        }

        // If the ray would terminate at the most detailed mip on a back-facing surface that
        // ValidateHit rejects (whether entering from in front or behind), step past this cell
        // instead of ending on a guaranteed miss.
        if (!SkippedTile && CurrentMip == MostDetailedMip && IsBackFacingSurface(SurfaceDepth, vec2<i32>(ScreenSize * Position.xy), RayDirectionWS))
        {
            var XYPlane = floor(CurrentMipPosition) + FloorOffset;
            XYPlane = XYPlane * InvCurrentMipResolution + UVOffset;
            let T = XYPlane * InvDirection.xy + NegOriginInvDir.xy;
            CurrentT = min(T.x, T.y);
            Position = Origin + CurrentT * Direction;
            Idx += 1u;
            continue;
        }

        // Don't increase mip further than this because we did not generate it
        let NextMipIsOutOfRange = SkippedTile && (CurrentMip >= TopMip);
        if (!NextMipIsOutOfRange)
        {
            CurrentMip += select(-1, 1, SkippedTile);
        }

        Idx += 1u;
    }

    // DFX-38: only a ray that descended below the most detailed mip hit; one that ran out of
    // lookups reports a miss (AR-12), as do the early exits above.
    *ValidHit = CurrentMip < MostDetailedMip;

    return Position;
}

fn CalculateEdgeVignette(Hit: vec2<f32>, ScreenSize: vec2<f32>) -> f32
{
    let FOV = 0.05 * vec2<f32>(ScreenSize.y / ScreenSize.x, 1.0);
    let Border = smoothstep(vec2<f32>(0.0f, 0.0f), FOV, Hit.xy) * (1.0 - smoothstep(vec2<f32>(1.0f, 1.0f) - FOV, vec2<f32>(1.0f, 1.0f), Hit.xy));
    return Border.x * Border.y;
}

// DFX-70: `SurfaceDepth` receives the most detailed depth at the hit's texel, which a hit of
// non-zero confidence has loaded, for SourceHistoryWeight.
#if SSR_OPTION_PREVIOUS_FRAME
fn ValidateHit(Hit: vec3<f32>, HitPrev: vec2<f32>, ScreenCoordUV: vec2<f32>, ReceiverNormalWS: vec3<f32>, RayDirectionWS: vec3<f32>, ScreenSize: vec2<f32>, DepthBufferThickness: f32, SurfaceDepthOut: ptr<function, f32>) -> f32
#else
fn ValidateHit(Hit: vec3<f32>, ScreenCoordUV: vec2<f32>, ReceiverNormalWS: vec3<f32>, RayDirectionWS: vec3<f32>, ScreenSize: vec2<f32>, DepthBufferThickness: f32, SurfaceDepthOut: ptr<function, f32>) -> f32
#endif
{
    // Reject hits outside the view frustum
    if (Hit.x < 0.0f || Hit.y < 0.0f || Hit.x > 1.0f || Hit.y > 1.0f) {
        return 0.0;
    }

    // Never self-reflect the origin texel itself.
    let OriginTexel = vec2<i32>(ScreenSize * ScreenCoordUV);
    let TexelCoords = vec2<i32>(ScreenSize * Hit.xy);
    if (all(TexelCoords == OriginTexel)) {
        return 0.0;
    }

    // Don't lookup radiance from the background.
    let SurfaceDepth = HlslLoadDepth(g_TextureDepth, TexelCoords, 0);
    *SurfaceDepthOut = SurfaceDepth;

    if (IsCurrentBackground(SurfaceDepth)) {
        return 0.0;
    }

    // We check if we hit the surface from the back, these should be rejected.
    let HitNormalWS = LoadNormalWS(TexelCoords);
    if (dot(HitNormalWS, RayDirectionWS) > 0.0) {
        return 0.0;
    }

    // PROVENANCE.md DFX-69: reject near-origin hits only on the same plane to avoid immediate
    // self-reflection, while keeping genuine contact reflections against adjacent angled surfaces
    // (such as a vertical or sloped shore wall meeting horizontal water).
    let ManhattanDist = abs(Hit.xy - ScreenCoordUV);
    if (ManhattanDist.x < (2.0f / ScreenSize.x) && ManhattanDist.y < (2.0f / ScreenSize.y)
        && dot(HitNormalWS, ReceiverNormalWS) > 0.9) {
        return 0.0;
    }

    let SurfaceVS = ScreenXYDepthToViewSpace(vec3<f32>(Hit.xy, SurfaceDepth), cbCameraAttribs.g_CurrCamera.mProj);
    let HitVS = ScreenXYDepthToViewSpace(Hit, cbCameraAttribs.g_CurrCamera.mProj);
    let Distance = distance(SurfaceVS, HitVS);

    // Fade out hits near the screen borders
#if SSR_OPTION_PREVIOUS_FRAME
    let Vignette = min(CalculateEdgeVignette(HitPrev.xy, ScreenSize), CalculateEdgeVignette(Hit.xy, ScreenSize));
#else
    let Vignette = CalculateEdgeVignette(Hit.xy, ScreenSize);
#endif

    // We accept all hits that are within a reasonable minimum screen-space distance below the surface.
    // Add constant in linear space to avoid growing of the reflections towards the reflected objects.
    var Confidence = 1.0f - smoothstep(0.0f, DepthBufferThickness, Distance * (1.0 / (SurfaceVS.z + FLT_EPS)));
    Confidence *= Confidence;

    return Vignette * Confidence;
}

fn SmithGGXSampleVisibleNormalHemisphere(View: vec3<f32>, Alpha: f32, Xi: vec2<f32>) -> vec3<f32>
{
    return SmithGGXSampleVisibleNormalSC(View, Alpha, Alpha, Xi.x, Xi.y);
}

fn SampleReflectionVector(View: vec3<f32>, Normal: vec3<f32>, Roughness: f32, PixelCoord: vec2<i32>) -> vec4<f32>
{
    let AlphaRoughness = Roughness * Roughness;
    // DFX-20, DFX-40: at full bias or delta roughness, MicroNormalTS is (0, 0, 1),
    // so the reflected ray is reflect(-View, Normal) directly without loading blue
    // noise or constructing a tangent basis.
    if (g_SSR.Attribs.GGXImportanceSampleBias >= 1.0 || AlphaRoughness <= 0.0) {
        let NdotV = dot(View, Normal);
        let D = NormalDistribution_GGX(1.0, AlphaRoughness);
        let G1 = SmithGGXMasking(NdotV, AlphaRoughness);
        let PDF = G1 * D / (4.0 * NdotV + FLT_EPS);
        return vec4<f32>(reflect(-View, Normal), PDF);
    }

    let N = Normal;
    let T = normalize(cross(N, select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(N.y) > 0.5)));
    let B = cross(T, N);
    let TangentToWorld = MatrixFromRows_f3(T, B, N);

    var Xi = LoadRandomVector2D(PixelCoord);
    // DFX-40: the noise is generated below 1 ((255 + 0.5) / 256), but its unorm storage rounds that
    // to 1, where the sampler's cap shrinks to a point opposite the view and can sum to zero.
    Xi.y = mix(min(Xi.y, 255.5 / 256.0), 0.0, g_SSR.Attribs.GGXImportanceSampleBias);

    let ViewDirTS = View * TangentToWorld;
    let MicroNormalTS = SmithGGXSampleVisibleNormalHemisphere(ViewDirTS, AlphaRoughness, Xi);
    let SampleDirTS = reflect(-ViewDirTS, MicroNormalTS);

    // Normal sampled with PDF: Dv(Ne) / (4 * dot(Ve, Ne))
    // Dv(Ne) = G1(Ve) * max(0, dot(Ve, Ne)) * D(Ne) / Ve.z
    let NdotV = ViewDirTS.z;
    let NdotH = MicroNormalTS.z;

    let D = NormalDistribution_GGX(NdotH, AlphaRoughness);
    let G1 = SmithGGXMasking(NdotV, AlphaRoughness);
    let PDF = G1 * D / (4.0 * NdotV + FLT_EPS);
    return vec4<f32>(TangentToWorld * SampleDirTS, PDF);
}

// The zero radiance and ray the pass writes where it does not trace.
fn Miss() -> TracedRay
{
    return TracedRay(vec4<f32>(0.0), vec4<f32>(0.0), 0.0);
}

#if SSR_OPTION_HALF_RESOLUTION
fn HalfResolutionPosition(Block: vec2<f32>, SampleIdx: u32) -> vec2<f32>
{
    // DFX-45: a one-pixel side traces its pixel inside the frame.
    return min(2.0 * floor(Block) + vec2<f32>(f32(SampleIdx & 1u), f32(SampleIdx >> 1u)) + 0.5, cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy - 0.5);
}

fn SelectReflectiveHalfResolutionPixel(Block: vec2<f32>) -> vec2<f32>
{
    let Preferred = ComputeHalfResolutionOffset(vec2<u32>(Block));
    // DFX-58: at most the quad's four pixels are considered, once each.
    const SSR_HALF_RESOLUTION_QUAD_PIXELS: u32 = 4u;
    for (var Offset = 0u; Offset < SSR_HALF_RESOLUTION_QUAD_PIXELS; Offset++) {
        let Position = HalfResolutionPosition(Block, (Preferred + Offset) & 3u);
        let Pixel = vec2<i32>(Position);
        if (IsMaskedReflectionSample(LoadMask(Pixel))) {
            return Position;
        }
    }
    // A listed tile holds quads without an eligible pixel, for which the
    // intersection reports a miss.
    return HalfResolutionPosition(Block, Preferred);
}
#endif

// The tracer knows the exact source texel, including on a coarse receiver grid.
// Validate its previous visibility independently of the reflector's depth.
// `SourceDepth` is the texel's most detailed depth, which ValidateHit loaded (DFX-70),
// and `MotionRaw` is the source pixel's already-loaded motion vector.
fn SourceHistoryWeight(Pixel: vec2<i32>, SourceDepth: f32, MotionRaw: vec4<f32>, ReceiverWS: vec3<f32>, Normal: vec3<f32>) -> f32
{
    let Curr = cbCameraAttribs.g_CurrCamera;
    let Prev = cbCameraAttribs.g_PrevCamera;
    let Center = vec2<f32>(Pixel) + 0.5;
    let Motion = NdcMotion(MotionRaw);
    let OldPixel = PreviousMotionPixel(Center, Motion.xy);
    if (!IsInsideScreen_f2(OldPixel, Prev.f4ViewportSize.xy)) { return 0.0; }
    let SourceWS = InvProjectPosition(vec3<f32>(Center * Curr.f4ViewportSize.zw, SourceDepth), Curr.mViewProjInv);
    // W certifies depth motion only. Retain measured XY and fall back to the
    // camera-only previous Z when the source supplies no valid depth motion.
    let ExpectedZ = select((Prev.mView * vec4<f32>(SourceWS, 1.0)).z,
                           DepthToCameraZ(SourceDepth, Curr.mProj) + Motion.z, Motion.w > 0.0);
    if (!(Prev.mProj[2][3] * ExpectedZ + Prev.mProj[3][3] > 0.0)) { return 0.0; }
    if (!PreviousSourceDepthAgrees(g_TexturePreviousDepth, OldPixel, ExpectedZ)) { return 0.0; }

    let OldSourceWS = InvProjectPosition(vec3<f32>(OldPixel * Prev.f4ViewportSize.zw, CameraZToDepth(ExpectedZ, Prev.mProj)), Prev.mViewProjInv);
    let ImageWS = ReceiverWS + reflect(SourceWS - ReceiverWS, Normal);
    return VirtualImageOverlap(ImageWS, reflect(OldSourceWS - SourceWS, Normal), vec2<f32>(0.0));
}

// Traces the ray of texel `Ray` of the ray textures.
fn TraceRay(Ray: vec2<i32>) -> TracedRay
{
#if SSR_OPTION_HALF_RESOLUTION
    let Position = SelectReflectiveHalfResolutionPixel(vec2<f32>(Ray) + 0.5);
#else
    let Position = vec2<f32>(Ray) + 0.5;
#endif
    let Mask = LoadMask(vec2<i32>(Position));
    if (!IsMaskedReflectionSample(Mask)) {
        return Miss();
    }

    let ScreenCoordUV = Position * cbCameraAttribs.g_CurrCamera.f4ViewportSize.zw;
    let NormalWS = LoadNormalWS(vec2<i32>(Position));
    // PROVENANCE.md DFX-52: a normal that is not unit length, outside the input contract, has
    // no tangent frame to sample a reflection from (a zero normal's is NaN); it reports a miss.
    if (!(abs(dot(NormalWS, NormalWS) - 1.0) <= SSR_NORMAL_LENGTH_SQ_TOLERANCE)) {
        return Miss();
    }
    let NormalVS = (cbCameraAttribs.g_CurrCamera.mView * vec4<f32>(NormalWS, 0.0)).xyz;
    let Roughness = Mask.r;

    let IsMirror = IsMirrorReflection(Roughness);
    let MostDetailedMip = select(i32(g_SSR.Attribs.MostDetailedMip), 0, IsMirror);
    let MipResolution = GetMipResolution(MostDetailedMip).xy;

    let RayOriginSS = vec3<f32>(ScreenCoordUV, LoadDepthHierarchy(vec2<i32>(ScreenCoordUV * MipResolution), MostDetailedMip));
    let RayOriginVS = ScreenXYDepthToViewSpace(RayOriginSS, cbCameraAttribs.g_CurrCamera.mProj);

    let RayDirectionVS = SampleReflectionVector(-normalize(RayOriginVS), NormalVS, Roughness, Ray);
    let RayDirectionSS = ProjectDirection(RayOriginVS, RayDirectionVS.xyz, RayOriginSS, cbCameraAttribs.g_CurrCamera.mProj, cbCameraAttribs.g_CurrCamera.fNearPlaneZ);
    let RayDirectionWS = (cbCameraAttribs.g_CurrCamera.mViewInv * vec4<f32>(RayDirectionVS.xyz, 0.0)).xyz;

    var ValidHit = false;
    let SurfaceHitSS = HierarchicalRaymarch(RayOriginSS, RayDirectionSS, RayDirectionWS, cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy, MostDetailedMip, g_SSR.Attribs.MaxTraversalIntersections, &ValidHit);
    let SurfaceHitVS = ScreenXYDepthToViewSpace(SurfaceHitSS, cbCameraAttribs.g_CurrCamera.mProj);

    var SourceDepth = 0.0;
    var Confidence = 0.0;
    var ReflectionRadiance = vec3<f32>(0.0, 0.0, 0.0);
    var SourcePixel = vec2<i32>(0);
    var SourceMotionRaw = vec4<f32>(0.0);
    if (ValidHit) {
        SourcePixel = vec2<i32>(cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy * SurfaceHitSS.xy);
#if SSR_OPTION_PREVIOUS_FRAME
        SourceMotionRaw = HlslLoad(g_TextureMotion, SourcePixel, 0);
        let Motion = NdcMotion(SourceMotionRaw).xy * F3NDC_XYZ_TO_UVD_SCALE.xy;
        let SurfaceHitSSPrev = SurfaceHitSS.xy - Motion;
        Confidence = ValidateHit(SurfaceHitSS, SurfaceHitSSPrev, ScreenCoordUV, NormalWS, RayDirectionWS, cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy, g_SSR.Attribs.DepthBufferThickness, &SourceDepth);
        if (Confidence > 0.0) {
            ReflectionRadiance = LoadRadiance(vec2<i32>(cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy * SurfaceHitSSPrev));
        }
#else
        Confidence = ValidateHit(SurfaceHitSS, ScreenCoordUV, NormalWS, RayDirectionWS, cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy, g_SSR.Attribs.DepthBufferThickness, &SourceDepth);
        if (Confidence > 0.0) {
            SourceMotionRaw = HlslLoad(g_TextureMotion, SourcePixel, 0);
            ReflectionRadiance = LoadRadiance(SourcePixel);
        }
#endif
    }

    //TODO: Try to store inverse RayDirectionWS for more accuracy.
    var Output: TracedRay;
    Output.SourceMotionDisagreement = 0.0;
    if (Confidence > 0.0) {
        let ReceiverWS = (cbCameraAttribs.g_CurrCamera.mViewInv * vec4<f32>(RayOriginVS, 1.0)).xyz;
        Output.SourceMotionDisagreement = 1.0 - SourceHistoryWeight(SourcePixel, SourceDepth, SourceMotionRaw, ReceiverWS, normalize(NormalWS));
    }
    // DFX-17: radiance premultiplied by confidence, so averages of hits and misses keep both consistent.
    Output.Specular = vec4<f32>(ReflectionRadiance * Confidence, Confidence);
    // PROVENANCE.md DFX-48: a ray that ends at or past the far plane, by the DFX-26 exit's
    // threshold, left through it. The initial advance and the DFX-18 pass-through step to a
    // cell boundary without bounding depth, so it may end well past the plane, where its
    // distance is infinite, NaN or finite but meaningless. It is stored HALF_MAX long, as far
    // as RGBA16F holds, along its direction; a longer ray before the plane is clamped to that.
    let RayLength = distance(SurfaceHitVS, RayOriginVS);
    let StoredLength = select(min(RayLength, HALF_MAX), HALF_MAX, IsCurrentBackground(SurfaceHitSS.z));
    // DFX-60: a sharp GGX lobe at grazing incidence exceeds RGBA16F's finite range.
    // Clamp before conversion so reconstruction never divides by an infinite PDF.
    Output.DirectionPDF = vec4<f32>(RayDirectionWS * StoredLength, min(RayDirectionVS.w, HALF_MAX));
    return Output;
}

fn MarkDenoiserTileHit(TileIdx: u32)
{
    if (atomicLoad(&g_TileHits[TileIdx]) == 0u) {
        atomicStore(&g_TileHits[TileIdx], 1u);
    }
}

// Dispatched over the listed tiles of rays; the mask pass keeps the rays of
// every other tile zero. Records per-denoiser-tile hit presence directly with
// zero workgroup barriers so short-ray waves exit without stalling on 64-step
// sibling waves.
@compute @workgroup_size(SSR_TILE_SIZE, SSR_TILE_SIZE)
fn ComputeIntersectionCS(@builtin(workgroup_id) WorkGroup: vec3<u32>,
                         @builtin(local_invocation_id) Local: vec3<u32>)
{
    let Tile = LoadListedTile(WorkGroup);
    let Ray = Tile.Origin + vec2<i32>(Local.xy);
    let RaySize = textureDimensions(g_OutputRadiance);
    if (!Tile.Active || any(Ray >= vec2<i32>(RaySize))) {
        return;
    }
    let Output = TraceRay(Ray);
    textureStore(g_OutputRadiance, Ray, Output.Specular);
    textureStore(g_OutputRayDirectionPDF, Ray, Output.DirectionPDF);
    if (Output.Specular.a > 0.0) {
        textureStore(g_OutputSourceMotionDisagreement, Ray, vec4<f32>(Output.SourceMotionDisagreement));
        let ScreenSize = vec2<u32>(cbCameraAttribs.g_CurrCamera.f4ViewportSize.xy);
        let Tiles = (ScreenSize + vec2<u32>(SSR_TILE_SIZE - 1u)) / u32(SSR_TILE_SIZE);
#if SSR_OPTION_HALF_RESOLUTION
        let DenoiserTile = vec2<u32>(Ray) / (u32(SSR_TILE_SIZE) / 2u);
        if (all(DenoiserTile < Tiles)) {
            MarkDenoiserTileHit(DenoiserTile.y * Tiles.x + DenoiserTile.x);
            let SpillX = (DenoiserTile.x + 1u < Tiles.x) && ((DenoiserTile.x + 1u) * (u32(SSR_TILE_SIZE) / 2u) >= RaySize.x);
            let SpillY = (DenoiserTile.y + 1u < Tiles.y) && ((DenoiserTile.y + 1u) * (u32(SSR_TILE_SIZE) / 2u) >= RaySize.y);
            if (SpillX) {
                MarkDenoiserTileHit(DenoiserTile.y * Tiles.x + (DenoiserTile.x + 1u));
            }
            if (SpillY) {
                MarkDenoiserTileHit((DenoiserTile.y + 1u) * Tiles.x + DenoiserTile.x);
            }
            if (SpillX && SpillY) {
                MarkDenoiserTileHit((DenoiserTile.y + 1u) * Tiles.x + (DenoiserTile.x + 1u));
            }
        }
#else
        let DenoiserTile = vec2<u32>(Tile.Origin / SSR_TILE_SIZE);
        MarkDenoiserTileHit(DenoiserTile.y * Tiles.x + DenoiserTile.x);
#endif
    }
}
