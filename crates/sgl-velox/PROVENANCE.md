# Source and licence

The GPU renderer and the Thalassa capture host are adapted from Steve
Pryde's Velox `src/bin/thalassa_velox`, revision
`3165a95ca57260fffd3559755452ae7ca1cea403` (MIT OR Apache-2.0). This port also
includes the subsequent local changes to forward and ocean depth, centroid
interpolation, finite light and bloom math, underwater shafts and BT.709
capture. The source retains Velox's FastGTAO, local exposure in the bloom
pyramid and AgX approximation. Only this renderer was ported.

The noise, cloud, ripple and caustic functions in `src/shaders/weather.wgsl`
and the example's world, style, camera and particle code originate in Steve
Pryde's MIT-licensed sgl-tech Thalassa Sanctum at
`e54a88d077ed53481c57767fc363ab71a90182237b7dca6ab2026fa2ebb57d97`.
The game supplies the GLBs and soundtrack separately.

Both source trees carry the same [MIT notice](LICENSE-upstream), retained
locally and included in the package notices. No other checkout or network
access is required to build the renderer.

SGL separates the retained renderer from the native capture host, takes
scene data and style functions from the caller, shares material bindings,
bounds shader loops, caches device resources and encodes into a supplied
target. Readback, timing resolution and movie encoding belong to the example.
