// Diagnostic layer switches and shared material feature overrides of surface
// shading, set per pipeline; default true outside specialized pipelines.
override instance_emission_enabled:bool=true;
override normal_maps_enabled:bool=true;
override bump_maps_enabled:bool=true;
// Whether the scene holds a clearcoat material or `may_coat` custom shader
// (`LitConstants::clearcoat`). Shared by raster material sampling (including
// masked casters, which leave the default true) and lit/ray shading.
override clearcoat_enabled:bool=true;
