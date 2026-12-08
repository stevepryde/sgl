// MaterialX 2D gradient noise's hash, translated from Three.js mx_noise.js
// (MIT), which the vertex stage seeds each billboard's noise with (mist.wgsl).
fn rotate(x:u32,k:u32)->u32 {return (x<<k)|(x>>(32u-k));}
fn hash_final(aa:u32,bb:u32,cc:u32)->u32 {
 var a=aa;var b=bb;var c=cc;
 c=(c^b)-rotate(b,14u);a=(a^c)-rotate(c,11u);b=(b^a)-rotate(a,25u);
 c=(c^b)-rotate(b,16u);a=(a^c)-rotate(c,4u);b=(b^a)-rotate(a,14u);
 return (c^b)-rotate(b,24u);
}
// The noise: a table of that gradient noise (stages/transparent/mist.rs,
// `noise_table`), read bilinearly, where every pixel evaluated twelve
// lattice hashes (D-174). Its lattice repeats every MIST_NOISE_PERIOD
// cells, more than the finest octave spans of a billboard, and the table
// holds MIST_NOISE_TEXELS texels a side, sixteen a cell, texel (i, j) the
// noise at lattice point (i, j) / 16, from -1 to 1 as 0 to 1.
const MIST_NOISE_PERIOD:f32=32.;
const MIST_NOISE_TEXELS:f32=512.;
@group(1) @binding(0) var mist_noise:texture_2d<f32>;
@group(1) @binding(1) var mist_noise_sampler:sampler;
fn noise2(p:vec2<f32>)->f32 {
 return textureSampleLevel(mist_noise,mist_noise_sampler,p/MIST_NOISE_PERIOD+vec2(.5/MIST_NOISE_TEXELS),0.).r*2.-1.;
}

/*
The MIT License

Copyright © 2010-2026 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/
