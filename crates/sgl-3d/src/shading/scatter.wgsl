// Godot ed1daf0bf001b61586d9930840f2f1394092c079 MultiMesh rows,
// servers/rendering/renderer_rd/storage_rd/mesh_storage.cpp (MIT).
// Distance fade adapted from Wicked Engine 4323a33c94d021d45404adaf863e9b01673ab365
// WickedEngine/shaders/hairparticleVS.hlsl (MIT). D-253 uses geometric scale.
struct ScatterStorage {
 split:u32, chunks:u32, fade:vec2<f32>,
 words:array<vec4<f32>>,
}
struct ScatterRecord {
 rows:array<vec4<f32>,3>, shader_data:vec4<f32>,
}
// A u32-addressed chunk table needs at most 32 binary-search halvings.
const SCATTER_CHUNK_SEARCH_STEPS:u32=32u;
fn scatter_chunk(i:u32)->u32{
 var lo=0u;
 var hi=scatter.chunks;
 for(var step=0u;step<SCATTER_CHUNK_SEARCH_STEPS;step++){
  if lo+1u>=hi {break;}
  let mid=lo+(hi-lo)/2u;
  if i<bitcast<u32>(scatter.words[5u*mid].w) {hi=mid;}else{lo=mid;}
 }
 return lo;
}
fn scatter_record(i:u32)->ScatterRecord{
 let at=5u*scatter.chunks+4u*i;
 return ScatterRecord(array(scatter.words[at],scatter.words[at+1u],scatter.words[at+2u]),scatter.words[at+3u]);
}
// Pure-u32 normalized 27-bit term (MSB at bit 26, value = mant * 2^(exp - 26)).
// Initial f32 values occupy bits 26..3, leaving 3 exact LSBs so up to 3 close
// opposite-sign reductions never lose a bit.
struct ScatterTerm { mant:u32, exp:i32, neg:bool, }
fn unpack_term(v:f32)->ScatterTerm{
 let u=bitcast<u32>(v);
 let mag=u&0x7fffffffu;
 if mag==0u {return ScatterTerm(0u,-10000,false);}
 let neg=(u>>31u)!=0u;
 let exp=i32(mag>>23u);
 let frac=mag&0x7fffffu;
 if exp==0 {
  let lead=firstLeadingBit(frac);
  return ScatterTerm(frac<<(26u-lead),i32(lead)-149,neg);
 }
 return ScatterTerm((0x800000u|frac)<<3u,exp-127,neg);
}
fn term_gt(a:ScatterTerm,b:ScatterTerm)->bool{
 if a.mant==0u {return false;}
 if b.mant==0u {return true;}
 if a.exp!=b.exp {return a.exp>b.exp;}
 return a.mant>b.mant;
}
fn sort4(t:array<ScatterTerm,4>)->array<ScatterTerm,4>{
 var a=t;
 if term_gt(a[1],a[0]) {let tmp=a[0];a[0]=a[1];a[1]=tmp;}
 if term_gt(a[3],a[2]) {let tmp=a[2];a[2]=a[3];a[3]=tmp;}
 if term_gt(a[2],a[0]) {let tmp=a[0];a[0]=a[2];a[2]=tmp;}
 if term_gt(a[3],a[1]) {let tmp=a[1];a[1]=a[3];a[3]=tmp;}
 if term_gt(a[2],a[1]) {let tmp=a[1];a[1]=a[2];a[2]=tmp;}
 return a;
}
// Exact subtraction for |a| >= |b| > 0, opposite signs, a.exp - b.exp <= 1.
fn sub_close(a:ScatterTerm,b:ScatterTerm)->ScatterTerm{
 let d=a.exp-b.exp;
 var diff=0u;
 if d==0 {diff=a.mant-b.mant;}else{diff=(a.mant<<1u)-b.mant;}
 if diff==0u {return ScatterTerm(0u,-10000,false);}
 let lead=firstLeadingBit(diff);
 let new_exp=a.exp-select(27,26,d==0)+i32(lead);
 var new_mant=0u;
 if lead<=26u {
  new_mant=diff<<(26u-lead);
 }else{
  new_mant=diff>>1u;
 }
 return ScatterTerm(new_mant,new_exp,a.neg);
}
fn u64_add(a:vec2<u32>,b:vec2<u32>)->vec2<u32>{
 let lo=a.x+b.x;
 return vec2(lo,a.y+b.y+select(0u,1u,lo<a.x));
}
fn u64_sub(a:vec2<u32>,b:vec2<u32>)->vec2<u32>{
 return vec2(a.x-b.x,a.y-b.y-select(0u,1u,a.x<b.x));
}
fn u64_shl(v:u32,s:u32)->vec2<u32>{
 if s==0u {return vec2(v,0u);}
 if s<32u {return vec2(v<<s,v>>(32u-s));}
 return vec2(0u,v<<(s-32u));
}
struct ShrRes { val:vec2<u32>, dropped:bool, }
fn u64_shr_low(v:u32,s:u32)->ShrRes{
 if s>=32u {return ShrRes(vec2(0u,0u),v!=0u);}
 let mask=(1u<<s)-1u;
 return ShrRes(vec2(v>>s,0u),(v&mask)!=0u);
}
// Round-to-nearest-even right shift of (mag, sticky) by sh >= 35.
fn u64_round_shr_hi(mag:vec2<u32>,sticky:bool,sh:u32)->u32{
 if sh>=64u {return 0u;}
 let hk=sh-33u;
 var q=mag.y>>(sh-32u);
 let half=((mag.y>>hk)&1u)!=0u;
 var below=sticky||(mag.x!=0u);
 if hk>0u {
  below=below||((mag.y&((1u<<hk)-1u))!=0u);
 }
 if half&&(below||((q&1u)==1u)) {q+=1u;}
 return q;
}
fn unpack_tail(bits:u32,shift:u32)->i32{
 let c=(bits>>shift)&3u;
 if c==1u {return 1;}
 if c==2u {return -1;}
 return 0;
}
// Exact single-rounded IEEE-754 sum RN(off + hi + lo + lo2 + eps * tail) in
// pure u32 arithmetic. Immune to WGSL reassociation, double rounding, and FTZ.
fn scatter_add_tail(off:f32,hi:f32,lo:f32,lo2:f32,tail:i32)->f32{
 var t=sort4(array(unpack_term(off),unpack_term(hi),unpack_term(lo),unpack_term(lo2)));
 // At most 3 close-exponent opposite-sign reductions eliminate all cancellation.
 for(var step=0u;step<3u;step++){
  var changed=false;
  for(var idx=0u;idx<3u;idx++){
   let a=t[idx];
   let b=t[idx+1u];
   if a.mant!=0u && b.mant!=0u && a.neg!=b.neg && (a.exp-b.exp)<=1 {
    t[idx]=sub_close(a,b);
    t[idx+1u]=ScatterTerm(0u,-10000,false);
    t=sort4(t);
    changed=true;
    break;
   }
  }
  if !changed {break;}
 }
 if t[0].mant==0u {return 0.;}
 // Place t[0] with MSB at bit 60 (34 bits below LSB of 27-bit mantissa).
 // Since remaining opposite-sign pairs differ by >= 2 exponents and at most
 // one pair can sit near e0, bit-length of acc stays strictly in 59..=62.
 let e0=t[0].exp;
 var acc=u64_shl(t[0].mant,34u);
 let acc_neg=t[0].neg;
 var rem_sign=0;
 for(var k=1u;k<4u;k++){
  let tk=t[k];
  if tk.mant==0u {continue;}
  let diff_e=u32(e0-tk.exp);
  var val=vec2(0u,0u);
  var dropped=false;
  if diff_e<=34u {
   val=u64_shl(tk.mant,34u-diff_e);
  }else{
   let r=u64_shr_low(tk.mant,diff_e-34u);
   val=r.val;
   dropped=r.dropped;
  }
  if tk.neg==acc_neg {
   acc=u64_add(acc,val);
  }else{
   acc=u64_sub(acc,val);
  }
  if dropped && rem_sign==0 {
   rem_sign=select(1,-1,tk.neg);
  }
 }
 if tail!=0 && rem_sign==0 {rem_sign=tail;}
 var sticky=false;
 if rem_sign!=0 {
  if (rem_sign<0)==acc_neg {
   sticky=true;
  }else{
   acc=u64_sub(acc,vec2(1u,0u));
   sticky=true;
  }
 }
 if acc.y==0u && acc.x==0u {return 0.;}
 let bl=33u+firstLeadingBit(acc.y);
 var res_exp=e0-60+i32(bl)-1;
 let sign_bit=select(0u,0x80000000u,acc_neg);
 if res_exp<-126 {
  let sub_shift=u32(i32(bl)-24+(-126-res_exp));
  let q=u64_round_shr_hi(acc,sticky,sub_shift);
  if q==0u {return 0.;}
  return bitcast<f32>(sign_bit|q);
 }
 var q=u64_round_shr_hi(acc,sticky,bl-24u);
 if q>=0x1000000u {
  q>>=1u;
  res_exp+=1;
 }
 if res_exp>127 {return bitcast<f32>(sign_bit|0x7f7fffffu);}
 return bitcast<f32>(sign_bit|(u32(res_exp+127)<<23u)|(q&0x7fffffu));
}
fn scatter_add_tail3(off:vec3<f32>,hi:vec3<f32>,lo:vec3<f32>,lo2:vec3<f32>,tail_bits:u32)->vec3<f32>{
 return vec3(
  scatter_add_tail(off.x,hi.x,lo.x,lo2.x,unpack_tail(tail_bits,0u)),
  scatter_add_tail(off.y,hi.y,lo.y,lo2.y,unpack_tail(tail_bits,2u)),
  scatter_add_tail(off.z,hi.z,lo.z,lo2.z,unpack_tail(tail_bits,4u)),
 );
}
fn scatter_pose(i:u32)->mat4x4<f32>{
 let r=scatter_record(i);
 var model=transpose(mat4x4(r.rows[0],r.rows[1],r.rows[2],vec4(0.,0.,0.,1.)));
 let chunk=5u*scatter_chunk(i);
 let off=vec3(r.rows[0].w,r.rows[1].w,r.rows[2].w);
 model[3]=vec4(scatter_add_tail3(off,scatter.words[chunk].xyz,scatter.words[chunk+3u].xyz,scatter.words[chunk+4u].xyz,bitcast<u32>(scatter.words[chunk+3u].w)),1.);
 return model;
}
fn f32_mag(x:f32)->u32{return bitcast<u32>(x)&0x7fffffffu;}
fn f32_ord(x:f32)->u32{
 let u=bitcast<u32>(x);
 return select(u|0x80000000u,~u,(u&0x80000000u)!=0u);
}
fn f32_clamp_exact(x:f32,lo:f32,hi:f32)->f32{
 let ox=f32_ord(x);
 if ox<f32_ord(lo) {return lo;}
 if ox>f32_ord(hi) {return hi;}
 return x;
}
fn f32_step_up(x:f32)->f32{
 let u=bitcast<u32>(x);
 if (u&0x7fffffffu)==0u {return bitcast<f32>(1u);}
 if (u&0x80000000u)==0u {
  if u>=0x7f7fffffu {return bitcast<f32>(0x7f7fffffu);}
  return bitcast<f32>(u+1u);
 }
 return bitcast<f32>(u-1u);
}
fn f32_step_down(x:f32)->f32{
 let u=bitcast<u32>(x);
 if (u&0x7fffffffu)==0u {return bitcast<f32>(0x80000001u);}
 if (u&0x80000000u)!=0u {
  if (u&0x7fffffffu)>=0x7f7fffffu {return bitcast<f32>(0xff7fffffu);}
  return bitcast<f32>(u+1u);
 }
 return bitcast<f32>(u-1u);
}
fn f32_step_up3(v:vec3<f32>)->vec3<f32>{
 return vec3(f32_step_up(v.x),f32_step_up(v.y),f32_step_up(v.z));
}
fn f32_step_down3(v:vec3<f32>)->vec3<f32>{
 return vec3(f32_step_down(v.x),f32_step_down(v.y),f32_step_down(v.z));
}
// 576-bit signed fixed-point accumulator (18 u32 words, LSB = 2^-298).
// Covers every exact sum/difference of products of finite f32s with zero
// rounding, overflow, underflow, or subnormal FTZ loss.
const SCATTER_SQ_WORDS:u32=18u;
const SCATTER_ISQRT_STEPS:u32=32u;
struct ExactF { mant:u32, shift:u32, neg:bool, }
fn unpack_exact(v:f32)->ExactF{
 let u=bitcast<u32>(v);
 let mag=u&0x7fffffffu;
 if mag==0u {return ExactF(0u,0u,false);}
 let neg=(u>>31u)!=0u;
 let exp=mag>>23u;
 let frac=mag&0x7fffffu;
 if exp==0u {return ExactF(frac,0u,neg);}
 return ExactF(0x800000u|frac,exp-1u,neg);
}
fn mul24(a:u32,b:u32)->vec2<u32>{
 let a0=a&0xffffu;
 let a1=a>>16u;
 let b0=b&0xffffu;
 let b1=b>>16u;
 let p00=a0*b0;
 let p01=a0*b1;
 let p10=a1*b0;
 let p11=a1*b1;
 let mid=p01+p10;
 let mid_c=select(0u,1u,mid<p01);
 let lo=p00+(mid<<16u);
 let lo_c=select(0u,1u,lo<p00);
 let hi=p11+(mid>>16u)+(mid_c<<16u)+lo_c;
 return vec2(lo,hi);
}
fn add_prod_576(acc:ptr<function,array<u32,18>>,a:f32,b:f32,extra_shift:u32,neg_term:bool){
 let ea=unpack_exact(a);
 let eb=unpack_exact(b);
 if ea.mant==0u || eb.mant==0u {return;}
 let neg=(ea.neg!=eb.neg)!=neg_term;
 let p=mul24(ea.mant,eb.mant);
 let sh=ea.shift+eb.shift+extra_shift;
 let w=sh>>5u;
 let bit=sh&31u;
 var v=array(p.x,p.y,0u);
 if bit!=0u {
  v[0]=p.x<<bit;
  v[1]=(p.x>>(32u-bit))|(p.y<<bit);
  v[2]=p.y>>(32u-bit);
 }
 if !neg {
  var carry=0u;
  for(var j=0u;j<3u;j++){
   let idx=w+j;
   let cur=(*acc)[idx];
   let s1=cur+v[j];
   let c1=select(0u,1u,s1<cur);
   let s2=s1+carry;
   let c2=select(0u,1u,s2<s1);
   (*acc)[idx]=s2;
   carry=c1+c2;
  }
  for(var idx=w+3u;idx<SCATTER_SQ_WORDS;idx++){
   if carry==0u {break;}
   let cur=(*acc)[idx];
   let s=cur+carry;
   carry=select(0u,1u,s<cur);
   (*acc)[idx]=s;
  }
 }else{
  var borrow=0u;
  for(var j=0u;j<3u;j++){
   let idx=w+j;
   let cur=(*acc)[idx];
   let sub=v[j]+borrow;
   let c1=select(0u,1u,sub<v[j]);
   let b2=select(0u,1u,cur<sub);
   (*acc)[idx]=cur-sub;
   borrow=c1+b2;
  }
  for(var idx=w+3u;idx<SCATTER_SQ_WORDS;idx++){
   if borrow==0u {break;}
   let cur=(*acc)[idx];
   let b2=select(0u,1u,cur<borrow);
   (*acc)[idx]=cur-borrow;
   borrow=b2;
  }
 }
}
fn dist_sq_576(a:vec3<f32>,b:vec3<f32>)->array<u32,18>{
 var acc=array<u32,18>();
 add_prod_576(&acc,a.x,a.x,0u,false);
 add_prod_576(&acc,b.x,b.x,0u,false);
 add_prod_576(&acc,a.x,b.x,1u,true);
 add_prod_576(&acc,a.y,a.y,0u,false);
 add_prod_576(&acc,b.y,b.y,0u,false);
 add_prod_576(&acc,a.y,b.y,1u,true);
 add_prod_576(&acc,a.z,a.z,0u,false);
 add_prod_576(&acc,b.z,b.z,0u,false);
 add_prod_576(&acc,a.z,b.z,1u,true);
 return acc;
}
// Returns -1 if sq < bound^2, 0 if equal, +1 if sq > bound^2.
fn cmp_sq_576(sq:array<u32,18>,bound:f32)->i32{
 var d=sq;
 add_prod_576(&d,bound,bound,0u,true);
 if (d[17]>>31u)!=0u {return -1;}
 var nz=0u;
 for(var i=0u;i<SCATTER_SQ_WORDS;i++){nz|=d[i];}
 return select(0,1,nz!=0u);
}
fn scatter_distance_cmp(a:vec3<f32>,b:vec3<f32>,bound:f32,strict:bool)->bool{
 let c=cmp_sq_576(dist_sq_576(a,b),bound);
 return select(c>=0,c>0,strict);
}
fn isqrt64(m:vec2<u32>)->u32{
 var lo=m.x;
 var hi=m.y;
 var rem_lo=0u;
 var rem_hi=0u;
 var root=0u;
 for(var step=0u;step<SCATTER_ISQRT_STEPS;step++){
  let top2=(hi>>30u)&3u;
  hi=(hi<<2u)|(lo>>30u);
  lo=lo<<2u;
  rem_hi=(rem_hi<<2u)|(rem_lo>>30u);
  rem_lo=(rem_lo<<2u)|top2;
  let t_lo=(root<<2u)|1u;
  let t_hi=root>>30u;
  let ge=(rem_hi>t_hi)||(rem_hi==t_hi&&rem_lo>=t_lo);
  root=root<<1u;
  if ge {
   let bw=select(0u,1u,rem_lo<t_lo);
   rem_lo=rem_lo-t_lo;
   rem_hi=rem_hi-t_hi-bw;
   root|=1u;
  }
 }
 return root;
}
fn extract_word_576(s:array<u32,18>,idx:i32)->u32{
 if idx<0 || idx>=i32(SCATTER_SQ_WORDS) {return 0u;}
 return s[u32(idx)];
}
fn sub_576(a:array<u32,18>,b:array<u32,18>)->array<u32,18>{
 var out=array<u32,18>();
 var bw=0u;
 for(var i=0u;i<SCATTER_SQ_WORDS;i++){
  let sub=b[i]+bw;
  let c1=select(0u,1u,sub<b[i]);
  let b2=select(0u,1u,a[i]<sub);
  out[i]=a[i]-sub;
  bw=c1+b2;
 }
 return out;
}
struct NormF { m:f32, e:i32, }
fn norm_576(s:array<u32,18>)->NormF{
 var top_w=0u;
 for(var i=0u;i<SCATTER_SQ_WORDS;i++){
  if s[i]!=0u {top_w=i;}
 }
 let lead=firstLeadingBit(s[top_w]);
 let bit_pos=top_w*32u+lead;
 var top32=s[top_w];
 if lead<31u {
  var lo_w=0u;
  if top_w>0u {lo_w=s[top_w-1u];}
  top32=(s[top_w]<<(31u-lead))|(lo_w>>(lead+1u));
 }
 let m=bitcast<f32>(0x3f800000u|((top32>>8u)&0x7fffffu));
 return NormF(m,i32(bit_pos)-298);
}
fn norm_f32(v:f32)->NormF{
 let mag=bitcast<u32>(v)&0x7fffffffu;
 if mag==0u {return NormF(0.,-10000);}
 let exp=i32(mag>>23u);
 let frac=mag&0x7fffffu;
 if exp==0 {
  let lead=firstLeadingBit(frac);
  let mant=(frac<<(23u-lead))&0x7fffffu;
  return NormF(bitcast<f32>(0x3f800000u|mant),i32(lead)-149);
 }
 return NormF(bitcast<f32>(0x3f800000u|frac),exp-127);
}
fn norm_add_pos(a_in:NormF,b_in:NormF)->NormF{
 if a_in.m==0. {return b_in;}
 if b_in.m==0. {return a_in;}
 var a=a_in;
 var b=b_in;
 if b.e>a.e {let tmp=a;a=b;b=tmp;}
 let d=a.e-b.e;
 if d>=28 {return a;}
 let s=a.m+ldexp(b.m,-d);
 if s>=2. {return NormF(s*0.5,a.e+1);}
 return NormF(s,a.e);
}
fn norm_sub_f32(hi:f32,lo:f32)->NormF{
 let e1_raw=unpack_exact(hi);
 let e2_raw=unpack_exact(lo);
 if e2_raw.mant==0u {return norm_f32(hi);}
 let l1=firstLeadingBit(e1_raw.mant);
 let m1=e1_raw.mant<<(23u-l1);
 let e1=i32(e1_raw.shift)+i32(l1)-149;
 let l2=firstLeadingBit(e2_raw.mant);
 let m2=e2_raw.mant<<(23u-l2);
 let e2=i32(e2_raw.shift)+i32(l2)-149;
 let d=e1-e2;
 if d==0 {
  let diff=m1-m2;
  let ld=firstLeadingBit(diff);
  let mant=(diff<<(23u-ld))&0x7fffffu;
  return NormF(bitcast<f32>(0x3f800000u|mant),e1-i32(23u-ld));
 }
 if d==1 {
  let diff=(m1<<1u)-m2;
  let ld=firstLeadingBit(diff);
  if ld<=23u {
   let mant=(diff<<(23u-ld))&0x7fffffu;
   return NormF(bitcast<f32>(0x3f800000u|mant),e1-1-i32(23u-ld));
  }
  return NormF(bitcast<f32>(0x3f800000u|((diff>>1u)&0x7fffffu)),e1);
 }
 let m1_f=bitcast<f32>(0x3f800000u|(m1&0x7fffffu));
 if d>=28 {return NormF(m1_f,e1);}
 let m2_f=bitcast<f32>(0x3f800000u|(m2&0x7fffffu));
 let s=m1_f-ldexp(m2_f,-d);
 if s<1. {return NormF(s*2.,e1-1);}
 return NormF(s,e1);
}
fn scatter_scale(pivot:vec3<f32>,eye:vec3<f32>)->f32{
 let f=scatter.fade;
 if f32_mag(f.y)==0u {return 1.;}
 let sq=dist_sq_576(pivot,eye);
 var hi_sq=array<u32,18>();
 add_prod_576(&hi_sq,f.y,f.y,0u,false);
 let sq_hi=sub_576(hi_sq,sq);
 var hi_nz=0u;
 for(var i=0u;i<SCATTER_SQ_WORDS;i++){hi_nz|=sq_hi[i];}
 if (sq_hi[17]>>31u)!=0u || hi_nz==0u {return 0.;}
 var lo_sq=array<u32,18>();
 add_prod_576(&lo_sq,f.x,f.x,0u,false);
 let sq_lo=sub_576(sq,lo_sq);
 var lo_nz=0u;
 for(var i=0u;i<SCATTER_SQ_WORDS;i++){lo_nz|=sq_lo[i];}
 if (sq_lo[17]>>31u)!=0u || lo_nz==0u {return 1.;}
 // Strictly f.x < dist < f.y, so sq > 0. Find highest set bit of sq.
 var top_w=0u;
 for(var i=0u;i<SCATTER_SQ_WORDS;i++){
  if sq[i]!=0u {top_w=i;}
 }
 let bit_pos=top_w*32u+firstLeadingBit(sq[top_w]);
 // Choose even shift s_shift = 2 * half_shift so M = sq * 2^(-s_shift) has
 // MSB at bit 62 or 63 (2^62 <= M < 2^64).
 let even_top=bit_pos|1u;
 let half_shift=i32(even_top+1u)/2-32;
 let s_shift=2*half_shift;
 // Extract 64-bit M = sq >> s_shift (or << -s_shift when s_shift < 0).
 var m=vec2(0u,0u);
 if s_shift>=0 {
  let w=s_shift>>5;
  let b=u32(s_shift&31);
  let w0=extract_word_576(sq,w);
  let w1=extract_word_576(sq,w+1);
  let w2=extract_word_576(sq,w+2);
  if b==0u {
   m=vec2(w0,w1);
  }else{
   m=vec2((w0>>b)|(w1<<(32u-b)),(w1>>b)|(w2<<(32u-b)));
  }
 }else{
  let sh=u32(-s_shift);
  if sh<32u {
   m=vec2(sq[0]<<sh,(sq[1]<<sh)|(sq[0]>>(32u-sh)));
  }else if sh==32u {
   m=vec2(0u,sq[0]);
  }else{
   m=vec2(0u,sq[0]<<(sh-32u));
  }
 }
 // 32 exact bits of dist = r * 2^(half_shift - 149), MSB at bit 31.
 let r=isqrt64(m);
 let dist_nf=NormF(bitcast<f32>(0x3f800000u|((r>>8u)&0x7fffffu)),half_shift-118);
 let span_nf=norm_sub_f32(f.y,f.x);
 // Use conjugate identities dist - lo = (sq - lo^2) / (dist + lo) and
 // hi - dist = (hi^2 - sq) / (hi + dist) so narrow fades keep full precision.
 var lo_le_hi=true;
 for(var i=0u;i<SCATTER_SQ_WORDS;i++){
  let idx=SCATTER_SQ_WORDS-1u-i;
  if sq_lo[idx]!=sq_hi[idx] {
   lo_le_hi=sq_lo[idx]<sq_hi[idx];
   break;
  }
 }
 if lo_le_hi {
  let num=norm_576(sq_lo);
  let sum_nf=norm_add_pos(dist_nf,norm_f32(f.x));
  let de=num.e-sum_nf.e-span_nf.e;
  if de<-63 {return 1.;}
  let t=clamp(ldexp(num.m/(sum_nf.m*span_nf.m),min(de,4)),0.,1.);
  return 1.-t*t*(3.-2.*t);
 }
 let num=norm_576(sq_hi);
 let sum_nf=norm_add_pos(norm_f32(f.y),dist_nf);
 let de=num.e-sum_nf.e-span_nf.e;
 if de<-75 {return 0.;}
 let u=clamp(ldexp(num.m/(sum_nf.m*span_nf.m),min(de,4)),0.,1.);
 return u*u*(3.-2.*u);
}
