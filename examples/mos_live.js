"use strict";
// All internal quantities use SI. The build step injects the Python constants.
const {eps,ox,tox,q,vt,n0,p0} = @MODEL@;

function build(s, length) {
  if (![4,6,8,12].includes(s) || ![.5,.75,1,2].includes(length))
    throw Error("不支援的網格或閘長");
  const nx=8*s+1, m=s/2, ny=m+10*s+1, size=nx*ny;
  const x=new Float64Array(nx), y=new Float64Array(ny);
  const r=k=>Math.expm1(4*k/s)/Math.expm1(4);
  for (let k=0;k<=4*s;k++) {
    let nm;
    if (k<=s) nm=250*(1-r(s-k));
    else if (k>=3*s) nm=500+500*r(k-3*s);
    // The 750 nm gate needs fine cells around ±375 nm instead of ±250 and ±500 nm.
    else if (length===.75) nm=k<=2*s ? 375-125*r(2*s-k) : 375+125*r(k-2*s);
    else nm=k<=2*s ? 250+125*r(k-s) : 500-125*r(3*s-k);
    x[4*s+k]=nm*1e-9;
    x[4*s-k]=-nm*1e-9;
  }
  for (let j=0;j<m;j++) y[j]=-tox*(1-j/m);
  for (let j=m;j<ny;j++) y[j]=2e-6*Math.expm1(6*(j-m)/(10*s))/Math.expm1(6);
  const margin=[2,1,.75,.5].indexOf(length)*s;
  const width=x[nx-1-margin]-x[margin];
  const scale=ox/tox*width; // projected oxide capacitance per unit depth
  const metal=new Uint8Array(size), fixed=new Uint8Array(size);
  metal.fill(1,margin,nx-margin);
  fixed.set(metal);
  fixed.fill(1,size-nx);
  const d={s,nx,ny,x,y,m,size,margin,width,metal,fixed,scale,center:m*nx+4*s};
  return Object.assign(d,assemble(d));
}

function assemble({nx,ny,y,x,m,size,scale}) {
  const east=new Float64Array(size), south=new Float64Array(size);
  const area=new Float64Array(size);
  // A rectangle supplies half of each shared face and a quarter area per node.
  for (let j=0;j<ny-1;j++) {
    const dy=y[j+1]-y[j], e=j<m?ox:eps;
    for (let i=0;i<nx-1;i++) {
      const k=j*nx+i, dx=x[i+1]-x[i];
      const gx=e*dy/(2*dx*scale), gy=e*dx/(2*dy*scale);
      east[k]+=gx; east[k+nx]+=gx;
      south[k]+=gy; south[k+1]+=gy;
      if (j>=m) {
        const a=dx*dy/4;
        area[k]+=a; area[k+1]+=a; area[k+nx]+=a; area[k+nx+1]+=a;
      }
    }
  }
  return {east,south,area};
}

function flux(d,v) {
  // Opposite signed contributions ensure cancellation across an interior edge.
  const out=new Float64Array(d.size);
  for (let k=0;k<d.size;k++) {
    if (d.east[k]) {
      const a=d.east[k]*(v[k]-v[k+1]);
      out[k]+=a; out[k+1]-=a;
    }
    if (d.south[k]) {
      const a=d.south[k]*(v[k]-v[k+d.nx]);
      out[k]+=a; out[k+d.nx]-=a;
    }
  }
  return out;
}

function density(u) {
  // Subtract the neutral bulk analytically to retain accuracy near flat band.
  return q*(p0*Math.expm1(-u)-n0*Math.expm1(u));
}

function evaluate(d,v,unit) {
  const residual=flux(d,v);
  let err=0,charge=0,back=0,body=0;
  for (let k=0;k<d.size;k++) {
    if (d.fixed[k]) {
      if (d.metal[k]) charge+=residual[k]*d.scale;
      else back+=residual[k]*d.scale;
      residual[k]=0;
    } else {
      const amount=d.area[k]*density(v[k]/vt);
      body+=amount;
      residual[k]-=amount/d.scale;
      err=Math.max(err,Math.abs(residual[k])/unit);
    }
  }
  return {residual,err,charge,body,back};
}

function jacobian(d,v) {
  const {nx,size,area,fixed,scale,east,south}=d;
  // Row k stores the upper band from column k through k+nx.
  const band=new Float64Array(size*(nx+1));
  for (let k=0;k<size;k++) {
    const b=k*(nx+1);
    if (fixed[k]) {band[b]=1;continue;}
    const u=v[k]/vt;
    const screen=q*area[k]*(p0*Math.exp(-u)+n0*Math.exp(u))/(vt*scale);
    band[b]=east[k]+(east[k-1]||0)+south[k]+(south[k-nx]||0)+screen;
    if (!fixed[k+1]) band[b+1]=-east[k];
    if (!fixed[k+nx]) band[b+nx]=-south[k];
  }
  return band;
}

function linear(d,band,rhs) {
  // Symmetric band elimination (LDLᵀ). Only the upper triangle is stored.
  const {nx,size}=d, stride=nx+1;
  const x=rhs.slice();
  for (let k=0;k<size;k++) {
    const a=k*stride, pivot=band[a], end=Math.min(nx,size-1-k);
    if (!(pivot>0 && Number.isFinite(pivot))) throw Error("矩陣主元無效");
    for (let j=1;j<=end;j++) {
      if (!band[a+j]) continue;
      const f=band[a+j]/pivot, b=(k+j)*stride;
      x[k+j]-=f*x[k];
      for (let h=j;h<=end;h++) band[b+h-j]-=f*band[a+h];
    }
  }
  for (let k=size-1;k>=0;k--) {
    const a=k*stride, end=Math.min(nx,size-1-k);
    let z=x[k];
    for (let j=1;j<=end;j++) z-=band[a+j]*x[k+j];
    x[k]=z/band[a];
  }
  return x;
}

function sensitivity(d,v) {
  // Gate derivative 1, back derivative 0. Solve Jff s = −Kfg 1.
  const rhs=flux(d,d.metal);
  for (let k=0;k<d.size;k++) rhs[k]=d.fixed[k]?0:-rhs[k];
  const slope=linear(d,jacobian(d,v),rhs);
  for (let k=0;k<d.nx;k++) if (d.metal[k]) slope[k]=1;
  const diff=flux(d,slope);
  let cap=0,error=0;
  for (let k=0;k<d.size;k++) {
    if (d.metal[k]) cap+=diff[k]*d.scale;
    if (!d.fixed[k]) {
      const u=v[k]/vt;
      const screen=q*d.area[k]*(p0*Math.exp(-u)+n0*Math.exp(u))/(vt*d.scale);
      error+=Math.abs(diff[k]+screen*slope[k]);
    }
  }
  if (!(cap>0 && Number.isFinite(cap) && error<=1e-8)) throw Error("閘壓靈敏度未通過殘差檢查");
  return {slope,cap};
}

function solve(d,gate,limit=50) {
  if (!Number.isFinite(gate) || Math.abs(gate)>1.21) throw Error("請檢查閘壓");
  const unit=Math.min(Math.abs(gate),vt)||vt, frames=[];
  let v=Float64Array.from(d.metal,b=>gate*b);
  let state=evaluate(d,v,unit), update=0, alpha=0, trials=[];
  for (let step=0;step<=limit;step++) {
    frames.push({v,err:state.err,update,alpha,trials});
    if (state.err<=1e-10 && update<=1e-8) {
      const {charge,body,back}=state;
      if (!(Math.abs(charge+body+back)<=1e-8*d.scale*unit)) throw Error("電荷不平衡");
      return {frames,charge,body,back,...sensitivity(d,v)};
    }
    if (step===limit) break;
    const delta=linear(d,jacobian(d,v),state.residual.map(r=>-r));
    let maxDelta=0;
    for (const a of delta) maxDelta=Math.max(maxDelta,Math.abs(a));
    let accepted=false;
    trials=[];
    for (alpha=1;alpha>=2**-24;alpha/=2) {
      const next=v.map((a,k)=>a+alpha*delta[k]);
      const candidate=evaluate(d,next,unit);
      trials.push(candidate.err);
      update=alpha*maxDelta/unit;
      if (candidate.err<state.err ||
          (alpha===1 && candidate.err<=1e-10 && update<=1e-8)) {
        v=next; state=candidate; accepted=true;
        break;
      }
    }
    if (!accepted) throw Error("回溯找不到能改善解的步長");
  }
  throw Error("已達 Newton 迭代上限");
}

function verify(d,gate) {
  const h=1e-5;
  return (solve(d,gate+h).charge-solve(d,gate-h).charge)/(2*h);
}
