'use strict';
// Geometry files contain construction history. Mesh indices and fitted fields live for one solve.
const PlaneModel=(()=>{
  function check(ok,message='模型格式不符') {
    if (!ok) throw Error(message);
  }
  const finite=Number.isFinite;
  const pair=p=>Array.isArray(p) && p.length===2 && p.every(finite);
  const id=n=>Number.isInteger(n) && n>=0 && n<=6;

  function validate(model) {
    check(model.version===1 && model.unit==='μm' && model.extent.length===4);
    const [x,u,y,v]=model.extent, w=u-x, h=v-y;
    check(model.extent.every(t=>finite(t) && Math.abs(t)<=1e6) && Math.min(w,h)>=1e-6 &&
      Math.max(w,h)<=10000 && Math.max(w/h,h/w)<=100,'請檢查畫布範圍');
    check(model.assignments.length===7 && model.assignments.slice(1).every(i=>!!materials[i] && Number.isInteger(i)));
    check(model.offsets.length===7 && model.offsets.every(pair));
    check(Array.isArray(model.scene) && model.scene.length<=1000,'模型最多 1000 個步驟');
    const {source:s,lab,spacing}=model;
    check(['cx','cy','sigma','amp','xmin'].every(k=>finite(s[k])) &&
      s.sigma>0 && s.amp>=0 && s.amp<=1 && typeof s.gate==='boolean');
    check(Object.hasOwn(ids,model.scope) && typeof model.follow==='boolean');
    check(finite(spacing) && spacing>0 && Number.isSafeInteger(model.minimum) && model.minimum>0);
    check(typeof model.aware==='boolean' && lab.props.length===6 &&
      lab.props.every(p=>finite(p.rho) && finite(p.epsr) && p.epsr>0) &&
      finite(lab.scale) && typeof lab.fixed==='boolean' && typeof lab.pending==='string');
    check(Array.isArray(model.conditions) && new Map(model.conditions).size===model.conditions.length);
    for (const [key,c] of model.conditions) {
      check(typeof key==='string' && Object.hasOwn(edgeUnits,c.kind) &&
        edgeUnits[c.kind]===c.unit && finite(c.value),'無效的電極或面電荷');
    }
  }

  function decode(f) {
    if (f.kind==='deleted') return deleted;
    check(id(f.id),'未知區域');
    const sample=n=>Number.isInteger(n) && n>=0 && n<W*H;
    if (f.kind==='ink' || f.footprint) {
      const runs=f.kind==='ink'?f.runs:f.footprint;
      check(Array.isArray(runs) && runs.length%2===0 &&
        runs.every(n=>sample(n) || n===W*H),'筆跡取樣資料損壞');
      if (f.kind==='ink') return {kind:'ink',id:f.id,runs:Uint32Array.from(runs)};
    }
    if (f.kind==='face') {
      check(typeof f.key==='string' && f.id>0);
      return {kind:'face',key:f.key,id:f.id};
    }
    if (f.kind==='move') {
      check(Number.isInteger(f.dx) && Number.isInteger(f.dy) && Math.abs(f.dx)<W && Math.abs(f.dy)<H);
      return {kind:'move',id:f.id,dx:f.dx,dy:f.dy};
    }
    if (f.kind==='fill') {
      check(sample(f.start) && f.contacts.every(sample) && id(f.old) && Number.isInteger(f.edges));
      check(f.u===undefined || (finite(f.u) && finite(f.v)));
      return {kind:'fill',id:f.id,start:f.start,contacts:f.contacts,old:f.old,edges:f.edges,
        u:f.u,v:f.v,footprint:f.footprint};
    }
    check(shapes.includes(f.kind) && pair(f.origin) && !(f.solid && f.boundary));
    const shape={kind:f.kind,id:f.id,origin:f.origin,solid:!!f.solid,boundary:!!f.boundary};
    for (const k of fieldLists[f.kind]) {
      check(finite(f[k]));
      shape[k]=f[k];
    }
    if (f.removed) {
      check(f.boundary && Array.isArray(f.removed) && f.removed.every(k=>typeof k==='string'));
      shape.removed=f.removed;
    }
    if (!f.boundary && !f.solid) {
      check(finite(f.thickness) && f.thickness>0);
      shape.thickness=f.thickness;
    }
    check(!f.solid || (closedShape(f.kind) && f.id>0));
    if (f.solid) shape.thickness=finite(f.thickness) && f.thickness>0?f.thickness:.1;
    if (f.kind==='circle') check(f.r>0);
    if (f.kind==='rounded') check(f.r>=0 && f.r<=Math.min(f.w,f.h)/2);
    if ('w' in shape) check(f.w>0 && f.h>0);
    if ('x2' in shape) check(f.x!==f.x2 || f.y!==f.y2);
    check(fitsCanvas(shape) && edgeFits(shape),'圖形超出畫布，請保留原有座標範圍');
    return shape;
  }

  function capture() {
    return {version:1,unit:'μm',extent,assignments,offsets,sampling:[W,H],scene,
      conditions:[...conditions],source:{...parameters},scope:letters[scope] || 'all',follow:following,
      spacing:$('meshStep').valueAsNumber,minimum:$('meshCount').valueAsNumber,
      aware:$('sourceAware').checked,lab:window.planeController.snapshot()};
  }
  function encode() {
    const model=capture();
    validate(model);
    return JSON.stringify(model,(_,v)=>ArrayBuffer.isView(v)?Array.from(v):v);
  }
  function apply(model,resize=false) {
    validate(model);
    const previous=snapshot();
    const {cx,cy,amp,sigma,xmin,gate}=model.source;
    let entries,result;
    try {
      configureCanvas(model.extent.slice(),{cx,cy,amp,sigma,xmin,gate});
      if (!resize) check(model.sampling[0]===W && model.sampling[1]===H,'取樣間距與畫布不符');
      entries=model.scene.map(decode);
      const issue=validateConditions(Cad.edges(entries),new Map(model.conditions));
      check(!issue,issue);
      result=rebuild(entries);
      check(!result.error,result.error);
    } catch (err) {
      // applySnapshot restores the old frame, source, probe and spacing together.
      applySnapshot(previous);
      throw err;
    }
    chooseTool('inspect');
    clearPhoto();
    selected=-1;
    scene=entries;
    regions=result.regions;
    assignments=model.assignments.slice();
    offsets=model.offsets;
    conditions=new Map(model.conditions);
    $('meshStep').value=model.spacing;
    $('meshCount').value=model.minimum;
    $('sourceAware').checked=model.aware;
    window.planeController.restore(model.lab,true);
    chooseScope(model.scope);
    setFollowing(model.follow);
    if (resize) commit(previous);
    else {
      past.length=future.length=0;
      geometryChanged();
    }
  }
  function resize() {
    const model=capture();
    check(!geometry.error,'含取樣筆跡的模型須保留原畫布');
    model.extent=extentFields().map(meshCoord);
    const onWall=([x,y],[u,v],box)=>x===u && box.slice(0,2).includes(x) ||
      y===v && box.slice(2).includes(y);
    for (const edge of paths.filter(e=>conditions.has(e.key))) {
      const [a,b]=edge.points;
      if (edge.i<0 || (onWall(a,b,extent) && !onWall(a,b,model.extent))) {
        model.lab.pending='外框改變，請確認電極與面電荷的新位置，或復原。';
      }
    }
    // Displacements are in sampling units. Rescale the history, never the world coordinates.
    const [a,b,c,d]=model.extent, length=Math.max(b-a,d-c);
    const ratio=[Math.round(720*(b-a)/length)/(b-a)/scale,Math.round(720*(d-c)/length)/(d-c)/scaleY];
    const rescale=p=>p.map((v,i)=>v*ratio[i]);
    model.offsets=offsets.map(rescale);
    model.scene=scene.map(f=>f.origin?{...f,origin:rescale(f.origin)}:f);
    apply(model,true);
  }
  return {encode,apply,resize};
})();
