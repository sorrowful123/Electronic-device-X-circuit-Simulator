'use strict';
(()=>{
  $('exampleList').prepend($('restorePlate'));
  $('domainPanel').querySelector('.row:last-of-type').append($('resizePlane'));
  document.querySelector('.materials').after($('physics'));
  const defaults=[11.7,3.9,7.5,1,1,1];
  const rows=letters.slice(1).map(letter=>{
    const title=document.createElement('span');
    function numeric(label) {
      const input=document.createElement('input');
      input.type='number';
      input.step='any';
      input.value=0;
      input.setAttribute('aria-label',letter+' '+label);
      return input;
    }
    const eps=numeric('相對介電常數'),rho=numeric('體電荷密度');
    $('regionEditor').append(title,eps,rho);
    return {title,eps,rho};
  });
  const message=(text,error=false)=>{
    $('planeStatus').textContent=text;
    $('planeStatus').classList.toggle('warn',error);
  };
  let version=0,pending='',last=null;
  function refresh() {
    version++;
    last=null;
    $('runPlane').disabled=!!pending;
    $('ackPlane').hidden=!pending;
    $('planeResults').hidden=true;
    rows.forEach((r,k)=>{
      const index=assignments[k+1];
      r.title.textContent=regionName(k+1);
      if (index!==r.index) {
        r.index=index;
        r.eps.value=defaults[index];
      }
      r.eps.disabled=index===3 || index===4;
    });
    $('pitchPlane').value=$('meshStep').value;
    const upper=scene[3], example=upper?.kind==='line' && upper.boundary && upper.y===Y1 &&
      upper.y2===Y1 && conditions.has('3/直線') && scene[0]?.kind==='line' &&
      scene[1]?.kind==='face' && scene[2]?.kind==='face' && X0===0 && X1===3;
    for (const [id,x] of [['fullPlate',0],['halfPlate',.75]]) {
      $(id).disabled=!example;
      $(id).setAttribute('aria-pressed',!!example && upper.x===x && upper.x2===3-x);
    }
    const peak=parameters.amp*$('sourceScale').valueAsNumber;
    $('peakPlane').textContent='高斯峰值 '+(Number.isFinite(peak)?+peak.toPrecision(5):'？')+' C/m³';
    const tip=example?'上電極 '+upper.x+' – '+upper.x2+' μm　·　':'';
    message(pending || tip+conditions.size+' 段條件　·　水平與垂直 CAD 可求解',!!pending);
  }
  function source() {
    const s=sourceSettings();
    if (!$('sourceAware').checked || !$('sourceScale').valueAsNumber) s.amp=0;
    return s;
  }
  window.planeController={
    refresh,source,physics,
    canExport() {
      if (pending) message(pending,true);
      return !pending;
    },
    snapshot:()=>({pending,scale:$('sourceScale').valueAsNumber,fixed:$('fixedSi').checked,
      props:rows.map(r=>({epsr:r.eps.valueAsNumber,rho:r.rho.valueAsNumber}))}),
    restore(state,loading=false) {
      if (!state) return;
      pending=state.pending;
      // Geometry undo only restores material-dependent values for changed regions.
      if (loading) {
        $('sourceScale').value=state.scale;
        $('fixedSi').checked=state.fixed;
      }
      rows.forEach((r,k)=>{
        if (!loading && r.index===assignments[k+1]) return;
        r.index=assignments[k+1];
        r.eps.value=state.props[k].epsr;
        if (loading) r.rho.value=state.props[k].rho;
      });
    },
    lost(key) { pending='已擦除帶條件的 '+key+'。請復原、重新指定或確認移除。'; }
  };
  $('ackPlane').onclick=()=>{pending='';refresh();};
  $('physics').oninput=refreshMesh;
  $('pitchPlane').onchange=()=>{
    const h=$('pitchPlane').value;
    if (h) {
      $('meshStep').value=h;
      refreshMesh();
    } else {
      if ($('meshPanel').hidden) $('meshToggle').click();
      $('meshStep').focus();
    }
  };
  function example() {
    pending='';
    reset();
    configureCanvas([0,3,-1,1],{cx:1.5,cy:-.5,sigma:.25,xmin:0,amp:1,gate:false});
    $('meshStep').value=.0625;
    $('meshCount').value=1;
    $('layer').checked=false;
    assignments=[null,1,2,5,1,2,5];
    rows.forEach(r=>{r.index=null;r.rho.value=0;});
    $('sourceScale').value=0;
    $('fixedSi').checked=false;
    const line=y=>({kind:'line',boundary:true,id:0,x:0,x2:3,y,y2:y,origin:offsets[0]});
    const divider=line(0), partition=Cad.partition(Cad.edges([divider]));
    scene=[divider,faceRecord(partition,partition.at(1,-.5),1),faceRecord(partition,partition.at(1,.5),2),
      line(1),line(-1)];
    conditions=new Map([['4/直線',{kind:'potential',value:0,unit:'V'}],
      ['3/直線',{kind:'potential',value:1,unit:'V'}]]);
    regions=rebuild(scene).regions;
    geometryChanged();
  }
  $('restorePlate').onclick=example;
  function setWidth(x) {
    cancelDrawing();
    const entries=scene.slice();
    entries[3]={...scene[3],x,x2:3-x};
    const issue=validateConditions(Cad.edges(entries),conditions);
    if (issue) return message(issue,true);
    const result=rebuild(entries);
    if (result.error) return message(result.error,true);
    const before=snapshot();
    scene=entries;
    regions=result.regions;
    selected=3;
    commit(before);
  }
  $('fullPlate').onclick=()=>setWidth(0);
  $('halfPlate').onclick=()=>setWidth(.75);
  $('resizePlane').onclick=()=>{
    try { PlaneModel.resize(); }
    catch (err) { $('extentStatus').textContent=err.message; }
  };
  $('savePlane').onclick=()=>{
    cancelDrawing();
    try {
      const file=new Blob([PlaneModel.encode()],{type:'application/json'});
      if (file.size>2097152) throw Error('模型超過 2 MiB，請減少筆跡');
      const a=document.createElement('a');
      a.href=URL.createObjectURL(file);
      a.download='device-model.json';
      a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href),1000);
    } catch (err) { message('儲存失敗，'+err.message,true); }
  };
  $('loadPlane').onclick=()=>$('openPlane').click();
  $('openPlane').onchange=async e=>{
    const file=e.target.files[0];
    e.target.value='';
    if (!file) return;
    cancelDrawing();
    const revision=version;
    try {
      if (file.size>2097152) throw Error('檔案超過 2 MiB');
      const data=JSON.parse(await file.text());
      if (revision!==version) return;
      PlaneModel.apply(data);
      message('已載入模型。'+pending,!!pending);
    } catch (err) { message('載入失敗，'+err.message,true); }
  };
  function physics() {
    const {props,scale,fixed}=window.planeController.snapshot();
    const regions={0:null};
    props.forEach((p,k)=>{
      regions[k+1]={...p,id:letters[k+1],material:material(k+1).label,fixed};
    });
    return {regions,source:{...sourceSettings(),scale}};
  }
  function request() {
    if (!scene.length) throw Error('畫布空白，請先加入材料。');
    if (geometry.error) throw Error('只支援水平、垂直 CAD。'+geometry.error);
    const conflict=validateConditions(paths,conditions);
    if (conflict) throw Error(conflict);
    const mesh=buildMesh(geometry,$('meshStep').valueAsNumber,$('meshCount').valueAsNumber,source());
    if (mesh.error) throw Error(mesh.error);
    if (mesh.curved) throw Error('曲邊或斜邊尚未支援，請改用水平與垂直線段。');
    const {x,y,cells,curved,sampled}=mesh;
    return {unit:'μm',order:'cells[y][x], bottom to top, left to right',x,y,cells,curved,sampled,
      boundaries:boundaryRecords(mesh),...physics()};
  }
  $('runPlane').onclick=async()=>{
    if (pending) return;
    cancelDrawing();
    refresh();
    const revision=version;
    try {
      const model=request(), body=JSON.stringify(model);
      if (new Blob([body]).size>2097152) throw Error('網格超過 2 MiB，請加大格距');
      message('正在計算 '+(model.x.length-1)+' × '+(model.y.length-1)+' 格…');
      $('runPlane').disabled=true;
      const response=await fetch('/api/plane',{method:'POST',headers:{'Content-Type':'application/json'},body});
      const data=await response.json();
      if (revision!==version) return;
      if (!response.ok) throw Error(data.error);
      last={model,data};
      renderResult();
      message(data.warning || '求解完成　·　改變電極長度或格距可重新計算',!!data.warning);
      $('actionsPlane').scrollIntoView({block:'nearest'});
    } catch (err) {
      if (revision===version) message(err.message,true);
    } finally {
      if (revision===version) $('runPlane').disabled=false;
    }
  };
  $('editPlane').onclick=()=>document.querySelector('main').scrollIntoView();
  example();

  const map=$('potentialMap');
  const fmt=v=>Number(v.toPrecision(5)).toString();
  const mix=(a,b,t)=>a+(b-a)*t;
  function position(t,axis) {
    const value=mix(axis[0],axis.at(-1),t);
    let lo=0,hi=axis.length-1;
    while (hi-lo>1) {
      const m=(lo+hi)>>1;
      if (axis[m]<=value) lo=m; else hi=m;
    }
    return [lo,(value-axis[lo])/(axis[hi]-axis[lo]),value];
  }
  function sample([i,s,x],[j,t,y]) {
    const {phi,ex,ey}=last.data;
    const value=mix(mix(phi[j][i],phi[j][i+1],s),mix(phi[j+1][i],phi[j+1][i+1],s),t);
    return {i,j,x,y,value,u:mix(ex[j][i],ex[j+1][i],t),v:mix(ey[j][i],ey[j][i+1],s)};
  }
  function probeAt(a,b) {
    const {x,y,regions,cells}=last.model;
    const p=sample(position(a,x),position(b,y)), r=regions[cells[p.j][p.i]];
    // At smooth grid lines use a centred gradient. Keep one-sided values at
    // region boundaries, sheet charges and electrodes, even in a single material.
    const marked=(axis,index,k)=>last.model.boundaries.some(({grid:g})=>
      g.axis===axis && g.index===index && g.first<=k && g.last>k);
    const centre=(l,r,h,k)=>{
      const value=(l*k+r*h)/(h+k);
      return Math.abs(value)<1e-11*Math.max(Math.abs(l),Math.abs(r))?0:value;
    };
    const {i,j}=p;
    if (i && p.x===x[i] && cells[j][i-1]===cells[j][i] && !marked('x',i,j)) {
      const left=sample([i-1,1,p.x],position(b,y));
      p.u=centre(left.u,p.u,x[i]-x[i-1],x[i+1]-x[i]);
    }
    if (j && p.y===y[j] && cells[j-1][i]===cells[j][i] && !marked('y',j,i)) {
      const lower=sample(position(a,x),[j-1,1,p.y]);
      p.v=centre(lower.v,p.v,y[j]-y[j-1],y[j+1]-y[j]);
    }
    $('probePlane').textContent=r.id+' · '+r.material+'　('+fmt(p.x)+', '+fmt(p.y)+') μm　'+
      fmt(p.value)+' V　E = ('+fmt(p.u)+', '+fmt(p.v)+') V/m';
  }
  map.onpointerdown=map.onpointermove=e=>{
    if (!last) return;
    const rect=map.getBoundingClientRect();
    probeAt(clamp((e.clientX-rect.left)/rect.width,1,0),clamp(1-(e.clientY-rect.top)/rect.height,1,0));
  };
  $('vectorsPlane').onchange=()=>{if (last) drawMap();};
  function drawMap() {
    const {model:{x,y,cells},data:{phi}}=last;
    const scale=1100/Math.max(Lx,Ly);
    const w=map.width=Math.round(scale*Lx), h=map.height=Math.round(scale*Ly);
    map.style.width=Math.min(w,430*w/h)+'px';
    const ctx=map.getContext('2d'), pixels=ctx.createImageData(w,h);
    let low=Infinity,high=-Infinity;
    for (const row of phi) for (const v of row) { low=Math.min(low,v); high=Math.max(high,v); }
    $('minPlane').textContent=fmt(low)+' V';
    $('maxPlane').textContent=fmt(high)+' V';
    const colors=[[37,54,99],[24,108,152],[25,156,151],[143,207,149],[255,225,146]];
    const columns=Array.from({length:w},(_,i)=>position((i+.5)/w,x));
    for (let j=0;j<h;j++) {
      const row=position(1-(j+.5)/h,y);
      for (let i=0;i<w;i++) {
        const v=sample(columns[i],row).value;
        const t=high===low?2:clamp((v-low)*4/(high-low),4,0);
        const k=Math.min(3,Math.floor(t)), index=(j*w+i)*4;
        for (let c=0;c<3;c++) pixels.data[index+c]=mix(colors[k][c],colors[k+1][c],t-k);
        pixels.data[index+3]=255;
      }
    }
    ctx.putImageData(pixels,0,0);
    const px=i=>(x[i]-X0)*w/Lx, py=j=>(Y1-y[j])*h/Ly;
    ctx.strokeStyle='#122f48bb';
    ctx.setLineDash([6,5]);
    ctx.lineWidth=2;
    ctx.beginPath();
    cells.forEach((row,j)=>row.forEach((id,i)=>{
      if (i && id!==row[i-1]) {ctx.moveTo(px(i),py(j));ctx.lineTo(px(i),py(j+1));}
      if (j && id!==cells[j-1][i]) {ctx.moveTo(px(i),py(j));ctx.lineTo(px(i+1),py(j));}
    }));
    ctx.stroke();
    ctx.setLineDash([]);
    for (const edge of last.model.boundaries) {
      ctx.beginPath();
      ctx.lineWidth=8;
      ctx.strokeStyle=edge.kind==='potential'?'#13263c':'#c34639';
      for (const [u,v] of edge.points) ctx.lineTo((u-X0)*w/Lx,(Y1-v)*h/Ly);
      ctx.stroke();
    }
    if (!$('vectorsPlane').checked) return;
    ctx.strokeStyle='#fff';
    ctx.lineWidth=2;
    ctx.shadowColor='#13324d';
    ctx.shadowBlur=3;
    for (let j=24;j<h-14;j+=54) for (let i=24;i<w-14;i+=54) {
      const {u,v}=sample(columns[i],position(1-j/h,y));
      if (Math.hypot(u,v)<1e-14) continue;
      ctx.save();
      ctx.translate(i,j);
      ctx.rotate(Math.atan2(-v,u));
      ctx.beginPath();
      ctx.moveTo(-12,0);ctx.lineTo(12,0);ctx.moveTo(5,-5);ctx.lineTo(12,0);ctx.lineTo(5,5);
      ctx.stroke();
      ctx.restore();
    }
  }
  function renderResult() {
    const {model:{x,y},data:d}=last;
    $('meshPlane').textContent=(x.length-1)+' × '+(y.length-1)+' 格　'+d.interfaceEdges+' 條界面邊';
    $('capPlane').textContent=d.capacitance===null?'電荷報告':'C′ = '+fmt(d.capacitance*1e12)+' pF/m';
    const list=$('chargesPlane');
    list.replaceChildren();
    function add(name,q) {
      const label=document.createElement('dt'), value=document.createElement('dd');
      label.textContent=name;
      value.textContent=fmt(q*1e12)+' pC/m';
      list.append(label,value);
    }
    for (const e of d.electrodes) {
      const length=e.keys.reduce((s,k)=>s+d.lengths[k]*1e6,0);
      add(fmt(e.voltage)+' V　·　'+fmt(length)+' μm',e.charge);
    }
    add('固定體電荷',d.body);
    add('界面電荷',d.sheet);
    add('電荷總和',d.balance);
    add('自由頂點最大殘差',d.residual);
    $('planeResults').hidden=false;
    drawMap();
    probeAt(.5,.75);
  }
})();
