import {$,parts,sources,esc,nextId,component,rectifier,checkDocument,validPins} from "./schematic-data.js";
import {geometry,symbol,route,shapes} from "./symbols.js";
import {display,invalidate,download} from "./traces.js";

const board=$("board"), past=[], future=[];
let doc=rectifier(), scope=null, selected=null, wireIndex=-1, tool="select";
let pins=[], pending=null, drag=null, view, revision=0;
const model=id=>doc.models.find(m=>m.id===id);
const graph=()=>scope?model(scope).body:doc;
const current=()=>graph().parts.find(p=>p.id===selected);
const snapshot=()=>JSON.stringify({doc,scope});
const grid=v=>Math.max(-30000,Math.min(30000,Math.round(v/20)*20));
function status(text,error=false){
  $("status").textContent=text;
  $("status").classList.toggle("error",error);
}
function stale(){
  revision++;invalidate();
  status(scope?"編輯完成後回主電路放置實例。":"圖面已變更，請重新執行。");
}
function actions(){
  const invalid=!!document.querySelector(".panel input:invalid");
  $("run").disabled=invalid||!!scope||busy||location.protocol==="file:";
  $("save").disabled=invalid;
}
function monitor(input,label,positive,optional=false){
  input.required=!optional;
  input.oninput=()=>{
    stale();
    const v=input.valueAsNumber;
    const message=label+" 需要"+(positive?"正值":"有效數值")+"。";
    const ok=(optional&&!input.value&&!input.validity.badInput)||(Number.isFinite(v)&&(!positive||v>0));
    input.setCustomValidity(ok?"":message);
    if(!ok)status(message,true);
    actions();
  };
}
function remember(before){
  if(before===snapshot())return;
  past.push(before);if(past.length>80)past.shift();
  future.length=0; stale();
}
function change(fn){
  const before=snapshot();fn();remember(before);refresh();
}
function historyMove(from,to){
  if(!from.length)return;
  to.push(snapshot());
  const item=JSON.parse(from.pop());
  doc=item.doc;scope=item.scope;
  stale();reset();
}
function choose(id=null,index=-1){selected=id;wireIndex=index}
function switchTool(next="select"){
  tool=next;pending=null;
  $("overlay").replaceChildren();
  board.classList.toggle("placing",!["select","wire"].includes(tool));
  board.classList.toggle("wiring",tool==="wire");
  document.querySelectorAll("[data-place]").forEach(b=>b.classList.toggle("active",b.dataset.place===tool));
  for(const id of ["select","wire"]) $(id).classList.toggle("active",tool===id);
  $("hint").textContent=tool==="select"?"點選接腳開始連線 · 拖曳空白處平移":
    tool==="wire"?"點第一個端點，再點另一個端點":"在畫布上點一下放置 "+(parts[tool]?.[0]||model(tool)?.label);
}
function reset(){
  choose();drag=null;switchTool();refresh();fit();
}
function draw(){
  const g=graph(), connected=new Set(g.wires.flat()), index=new Map();
  pins=[];
  $("symbols").innerHTML=g.parts.map(p=>{
    const geo=geometry(p,doc.models);
    for(const pin of geo.pins){pins.push(pin);index.set(pin.key,pin)}
    return symbol(p,geo,doc.models,p.id===selected,connected);
  }).join("");
  $("lines").innerHTML=g.wires.map(([a,b],i)=>{
    const d=route(index.get(a),index.get(b));
    return '<g data-wire="'+i+'" class="'+(wireIndex===i?"chosen":"")+'"><path d="'+d+
      '" stroke="transparent" stroke-width="14" fill="none"/><path class="route" d="'+d+'"/></g>';
  }).join("");
  $("counts").textContent=g.parts.length+" 個元件 · "+g.wires.length+" 條導線";
  $("undo").disabled=!past.length;
  $("redo").disabled=!future.length;
  $("rotate").disabled=!current()||current().type==="J";
  $("remove").disabled=(!current()&&wireIndex<0)||current()?.type==="P";
}
function refresh(){
  const sub=model(scope);
  $("title").textContent=sub?"子電路 · "+sub.label:doc.name;
  $("back").hidden=!scope;
  $("preset").hidden=!!scope;
  $("custom").hidden=!!scope;
  $("mode").value=doc.analysis.mode;
  $("method").value=doc.analysis.method;
  $("methodHint").textContent=$("method").selectedOptions[0].dataset.hint;
  $("timing").hidden=doc.analysis.mode==="dc";
  const adaptive=doc.analysis.method==="vsvo"&&!$("timing").hidden;
  $("vsvoSettings").hidden=!adaptive;
  $("stepLabel").textContent=adaptive?"輸出間隔 (µs)":"時間步長 (µs)";
  $("rtol").value=String(doc.analysis.rtol??1e-5);
  $("maxStep").value=doc.analysis.max_step?Number((doc.analysis.max_step*1e6).toPrecision(12)):"";
  $("maxStep").setCustomValidity("");
  $("maxStep").disabled=$("rtol").disabled=!!scope||!adaptive;
  $("stop").value=Number((doc.analysis.stop*1e3).toPrecision(12));
  $("step").value=Number((doc.analysis.step*1e6).toPrecision(12));
  for(const key of ["stop","step"]) $(key).setCustomValidity("");
  for(const id of ["step","stop","mode","method"]) $(id).disabled=!!scope;
  $("models").innerHTML=doc.models.map(m=>'<div class="row"><button data-place="'+m.id+'" title="'+esc(sources[m.source])+'">'+
    esc(m.label)+'</button>'+(m.source==="sub"?'<button data-edit="'+m.id+'">編輯</button>':'')+'</div>').join("");
  $("modelHint").textContent=scope?"把標示名稱的接腳接到內部元件，地為全電路共用。":
    doc.models.length?"點名稱放置實例，儲存時會包含元件庫。":"可畫子電路，或登記外部模型的接腳。";
  draw();properties();
}
function setView(){
  board.setAttribute("viewBox",[view.x,view.y,view.w,view.h].join(" "));
  $("zoom").textContent=Math.round(800/view.w*100)+"%";
}
function fit(){
  const xs=[100,700],ys=[100,380];
  for(const p of graph().parts){
    const geo=geometry(p,doc.models);
    xs.push(p.x-geo.w-20,p.x+geo.w+60);ys.push(p.y-geo.h-30,p.y+geo.h+30);
  }
  const x=Math.min(...xs),y=Math.min(...ys),w=Math.max(800,Math.max(...xs)-x+80),h=Math.max(480,Math.max(...ys)-y+80);
  view={x:Math.min(0,x-40),y:Math.min(0,y-40),w,h};
  setView();
}
function zoom(factor,p={x:view.x+view.w/2,y:view.y+view.h/2}){
  if(view.w*factor<180||view.w*factor>80000)return;
  view={x:p.x+(view.x-p.x)*factor,y:p.y+(view.y-p.y)*factor,w:view.w*factor,h:view.h*factor};setView();
}
function position(e){
  return new DOMPoint(e.clientX,e.clientY).matrixTransform(board.getScreenCTM().inverse());
}
function nearest(pt){
  let best=14/board.getScreenCTM().a, result=null;
  for(const pin of pins){
    const d=Math.hypot(pin.x-pt.x,pin.y-pt.y);
    if(d<best){best=d;result=pin}
  }
  return result;
}
function wireTo(pin){
  if(!pending){
    const id=pin.key.split(":")[0];
    choose(graph().parts.find(p=>p.id===id)?.type==="J"?id:null);
    pending=pin;draw();properties();
    $("hint").textContent=pin.key+" → 選擇接腳或線段 · Esc 取消";
    preview(pin);return;
  }
  const a=pending.key,b=pin.key;
  if(a!==b&&!graph().wires.some(w=>w.includes(a)&&w.includes(b))){
    if(graph().wires.length>=512){status("導線數量已達上限。",true);return}
    change(()=>graph().wires.push([a,b]));
  }
  switchTool(tool);
}
function branchAt(line,pt){
  const g=graph(), index=Number(line.dataset.wire);
  const [a,b]=g.wires[index];
  if(a===pending.key||b===pending.key){switchTool(tool);return}
  if(g.parts.length>=128||g.wires.length>510){status("接點或導線數量已達上限。",true);return}
  // Wires are orthogonal. Split the clicked leg, retaining its original elbow.
  const from=pins.find(pin=>pin.key===a), to=pins.find(pin=>pin.key===b);
  const vertical=from.vertical?Math.abs(pt.x-from.x)<Math.abs(pt.y-to.y):
    Math.abs(pt.x-to.x)<Math.abs(pt.y-from.y);
  const x=vertical?(from.vertical?from.x:to.x):grid(pt.x);
  const y=vertical?grid(pt.y):(from.vertical?to.y:from.y);
  const j=component("J",nextId(g.parts,"J"),x,y,vertical?1:0);
  const key=j.id+":0", start=pending.key;
  choose(j.id);switchTool();
  change(()=>{
    g.parts.push(j);
    g.wires.splice(index,1,[a,key],[key,b],[start,key]);
  });
}
function preview(pt){
  const match=nearest(pt);
  const end=match||pt;
  const path=pending?'<path d="'+route(pending,end)+'" class="route" stroke-dasharray="7 4"/>':"";
  $("overlay").innerHTML=path+(match?'<circle cx="'+match.x+'" cy="'+match.y+
    '" r="10" fill="#61e5bb55" stroke="#038873" stroke-width="2"/>':"");
}
function place(pt){
  if(graph().parts.length>=128){status("每張圖最多 128 個元件。",true);return}
  const custom=model(tool),type=custom?"X":tool;
  const p=component(type,nextId(graph().parts,type),grid(pt.x),grid(pt.y));
  if(custom)p.model=custom.id;
  switchTool();choose(p.id);change(()=>graph().parts.push(p));
}
board.onpointerdown=e=>{
  if(e.button!==0||drag)return;
  const pt=position(e);
  if(!["select","wire"].includes(tool)){place(pt);return}
  const pin=nearest(pt);
  const part=e.target.closest("[data-part]"), line=e.target.closest("[data-wire]");
  if(pin){
    const starting=!pending;
    wireTo(pin);
    if(starting){
      drag={pin,ptr:e.pointerId,pt,before:snapshot()}; board.setPointerCapture(e.pointerId);
    }
    return;
  }
  if(pending&&line){branchAt(line,pt);return}
  if(pending||tool==="wire")return;
  choose(part?.dataset.part,line?Number(line.dataset.wire):-1);
  if(!line){
    board.setPointerCapture(e.pointerId);
    drag={pt,clientX:e.clientX,clientY:e.clientY,ptr:e.pointerId,before:snapshot(),view:{...view},
          start:current()?{...current()}:null};
  }
  draw();properties();
};
board.onpointermove=e=>{
  const pt=position(e);
  if(drag?.pin&&current()?.type==="J"&&tool==="select"&&
     Math.hypot(pt.x-drag.pt.x,pt.y-drag.pt.y)>6){
    drag.pin=null;drag.start={...current()};switchTool();
  }
  if(!drag||drag.pin){
    if(pending||tool==="wire")preview(pt);
    else if(tool!=="select"){
      const p=component(model(tool)?"X":tool,"",grid(pt.x),grid(pt.y));
      if(p.type==="X")p.model=tool;
      $("overlay").innerHTML='<g opacity=".5">'+symbol(p,geometry(p,doc.models),doc.models,false,new Set())+'</g>';
    }
    return;
  }
  if(e.pointerId!==drag.ptr)return;
  if(drag.start){
    const part=current();
    part.x=grid(drag.start.x+pt.x-drag.pt.x);
    part.y=grid(drag.start.y+pt.y-drag.pt.y);
    draw();
  }else{
    const s=board.getScreenCTM().a;
    view.x=drag.view.x-(e.clientX-drag.clientX)/s;
    view.y=drag.view.y-(e.clientY-drag.clientY)/s;setView();
  }
};
board.onpointerup=e=>{
  if(drag?.ptr!==e.pointerId)return;
  const d=drag;drag=null;
  if(d.pin){
    const end=nearest(position(e));
    if(end&&end.key!==d.pin.key)wireTo(end);
  }else if(d.start){remember(d.before);draw()}
};
board.onpointercancel=()=>{
  if(drag?.start) Object.assign(current(),drag.start);
  drag=null;switchTool();draw();
};
board.onpointerleave=()=>{if(!pending)$("overlay").replaceChildren()};
board.onwheel=e=>{e.preventDefault();if(!drag)zoom(e.deltaY<0?.85:1/.85,position(e))};
function remove(){
  if($("remove").disabled)return;
  change(()=>{
    const g=graph();
    if(wireIndex>=0)g.wires.splice(wireIndex,1);
    else{
      g.parts=g.parts.filter(p=>p.id!==selected);
      g.wires=g.wires.filter(w=>w.every(k=>!k.startsWith(selected+":")));
    }
    choose();switchTool();
  });
}
function rotate(){
  if(!$("rotate").disabled)change(()=>current().angle=(current().angle+1)%4);
}

function properties(){
  const p=current(), out=$("properties");
  out.replaceChildren();actions();
  $("partId").textContent=p?.id||"";
  if(!p){
    out.innerHTML=wireIndex<0?'<p>選取元件可調整參數。<br>交叉導線須加接點才相通。</p>':
      '<p>導線 · '+esc(graph().wires[wireIndex].join(" ↔ "))+'</p>';
    return;
  }
  if(p.type==="X"){
    const m=model(p.model);
    out.innerHTML='<strong>'+esc(m.label)+'</strong><p>'+esc(sources[m.source])+' · '+esc(m.pins.join(", "))+'</p>'+
      (m.source==="sub"?'<button data-edit="'+m.id+'">編輯子電路</button>':'<p>'+esc(m.ref)+' · 尚未綁定求解模型</p>');
    return;
  }
  if(p.type==="P"){out.textContent="對外接腳 · "+p.pin;return}
  out.innerHTML='<strong>'+parts[p.type][0]+'</strong>';
  function field(key,label,positive=false){
    const wrap=document.createElement("label");wrap.textContent=label;
    const input=document.createElement("input");
    input.type="number";input.step="any";input.id=key;input.value=p[key];input.required=true;
    monitor(input,label,positive);
    input.onkeydown=e=>{if(e.key==="Enter")input.blur()};
    input.onchange=()=>{
      const v=input.valueAsNumber;
      if(!input.validity.valid)return;
      if(v!==p[key])change(()=>p[key]=v);
    };
    wrap.append(input);out.append(wrap);
  }
  if(p.wave){
    out.insertAdjacentHTML("beforeend",'<label>電源波形<select id="wave"><option value="dc">直流</option><option value="sin">正弦</option></select></label>');
    $("wave").value=p.wave;
    $("wave").onchange=e=>change(()=>p.wave=e.target.value);
  }
  if("value" in p)field("value",p.wave==="sin"?"峰值振幅 ("+p.type.replace("I","A")+")":parts[p.type][2],["R","C","L","D"].includes(p.type));
  if(p.wave==="sin"){field("frequency","頻率 (Hz)",true);field("offset","直流偏移 ("+(p.type==="V"?"V":"A")+")")}
  if(p.type==="D")field("ideality","理想因子 n",true);
  const tips={A:"輸出對地，Vout = 增益 × (V+ − V−)。忽略飽和與頻寬。",D:"Shockley · 300 K，無接面儲電。",J:"將多條導線接到此點即可分支。",G:"所有接地符號相通。"};
  if(tips[p.type])out.insertAdjacentHTML("beforeend","<p>"+tips[p.type]+"</p>");
}
function openModel(id){
  scope=id;stale();reset();
}
function sourceChanged(){
  const sub=$("source").value==="sub";
  $("refLabel").hidden=sub;$("modelRef").required=!sub;
  $("explain").textContent="1 至 16 個不重複接腳，每個最多 12 字。"+(sub?
    "建立後請在子電路內接線。修改會同步套用到所有實例。":"目前可放置、接線和儲存外部模型參照，尚未連接求解器。");
}
$("source").onchange=sourceChanged;
$("addModel").onclick=()=>{
  $("modelForm").reset();$("modelError").textContent="";sourceChanged();$("newModel").showModal();
};
$("cancel").onclick=()=>$("newModel").close();
$("modelForm").onsubmit=e=>{
  e.preventDefault();
  const names=$("pinNames").value.split(/[,，]/).map(s=>s.trim());
  const label=$("modelName").value.trim(), source=$("source").value, ref=$("modelRef").value.trim();
  if(!label||doc.models.some(m=>m.label===label)||!validPins(names)||(source!=="sub"&&!ref)||doc.models.length>=48){
    $("modelError").textContent="請確認名稱不重複、接腳與識別碼有效。最多 48 個模型。";return;
  }
  const m={id:nextId(doc.models,"M"),label,source,ref,pins:names};
  if(source==="sub"){
    const half=Math.ceil(names.length/2);
    m.body={wires:[],parts:names.map((pin,i)=>{
      const left=i<half, count=left?half:names.length-half;
      return {...component("P","P"+(i+1),left?100:700,240+((left?i:i-half)*2-count+1)*40,left?0:2),pin};
    })};
  }
  $("newModel").close();
  change(()=>doc.models.push(m));
  if(m.body)openModel(m.id);else switchTool(m.id);
};
$("back").onclick=()=>openModel(null);
$("parts").innerHTML=Object.entries(parts).map(([key,[name]])=>
  '<button data-place="'+key+'"><svg viewBox="-72 -46 144 92" aria-hidden="true"><g class="symbol" stroke-width="4">'+
    shapes[key]+'</g></svg>'+name+'</button>').join("");
document.addEventListener("click",e=>{
  const b=e.target.closest("button");
  if(b?.dataset.place){
    choose();switchTool(b.dataset.place);draw();properties();
  }
  if(b?.dataset.edit)openModel(b.dataset.edit);
});
$("undo").onclick=()=>historyMove(past,future);
$("redo").onclick=()=>historyMove(future,past);
$("preset").onclick=()=>{
  change(()=>{doc={...rectifier(),models:doc.models};scope=null;choose()});reset();
};
$("clear").onclick=()=>{
  change(()=>{
    const g=graph();g.parts=g.parts.filter(p=>p.type==="P");g.wires=[];
    if(!scope)doc.name="新電路";
    choose();
  });reset();
};
$("select").onclick=()=>switchTool();
$("wire").onclick=()=>switchTool(tool==="wire"?"select":"wire");
$("fit").onclick=fit;$("minus").onclick=()=>zoom(1.2);$("plus").onclick=()=>zoom(1/1.2);
$("remove").onclick=remove;$("rotate").onclick=rotate;
window.addEventListener("keydown",e=>{
  if($("newModel").open||e.target.matches("input,select,textarea"))return;
  const k=e.key.toLowerCase();
  if(k==="escape"){board.onpointercancel();choose();draw();properties();return}
  if(drag)return;
  if(e.ctrlKey||e.metaKey){
    if(["z","y","s"].includes(k)){
      e.preventDefault();
      $(k==="s"?"save":k==="y"||e.shiftKey?"redo":"undo").click();
    }
  }else if(k==="r")rotate();
  else if(k==="delete"||k==="backspace")remove();
  else if(k==="w")switchTool("wire");
});
$("save").onclick=()=>download(new Blob([JSON.stringify(doc,null,2)],{type:"application/json"}),"circuit.json");
$("load").onclick=()=>$("file").click();
$("file").onchange=async e=>{
  const file=e.target.files[0];if(!file)return;
  e.target.value="";
  try{
    if(file.size>2*1024*1024)throw Error("檔案超過 2 MiB");
    const loaded=checkDocument(JSON.parse(await file.text()));
    change(()=>{doc=loaded;scope=null;choose()});reset();
    status("已載入電路圖。");
  }catch(err){status("無法載入。"+err.message,true)}
};
$("mode").onchange=e=>change(()=>doc.analysis.mode=e.target.value);
$("method").onchange=e=>change(()=>doc.analysis.method=e.target.value);
$("rtol").onchange=e=>change(()=>doc.analysis.rtol=Number(e.target.value));
monitor($("maxStep"),"內部步長上限",true,true);
$("maxStep").onchange=e=>{
  const input=e.target;
  if(!input.validity.valid)return;
  if(!input.value) change(()=>delete doc.analysis.max_step);
  else change(()=>doc.analysis.max_step=input.valueAsNumber/1e6);
};
for(const [key,factor] of [["stop",1000],["step",1e6]]){
  monitor($(key),"時間",true);
  $(key).onchange=e=>{
    const v=e.target.valueAsNumber/factor;
    if(Number.isFinite(v)&&v>0)change(()=>doc.analysis[key]=v);
    else status("請輸入大於零的時間。",true);
  };
}
let busy=false;
$("run").onclick=async()=>{
  if(scope||busy)return;
  const request=revision;
  busy=true;$("run").disabled=true;invalidate();status("正在求解…");
  try{
    const response=await fetch("/api/circuit",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(doc)});
    const data=await response.json();
    if(request!==revision)return;
    if(!response.ok)throw Error(data.error);
    status("求解完成 · "+data.time.length+" 個工作點 · 線性求解 "+data.linear_solves+" 次");
    display(data);
  }catch(err){if(request===revision)status(err.message,true)}
  finally{busy=false;actions()}
};
reset();
if(location.protocol==="file:"){
  $("device").hidden=true;
  status("離線編輯模式。存成 JSON 後可在本機服務開啟並求解。");
}else status("可直接執行範例，或清空畫布建立電路。");
