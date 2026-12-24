// File format v1. The backend uses pin identity, never screen coordinates.
export const parts = {
  R:["電阻",1000,"電阻 (Ω)"], C:["電容",1e-6,"電容 (F)"], L:["電感",.001,"電感 (H)"],
  A:["放大器",10,"差動增益 (V/V)"], D:["二極體",1e-12,"飽和電流 (A)"],
  V:["電壓源",1,"電壓 (V)"], I:["電流源",.001,"電流 (A)"], G:["接地"], J:["接點"]
};
export const sources = {sub:"子電路",device:"元件模擬",nn:"神經網路",compact:"緊湊模型",other:"其他模型"};
export const $ = id => document.getElementById(id);
export const esc = value => String(value).replaceAll("&","&amp;").replaceAll("<","&lt;")
  .replaceAll(">","&gt;").replaceAll('"',"&quot;");
export const nextId = (list,prefix) => {
  let i=1;
  while(list.some(p=>p.id===prefix+i)) i++;
  return prefix+i;
};
export function component(type,id,x,y,angle=0){
  const part={type,id,x,y,angle};
  if(parts[type]?.length>1) part.value=parts[type][1];
  if(type==="D") part.ideality=1;
  if(["V","I"].includes(type)) Object.assign(part,{wave:"dc",frequency:50,offset:0});
  return part;
}
export function rectifier(){
  return {version:1,name:"半波整流與濾波",models:[],analysis:{mode:"tran",method:"be",stop:.2,step:.0001},
    parts:[
      {...component("V","V1",120,240,1),value:5,wave:"sin"},
      {...component("R","R1",240,120),value:100},
      component("D","D1",400,120), component("R","R2",680,240,1),
      {...component("C","C1",520,240,1),value:47e-6},
      component("J","J1",520,120), component("J","J2",520,360), component("G","G1",520,440)
    ],
    wires:[["V1:0","R1:0"],["R1:1","D1:0"],["D1:1","J1:0"],["J1:0","C1:0"],
      ["J1:0","R2:0"],["C1:1","J2:0"],["R2:1","J2:0"],["V1:1","J2:0"],["J2:0","G1:0"]]};
}
export function labels(p,models){
  if(p.type==="X") return models.find(m=>m.id===p.model).pins;
  if(p.type==="A") return ["+","−","OUT"];
  if(p.type==="P") return [p.pin];
  if(p.type==="G"||p.type==="J") return [p.type];
  return p.type==="D"?["A","K"]:["+","−"];
}
export function validPins(pins){
  return Array.isArray(pins)&&pins.length>0&&pins.length<=16&&pins.every(s=>typeof s==="string"
    &&s.trim()===s&&s.length&&s.length<=12)&&new Set(pins).size===pins.length;
}
export function checkDocument(data){
  const check = ok=>{if(!ok) throw Error("無效的電路圖格式、參數或接腳");};
  const ids = (items,n) => {
    check(Array.isArray(items)&&items.length<=n);
    check(items.every(p=>typeof p?.id==="string"&&/^[A-Za-z][A-Za-z0-9_]{0,31}$/.test(p.id)));
    check(new Set(items.map(p=>p.id)).size===items.length);
  };
  function graph(g,model){
    ids(g.parts,128);
    const pins=new Set(), ports=[];
    for(const p of g.parts){
      check(typeof p.type==="string"&&(Object.hasOwn(parts,p.type)||p.type===(model?"P":"X")));
      check([p.x,p.y].every(z=>Number.isFinite(z)&&Math.abs(z)<=30000));
      check([0,1,2,3].includes(p.angle));
      if(p.type==="X") check(data.models.some(m=>m.id===p.model));
      if(p.type==="P") ports.push(p.pin);
      if(parts[p.type]?.length>1) check(Number.isFinite(p.value));
      if(p.type==="D") check(Number.isFinite(p.ideality));
      if(["V","I"].includes(p.type)) check(["dc","sin"].includes(p.wave)&&
        Number.isFinite(p.frequency)&&Number.isFinite(p.offset));
      labels(p,data.models).forEach((_,i)=>pins.add(p.id+":"+i));
    }
    if(model) check(ports.length===model.pins.length&&model.pins.every(pin=>ports.includes(pin)));
    check(Array.isArray(g.wires)&&g.wires.length<=512);
    for(const pair of g.wires) check(Array.isArray(pair)&&pair.length===2&&pair[0]!==pair[1]&&pair.every(k=>pins.has(k)));
  }
  check(data?.version===1&&typeof data.name==="string"&&data.name.length<=80);
  ids(data.models,48);
  for(const m of data.models){
    check(!Object.hasOwn(parts,m.id)&&!["wire","select"].includes(m.id));
    check(typeof m.label==="string"&&m.label.trim()&&m.label.length<=32&&typeof m.ref==="string"
      &&m.ref.length<=100&&typeof m.source==="string"&&Object.hasOwn(sources,m.source)&&validPins(m.pins));
    if(m.source==="sub") graph(m.body,m);
  }
  graph(data,null);
  const a=data.analysis;
  check(["dc","tran"].includes(a.mode)&&Number.isFinite(a.stop)&&Number.isFinite(a.step)&&a.step>0&&a.stop>0);
  if(!Object.hasOwn(a,"method")) a.method="be";
  check(["be","trap","bdf2","sdirk2","vsvo"].includes(a.method));
  if(Object.hasOwn(a,"rtol")) check([1e-4,1e-5,1e-6].includes(a.rtol));
  if(Object.hasOwn(a,"max_step")) check(Number.isFinite(a.max_step)&&a.max_step>0);
  return data;
}
