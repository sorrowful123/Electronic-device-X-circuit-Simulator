import {$,esc} from "./schematic-data.js";

let result, signals, start;
export function invalidate(){
  result=null;
  $("results").hidden=true;
}
const fmt=x=>Number(x.toPrecision(6)).toString();
function readout(){
  const signal=signals[$("trace").selectedIndex];
  const i=Number($("cursor").value), data=signal.data.slice(start);
  const low=Math.min(...data), high=Math.max(...data);
  const rows=[["時間",fmt(result.time[i]*1000)+" ms"],["探針",fmt(signal.data[i])+" "+signal.unit]];
  if(data.length>1) rows.push(["最小值",fmt(low)],["最大值",fmt(high)],
    ["峰對峰 ("+signal.unit+")",fmt(high-low),"ripple"]);
  rows.push(["最大 KCL 誤差",result.kcl.toExponential(2)+" A"]);
  $("metrics").innerHTML=rows.map(([k,v,id])=>'<div class="row">'+k+'<strong '+(id?'id="'+id+'"':'')+'>'+v+'</strong></div>').join("");
  if(data.length===1)return;
  const plot=$("plot"), w=plot.clientWidth, h=plot.clientHeight;
  const x=k=>75+(w-105)*k/(data.length-1), y=v=>20+(h-58)*(1-(v-low)/(high-low||1));
  const text=(a,b,s)=>'<text x="'+a+'" y="'+b+'" font-size="12" fill="#587188">'+s+'</text>';
  let drawing=text(4,12,signal.unit)+text(w-20,h-5,"ms");
  for(let k=0;k<=4;k++){
    const yy=20+(h-58)*k/4, j=Math.round((data.length-1)*k/4);
    drawing+='<path d="M75 '+yy+'H'+(w-30)+'" stroke="#dde6ed"/>'+
      text(2,yy+4,Number((high-(high-low)*k/4).toPrecision(4)))+
      text(x(j)-10,h-16,Number((result.time[start+j]*1000).toPrecision(4)));
  }
  const px=x(i-start);
  plot.innerHTML=drawing+'<polyline stroke="#007d72" stroke-width="2.3" fill="none" points="'+
    data.map((v,k)=>x(k)+","+y(v)).join(" ")+'"/><path d="M'+px+' 15V'+(h-30)+'" stroke="#406a93"/>'+
    '<circle r="5" fill="#0d8e80" stroke="white" cx="'+px+'" cy="'+y(signal.data[i])+'"/>';
}
function range(){
  const end=result.time.at(-1);
  start=$("span").value==="20"?result.time.findIndex(t=>t>=end-.020-1e-12):0;
  if(start===result.time.length-1) start=0;
  $("cursor").min=start;
  $("cursor").max=result.time.length-1;
  $("cursor").value=$("cursor").max;
  readout();
}
export function display(response){
  result=response;
  signals=[];
  const pinNames=Object.entries(result.nodes);
  for(const [node,data] of Object.entries(result.voltage)){
    const pins=pinNames.filter(([,n])=>node===n).map(([p])=>p);
    if(node!=="0") signals.push({name:"V · "+node+" ("+pins.slice(0,3).join(", ")+")",data,unit:"V",node});
  }
  for(const [id,data] of Object.entries(result.current)) signals.push({name:"I · "+id,data,unit:"A"});
  $("trace").innerHTML=signals.map(s=>'<option>'+esc(s.name)+'</option>').join("");
  $("trace").selectedIndex=Math.max(0,signals.findIndex(s=>s.node&&s.node===result.nodes["D1:1"]));
  for(const id of ["span","cursor","plot"]) $(id).hidden=result.time.length===1;
  const canZoom=result.time.at(-1)>.02 && result.time[1]<=.020+1e-12;
  $("span").options[0].disabled=!canZoom;
  $("span").value=canZoom?"20":"0";
  $("results").hidden=false;
  range();
  $("results").scrollIntoView({block:"nearest",behavior:"smooth"});
}
$("trace").onchange=readout;
$("span").onchange=range;
$("cursor").oninput=readout;
$("plot").onclick=e=>{
  const rect=$("plot").getBoundingClientRect();
  $("cursor").value=start+Math.round((e.clientX-rect.left-75)/(rect.width-105)*(result.time.length-1-start));
  readout();
};
window.addEventListener("resize",()=>{if(result)readout()});
export function download(blob,name){
  const a=document.createElement("a");
  a.href=URL.createObjectURL(blob);a.download=name;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),2000);
}
$("csv").onclick=()=>{
  const lines=[["time_s",...signals.map(s=>'"'+s.name+' ('+s.unit+')"')].join(",")];
  result.time.forEach((t,i)=>lines.push([t,...signals.map(s=>s.data[i])].join(",")));
  download(new Blob([lines.join("\r\n")],{type:"text/csv"}),"circuit.csv");
};
