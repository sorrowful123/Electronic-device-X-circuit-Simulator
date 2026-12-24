import {$,esc} from "./schematic-data.js";

let result, signals, start;
export function invalidate(){
  result=null;
  $("results").hidden=true;
}
const fmt=x=>Number(x.toPrecision(6)).toString();
function stepChart(){
  const log=result.vsvo;
  $("vsvoStats").hidden=!log;
  if(!log)return;
  const first=result.time[start], end=result.time.at(-1);
  const visible=log.attempts.filter(a=>a.end>first);
  const accepted=visible.filter(a=>a.reason==="accepted");
  const widths=accepted.map(a=>(a.end-a.start)*1e6);
  const count1=accepted.filter(a=>a.order===1).length;
  $("orders").innerHTML='<span>BDF1　'+count1+'</span><span>BDF2　'+(accepted.length-count1)+
    '</span><span>拒步　'+(visible.length-accepted.length)+'</span>';
  const plot=$("stepPlot"), w=plot.clientWidth, h=plot.clientHeight;
  const logs=visible.map(a=>Math.log10((a.end-a.start)*1e6));
  const low=Math.min(...logs), high=Math.max(...logs);
  const span=Math.max(high-low,.1), mid=(high+low)/2;
  const x=t=>75+(w-105)*(t-first)/(end-first);
  const y=v=>12+(h-50)*(.5-(v-mid)/span);
  const text=(a,b,s)=>'<text x="'+a+'" y="'+b+'" font-size="12" fill="#587188">'+s+'</text>';
  let svg=text(w-21,h-5,"ms");
  for(let j=0;j<=2;j++){
    const v=mid+span*(j/2-.5), t=first+(end-first)*j/2;
    svg+='<path d="M75 '+y(v)+'H'+(w-30)+'" stroke="#dce6ed"/>'+
      text(2,y(v)+4,Number((10**v).toPrecision(3)))+
      text(x(t)-10,h-16,Number((t*1e3).toPrecision(4)));
  }
  const marks=["","",""];
  visible.forEach((a,i)=>{
    const k=a.reason==="accepted"?a.order-1:2;
    const at="M"+x(a.end).toFixed(2)+" "+y(logs[i]).toFixed(2);
    marks[k]+=at+(k===2?"m-3 -3l6 6m0 -6l-6 6":"h.1");
  });
  ["#7054b0","#007869","#cc5015"].forEach((color,k)=>{
    svg+='<path d="'+marks[k]+'" fill="none" stroke="'+color+'" stroke-linecap="round" stroke-width="'+[5,3,1.8][k]+'"/>';
  });
  plot.innerHTML=svg+'<line id="stepCursor" y1="8" y2="'+(h-30)+'" stroke="#406a93"/>';
  $("stepNote").textContent="目前時段按試步結束時間統計，縱軸為對數。接受步長 "+
    fmt(Math.min(...widths))+" – "+fmt(Math.max(...widths))+" µs。全程上限 "+fmt(log.max_step*1e6)+
    " µs，初始與額外取樣共 "+log.output_solves+" 次線性求解。";
}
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
  if(result.vsvo){
    $("stepCursor").setAttribute("x1",px);
    $("stepCursor").setAttribute("x2",px);
  }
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
  stepChart();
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
for(const id of ["plot","stepPlot"]) $(id).onclick=e=>{
  const rect=e.currentTarget.getBoundingClientRect();
  $("cursor").value=start+Math.round((e.clientX-rect.left-75)/(rect.width-105)*(result.time.length-1-start));
  readout();
};
window.addEventListener("resize",()=>{if(result){stepChart();readout()}});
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
$("stepCsv").onclick=()=>{
  const rows=["start_s,end_s,step_s,order,scaled_error,reason,linear_solves"];
  for(const a of result.vsvo.attempts)
    rows.push([a.start,a.end,a.end-a.start,a.order,a.error??"",a.reason,a.linear_solves].join(","));
  download(new Blob([rows.join("\r\n")],{type:"text/csv"}),"vsvo-steps.csv");
};
