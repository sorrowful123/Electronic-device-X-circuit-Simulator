const $ = id => document.getElementById(id);
const colors = {n:"#2568c4",p:"#c45827",j:"#00776c"};
const fmt = (x, precision=5) => x === 0 ? "0" :
  Math.abs(x)<.001 || Math.abs(x)>=1e5 ? x.toExponential(precision-1) : String(+x.toPrecision(precision));
const biasText = v => (v>0?"+":"") + fmt(v,7)+" V";
let data, selected, traces, positions, cursorX;
let bias = 0, locationUm = 2;

function text(x,y,label,anchor="middle"){
  return '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+label+'</text>';
}
function line(x1,y1,x2,y2,color="#dce5ed",dash=""){
  return '<path d="M'+x1+' '+y1+'L'+x2+' '+y2+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
}
function scale(values, logarithm){
  const low=Math.min(...values), high=Math.max(...values);
  if(logarithm==="signed"){
    const transform=y=>Math.sign(y)*Math.log10(1+Math.abs(y)/1e-5);
    const ticks=[-1e-2,-1e-4,0,1e-4,1e-2,1,100,1e4].filter(y=>
      transform(y)>=transform(low)-1 && transform(y)<=transform(high)+1);
    return {transform, ticks, lower:Math.min(-1,transform(low),...ticks.map(transform))-.35,
      upper:Math.max(1,transform(high),...ticks.map(transform))+.35};
  }
  if(logarithm==="positive"){
    const lower=Math.floor(Math.log10(low)), upper=Math.ceil(Math.log10(high));
    const ticks=[];
    for(let i=lower;i<=upper;i+=Math.max(1,Math.ceil((upper-lower)/6)))ticks.push(10**i);
    return {transform:Math.log10,ticks,lower:lower-.2,upper:upper+.2};
  }
  const delta=high-low, pad=delta===0?Math.max(1,Math.abs(high)*.1):delta*.06;
  const lower=low-pad, upper=high+pad;
  const raw=(upper-lower)/5, power=10**Math.floor(Math.log10(raw));
  const step=[1,2,2.5,5,10].find(n=>n*power>=raw)*power, ticks=[];
  for(let i=Math.ceil(lower/step);i<=Math.floor(upper/step);i++)ticks.push(i*step);
  return {transform:y=>y, ticks, lower, upper};
}
function axes(id, xlo, xhi, xticks, xunit, yunit, values, logarithm){
  const svg=$(id), w=svg.clientWidth, h=svg.clientHeight;
  const left=62, right=w-13, top=26, bottom=h-42;
  const {transform,ticks,lower,upper}=scale(values,logarithm);
  const x=t=>left+(t-xlo)/(xhi-xlo)*(right-left);
  const y=v=>bottom-(transform(v)-lower)/(upper-lower)*(bottom-top);
  let html=text(0,12,yunit,"start")+text(right,h-3,xunit,"end");
  if(id==="fieldPlot"){
    html+='<rect x="'+left+'" y="'+top+'" width="'+(x(2)-left)+'" height="'+(bottom-top)+'" fill="#fff8f4"/>'+
      '<rect x="'+x(2)+'" y="'+top+'" width="'+(right-x(2))+'" height="'+(bottom-top)+'" fill="#f5f9ff"/>'+
      text(x(1),15,"P")+text(x(3),15,"N")+line(x(2),top,x(2),bottom,"#8da5b9","4 3");
  }
  for(const tick of ticks){
    html+=line(left,y(tick),right,y(tick),tick===0?"#98aebf":"#dce5ed")+
      text(left-8,y(tick)+4,fmt(tick,3),"end");
  }
  html+=line(left,bottom,right,bottom,"#bdcddb");
  for(const t of xticks)html+=text(x(t),bottom+18,t);
  return {x,y,left,right,top,bottom,svg,html};
}

function drawIV(){
  const log=$("log").checked;
  const good=data.points.filter(s=>s.status==="ok");
  const ticks=$("iv").clientWidth<335?[-.2,0,.2,.4]:[-.2,-.1,0,.1,.2,.3,.4];
  const chart=axes("iv",-.2,.4,ticks,"陽極偏壓 (V)","A/m²",good.map(p=>p.current),log?"signed":"");
  const {x,y,top,bottom,svg}=chart;
  let path="",move=true;
  for(const p of data.points){
    if(p.status!=="ok"){move=true;continue;}
    path+=(move?"M":"L")+x(p.bias)+" "+y(p.current);
    move=false;
  }
  let html=chart.html+line(x(bias),top,x(bias),bottom,"#4d8c88","4 3")+
    '<path stroke="#00776c" stroke-width="2.4" fill="none" d="'+path+'"/>';
  for(const p of good){
    const active=p.bias===bias;
    html+='<circle data-bias="'+p.bias+'" cx="'+x(p.bias)+'" cy="'+y(p.current)+
      '" r="'+(active?6:p.kind==="target"?4:2.5)+'" stroke="#00776c" stroke-width="2" fill="'+
      (active?"#13c9aa":"white")+'"><title>'+biasText(p.bias)+' · '+fmt(p.current)+' A/m²</title></circle>';
  }
  svg.innerHTML=html;
  svg.onclick=e=>{
    const pos=e.clientX-svg.getBoundingClientRect().left;
    const near=good.reduce((a,b)=>Math.abs(x(a.bias)-pos)<Math.abs(x(b.bias)-pos)?a:b);
    choose(near.bias);
  };
  $("ivNote").textContent="點選曲線切換偏壓。"+(log?
    "縱軸保留正負號，以 10⁻⁵ A/m² 為對稱對數尺度，方便觀察逆偏電流。":
    "線性刻度下逆偏電流接近零，切換對稱對數可查看細節。");
}

function readProbe(userMoved=false){
  const i=Number($("probe").value);
  // Keep the requested location across vertex / edge-centre switches.
  if(userMoved)locationUm=positions[i];
  $("position").textContent=fmt(positions[i])+" µm";
  $("reading").textContent=traces.map(([label,,values])=>label+" "+fmt(values[i],4)).join("   ");
  const px=cursorX(positions[i]);
  $("marker").setAttribute("x1",px);
  $("marker").setAttribute("x2",px);
}
function drawProfile(){
  const p=selected;
  const profiles={
    carriers:["m⁻³ · log",data.x,[["電子","n",p.n],["電洞","p",p.p]],"positive"],
    potential:["V",data.x,[["電位","j",p.psi]]],
    field:["V/m",data.mid,[["電場","j",p.field]]],
    current:["A/m²",data.mid,[["電子","n",p.jn],["電洞","p",p.jp],
      ["總和","j",p.jn.map((v,i)=>v+p.jp[i])]]],
    doping:["m⁻³",data.x,[["施體 − 受體","j",data.doping]]],
    rate:["m⁻³ s⁻¹",data.x,[["淨復合率","j",p.recombination]]]
  };
  const [unit,coordinates,series,log]=profiles[$("profile").value];
  traces=series;
  positions=coordinates.map(z=>z*1e6);
  const chart=axes("fieldPlot",0,4,[0,1,2,3,4],"位置 (µm)",unit,series.flatMap(s=>s[2]),log);
  const {x,y,svg,top,bottom,left,right}=chart;
  cursorX=x;
  let html=chart.html;
  $("legend").innerHTML=series.map(([label,key])=>'<span><i class="'+key+'"></i>'+label+'</span>').join("");
  for(const [label,key,values] of series){
    const points=values.map((v,i)=>x(positions[i]).toFixed(2)+","+y(v).toFixed(2)).join(" ");
    html+='<polyline points="'+points+'" stroke="'+colors[key]+'" stroke-width="2.1" '+
      (label==="總和"?"stroke-dasharray='6 3' ":"")+'fill="none" stroke-linejoin="round"/>';
  }
  svg.innerHTML=html+'<line id="marker" stroke="#486681" y1="'+top+'" y2="'+bottom+'"/>';
  const probe=$("probe");
  probe.max=positions.length-1;
  function move(pos){
    probe.value=Math.round((pos-positions[0])/(positions.at(-1)-positions[0])*(positions.length-1));
    readProbe();
  }
  svg.onclick=e=>{
    locationUm=Math.min(4,Math.max(0,4*(e.clientX-svg.getBoundingClientRect().left-left)/(right-left)));
    move(locationUm);
  };
  move(locationUm);
}

function choose(value){
  bias=value;
  selected=data.points.find(p=>p.bias===bias && p.status==="ok");
  $("bias").value=String(value);
  $("volts").textContent=biasText(value).slice(0,-2);
  $("potential").textContent=fmt(selected.psi.at(-1)-selected.psi[0],6);
  $("density").textContent=fmt(selected.current,6);
  $("spread").textContent=fmt(selected.spread,3);
  $("regime").textContent=value===0?"熱平衡":value>0?"順向偏壓":"逆向偏壓";
  $("explain").textContent=value===0?
    "外加電壓為零，接面內仍有內建電場。漂移與擴散互相抵消，電子及電洞的淨電流皆為零。":
    (value>0?"順偏降低位障，載子注入增加。":"逆偏提高位障，電流方向由 N 指向 P。")+
    (data.parameters.srh?"切換到淨復合率，正值表示復合，負值表示產生。":"關閉 SRH 時，兩種載子的電流分別守恆。");
  for(const tr of $("rows").querySelectorAll("tr[data-v]"))tr.classList.toggle("active",Number(tr.dataset.v)===bias);
  drawIV();
  drawProfile();
}

function diagnostics(){
  let targets=0,extra=0;
  $("rows").replaceChildren();
  $("bias").replaceChildren();
  for(const p of data.points){
    const ok=p.status==="ok",aux=p.kind==="auxiliary";
    const tr=$("rows").insertRow();
    const first=tr.insertCell();
    if(ok){
      if(aux)extra++;else targets++;
      const name=biasText(p.bias)+(aux?" · 補點":"");
      $("bias").add(new Option(name,p.bias));
      tr.dataset.v=p.bias;
      const button=document.createElement("button");
      button.textContent=biasText(p.bias);
      button.onclick=()=>choose(p.bias);
      first.append(button);
    }else first.textContent=biasText(p.bias);
    tr.insertCell().textContent=ok?(aux?"補點":"收斂"):p.status==="failed"?"失敗":"略過";
    for(const key of ["current","spread","iterations","residual","update"])
      tr.insertCell().textContent=ok?fmt(p[key]):"—";
    if(p.message || p.retries.length){
      const td=$("rows").insertRow().insertCell();
      td.colSpan=7;
      td.textContent=[p.message,...p.retries].filter(Boolean).join(" · ");
    }
  }
  const total=data.points.filter(p=>p.kind==="target").length;
  $("count").textContent=targets+" / "+total+" 目標點，"+extra+" 補點";
  $("diagnostics").hidden=false;
  $("diagnostics").open=targets!==total;
  $("status").textContent=targets===total?"已完成 "+targets+" 個偏壓點":"部分偏壓未求得，請見收斂紀錄。";
  $("status").classList.toggle("error",targets!==total);
}

function invalidate(message="設定已變更，請重新掃描。"){
  selected=data=null;
  $("results").hidden=$("diagnostics").hidden=true;
  $("json").disabled=$("csv").disabled=true;
  $("empty").hidden=false;
  $("notice").textContent=message;
  $("status").textContent="";
  $("loader").hidden=true;
}
function display(doc){
  data=doc;
  diagnostics();
  const valid=data.points.filter(p=>p.status==="ok");
  $("json").disabled=$("csv").disabled=false;
  if(!valid.length){
    $("notice").textContent="本次沒有收斂的偏壓點";
    return;
  }
  $("empty").hidden=true;
  $("results").hidden=false;
  choose(valid.some(p=>p.bias===bias)?bias:0);
}
async function request(settings){
  const response=await fetch("/api/pn",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify(settings)});
  const reply=await response.json();
  if(!response.ok)throw Error(reply.error||"無法完成掃描");
  return reply;
}
async function run(){
  if($("inputs").disabled)return;
  const settings={na:Number($("na").value),nd:Number($("nd").value),
    segments:Number($("segments").value),srh:$("srh").checked};
  invalidate("正在求解熱平衡與正逆偏");
  $("loader").hidden=false;
  $("inputs").disabled=true;
  $("run").textContent="求解中…";
  try{
    display(await request(settings));
  }catch(error){
    invalidate("未能完成掃描");
    $("status").classList.add("error");
    $("status").textContent=error.message;
  }finally{
    $("inputs").disabled=false;
    $("run").textContent="執行偏壓掃描";
    $("loader").hidden=true;
  }
}
function exportFile(text,type,name){
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([text],{type}));
  a.download=name;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}
$("csv").onclick=()=>{
  const rows=["bias_V,kind,status,current_A_m2,spread_A_m2,iterations,residual,update,message,retries"];
  for(const p of data.points){
    const values=[p.bias,p.kind,p.status,p.current,p.spread,p.iterations,p.residual,p.update];
    for(const s of [p.message,p.retries.join(" | ")])values.push('"'+s.replaceAll('"','""')+'"');
    rows.push(values.join(","));
  }
  exportFile(rows.join("\r\n"),"text/csv","pn-scan.csv");
};
$("json").onclick=()=>exportFile(JSON.stringify(data),"application/json","pn.json");
$("settings").oninput=()=>invalidate();
$("settings").onsubmit=e=>{e.preventDefault();run();};
$("profile").onchange=drawProfile;
$("bias").onchange=()=>choose(Number($("bias").value));
$("log").onchange=drawIV;
$("probe").oninput=()=>readProbe(true);
window.addEventListener("resize",()=>{if(selected){drawIV();drawProfile();}});
run();
