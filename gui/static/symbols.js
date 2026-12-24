import {esc,labels} from "./schematic-data.js";

export const shapes = {
  R:'<path d="M-60 0H-30l5-10 10 20 10-20 10 20 10-20 10 20 5-10H60"/>',
  C:'<path d="M-60 0H-7m0-23v46M60 0H7m0-23v46"/>',
  L:'<path d="M-60 0H-36a9 10 0 0 1 18 0 9 10 0 0 1 18 0 9 10 0 0 1 18 0 9 10 0 0 1 18 0H60"/>',
  A:'<path d="M-60 -20H-32M-60 20H-32M-32 -40V40L36 0Z M36 0H60M-25 -18h12m-6 -6v12M-25 18h12"/>',
  D:'<path d="M-60 0H-16M16 0H60M16-22v44"/><path d="M-16-22V22L16 0Z" fill="currentColor"/>',
  V:'<path d="M-60 0H-24M60 0H24"/><circle r="24"/><path d="M-16 0h12m-6 -6v12m14 0v-12"/>',
  I:'<path d="M-60 0H-24M60 0H24"/><circle r="24"/><path d="M-14 0H14M4 -9L14 0L4 9"/>',
  G:'<path d="M0 -40V0M-22 0H22M-14 8H14M-6 16H6"/>',
  J:'<circle r="6" fill="currentColor"/>',
  P:'<path d="M-32 -14H16L32 0L16 14H-32Z M32 0H60"/>'
};
const units={R:"Ω",C:"F",L:"H",V:"V",I:"A",D:"A",A:"×"};
export function param(p){
  if(p.value===undefined) return "";
  const [scale,prefix]=[[1e9,"G"],[1e6,"M"],[1e3,"k"],[1,""],[1e-3,"m"],[1e-6,"µ"],[1e-9,"n"],[1e-12,"p"]]
    .find(([n])=>Math.abs(p.value)>=n)||[1,""];
  const v=Number((p.value/scale).toPrecision(4));
  return (p.type==="D"?"Is ":"")+v+" "+prefix+units[p.type]+(p.wave==="sin"?" ∿ "+p.frequency+" Hz":"");
}
const text=(x,y,s,cls="",anchor="middle")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" class="'+cls+'">'+esc(s)+'</text>';
export function geometry(p,models){
  const names=labels(p,models);
  const half=Math.ceil(names.length/2);
  let positions=[[-60,0],[60,0]], w=52,h=28;
  switch(p.type){
    case "A": positions=[[-60,-20],[-60,20],[60,0]];h=42;break;
    case "G": positions=[[0,-40]]; w=24;break;
    case "J": positions=[[0,0]];w=h=11;break;
    case "P": positions=[[60,0]];break;
    case "X":
      w=100;h=20*half+6;
      positions=names.map((_,i)=>i<half?[-120,(2*i-half+1)*20]:[120,(2*(i-half)-names.length+half+1)*20]);
      break;
  }
  const rotate=([x,y])=>[[x,y],[-y,x],[-x,-y],[y,-x]][p.angle];
  const pins=positions.map(([dx,dy],i)=>{
    const [x,y]=rotate([dx,dy]);
    return {x:p.x+x,y:p.y+y,key:p.id+":"+i,name:names[i],dx,dy,vertical:p.type==="G"?!(p.angle%2):!!(p.angle%2)};
  });
  return {pins,w:p.angle%2?h:w,h:p.angle%2?w:h};
}
export function symbol(p,geo,models,chosen,attached){
  const {w,h,pins}=geo;
  let shape=shapes[p.type], caption="";
  if(p.type==="X"){
    const model=models.find(m=>m.id===p.model);
    const hh=20*Math.ceil(pins.length/2)+6;
    shape='<rect x="-98" y="'+(-hh)+'" width="196" height="'+2*hh+'" rx="6" fill="#edf4ff"/>';
    for(const pin of pins){
      const sx=Math.sign(pin.dx);
      const label=pin.name.length>7?pin.name.slice(0,6)+"…":pin.name;
      shape+='<path d="M'+pin.dx+' '+pin.dy+'h'+(-22*sx)+'"/><g stroke="none">'+
        text(sx*90,pin.dy+5,label,"pinName",sx<0?"start":"end")+'</g>';
    }
    caption=text(0,-h-12,p.id+" · "+model.label.slice(0,16));
  } else if(p.type==="P"){
    caption=text(0,-h-5,p.pin);
  } else if(!["G","J"].includes(p.type)){
    caption=p.angle%2?text(w+9,-4,p.id,"","start")+text(w+9,16,param(p),"param","start"):
      text(0,-h-7,p.id)+text(0,h+16,param(p),"param");
  }
  let html='<g transform="translate('+p.x+' '+p.y+')" data-part="'+p.id+'" class="'+(chosen?"chosen":"")+'">';
  html+='<rect class="box" x="'+(-w-3)+'" y="'+(-h-3)+'" width="'+(2*w+6)+'" height="'+(2*h+6)+'" rx="7"/>';
  html+='<g class="symbol" transform="rotate('+p.angle*90+')">'+shape+'</g>'+caption+'</g>';
  for(const pin of pins){
    const busy=attached.has(pin.key)||p.type==="J";
    html+='<g data-pin="'+pin.key+'" transform="translate('+pin.x+' '+pin.y+')"><title>'+esc(p.id+" · "+pin.name)+'</title>'+
      '<circle r="10" fill="transparent"/><circle r="'+(busy?4:5)+'" class="dot '+(busy?"busy":"")+'"/></g>';
  }
  return html;
}
export function route(a,b){
  return "M"+a.x+" "+a.y+(a.vertical?"V"+b.y+"H"+b.x:"H"+b.x+"V"+b.y);
}
