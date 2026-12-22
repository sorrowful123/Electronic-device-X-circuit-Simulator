import {number, units} from "./plot.js";

const $ = id => document.getElementById(id);
export const meshNames = {manual:"手動", rules:"規則式", adaptive:"自適應"};
export const generated = () => Object.hasOwn(meshNames, $("mesh").value);
const defaults = {
  start:"0", limit:"4096", target:"32", minimum:"2", power:"0.5", maxStep:"",
  resolution:"2", tolerance:"", growth:"", seed:"manual", threshold:"0.01", rounds:"12"
};
const control = key => $(key === "minimum" ? "minimumCount" : key);
const nodes = () => Array.from($("intervals").children);

export function options(rows, extra={}) {
  return {...defaults,...extra,rows};
}

export function validOptions(obj) {
  if (!obj || !Array.isArray(obj.rows) || !obj.rows.length || obj.rows.length > 256 ||
      !Object.keys(defaults).every(key => typeof obj[key] === "string") ||
      !["manual","rules"].includes(obj.seed)) return false;
  return obj.rows.every(r => r && (("width" in Object(r)) !== ("end" in Object(r))) &&
    Object.values(r).every(v => typeof v === "string") &&
    (("count" in r && "ratio" in r && !("h1" in r || "h2" in r)) ||
     ("h1" in r && !("ratio" in r || "count" in r))));
}

function readInterval(block) {
  const get = key => block.querySelector("."+key).value;
  const mode = get("spacing") === "count" ?
    {count:get("n"),ratio:get("ratio")} : {h1:get("h1"),h2:get("h2")};
  return {[get("extent")]:get("extentValue"), ...mode};
}

export function readOptions() {
  const values = Object.fromEntries(Object.keys(defaults).map(key => [key,control(key).value]));
  return options(nodes().map(readInterval), values);
}

// Only interval boundaries are needed for painting. Python generates all interior points.
export function boundaries() {
  const parsed = s => s.trim() ? Number(s) : NaN;
  const points = [parsed($("start").value)];
  for (const block of nodes()) {
    const row = readInterval(block);
    const last = points.at(-1);
    const next = "width" in row ? last + parsed(row.width) : parsed(row.end);
    if (!Number.isFinite(next) || !(next > last)) return [];
    points.push(next);
  }
  return points;
}

function addRow(row) {
  const block = $("intervalRow").content.firstElementChild.cloneNode(true);
  const set = (key,value) => {block.querySelector("."+key).value = value;};
  set("extent","end" in row ? "end" : "width");
  set("extentValue",row.end ?? row.width);
  set("spacing","h1" in row ? "ends" : "count");
  set("n",row.count ?? "8");
  set("ratio",row.ratio ?? "1");
  set("h1",row.h1 ?? "");
  set("h2",row.h2 ?? "");
  $("intervals").append(block);
}

export function setOptions(cfg) {
  const initial = cfg || options([{width:"1",count:"8",ratio:"1"}]);
  for (const k of Object.keys(defaults)) control(k).value = initial[k];
  $("intervals").replaceChildren();
  initial.rows.forEach(addRow);
}

export function meshFields() {
  $("meshPanel").hidden = $("epsilonHint").hidden = !generated();
  $("epsilon").title = generated() ? "可輸入共用值或依序填寫每區數值" : "可輸入共用值或依序填寫每段數值";
  if (!generated()) return;
  const adaptive = $("mesh").value === "adaptive";
  const manual = (adaptive ? $("seed").value : $("mesh").value) === "manual";
  $("seedRow").hidden = $("adaptPanel").hidden = !adaptive;
  $("rulesPanel").hidden = manual;
  $("ratioTip").hidden = !manual;
  $("growthRow").hidden = manual && !adaptive;
  $("peakRule").hidden = $("profile").value !== "gaussian" || $("paintMode").getAttribute("aria-pressed") === "true";
  const rows = nodes();
  $("addInterval").disabled = rows.length >= 256;
  rows.forEach((block,i) => {
    const remove = block.querySelector("button");
    remove.disabled = rows.length === 1;
    remove.setAttribute("aria-label","移除區間 "+(i+1));
    block.querySelector("b").textContent = "區間 "+(i+1)+" · "+units[$("unit").value][1];
    block.querySelector(".manualParams").hidden = !manual;
    const count = block.querySelector(".spacing").value === "count";
    block.querySelector(".countPair").hidden = !count;
    block.querySelector(".endsPair").hidden = count;
  });
}

export function editIntervals(change) {
  $("addInterval").onclick = () => {
    if (nodes().length >= 256) return;
    addRow({width:"1",count:"8",ratio:"1"});
    change(nodes().length-1, true);
    nodes().at(-1).querySelector(".extentValue").select();
  };
  $("intervals").onclick = event => {
    const button = event.target.closest("button");
    if (!button || nodes().length === 1) return;
    const block = button.closest(".interval"), i = nodes().indexOf(block);
    block.remove();
    change(i, false);
  };
}

export function report(data, unit, preview=false) {
  const el = $("meshReport"), info = data?.meshInfo;
  el.hidden = !info;
  el.replaceChildren();
  if (!info) return;
  const [scale, label] = units[unit];
  const length = h => number(h/scale,6);
  const line = (parent,tag,text) => {
    const child = document.createElement(tag);
    child.textContent = text;
    parent.append(child);
    return child;
  };
  const rounds = info.history;
  const title = preview ? "初始網格預覽" : rounds.length ? "自適應達標 · "+rounds.length+" 輪" : "求解網格";
  const head = line(el,"div","");
  head.className = "line";
  line(head,"h2",title);
  line(head,"b",(data.x.length-1)+" 段");
  const xs = data.x, width = xs.at(-1)-xs[0];
  const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
  svg.setAttribute("viewBox","0 0 1000 26");
  svg.setAttribute("preserveAspectRatio","none");
  svg.setAttribute("aria-label","依實際位置排列的網格頂點");
  const path = document.createElementNS(svg.namespaceURI,"path");
  path.setAttribute("d",xs.map(x=>"M"+((x-xs[0])/width*1000).toFixed(4)+" 0v26").join(""));
  svg.append(path);
  el.append(svg);
  line(el,"p","間距 "+length(info.minimum)+" – "+length(info.maximum)+" "+label+
    "　最大相鄰倍率 "+number(info.growth,5)+(preview ? "　僅預覽，曲線仍為上次結果" : ""));
  const details = line(el,"details","");
  line(details,"summary","各區實際間距"+(rounds.length ? "與逐輪指標" : ""));
  info.counts.forEach((n,i) => line(details,"p","區間 "+(i+1)+"　"+n+" 段　H1 "+
    length(info.first[i])+"　H2 "+length(info.last[i])+" "+label));
  rounds.forEach((r,i)=>line(details,"p","第 "+(i+1)+" 輪　"+r.segments+
    " 段　最大加密指標 "+number(r.indicator,6)+" V"));
}
