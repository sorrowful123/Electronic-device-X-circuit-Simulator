import { colors, draw, number, units } from "./plot.js";
import { createPainter, validPaint } from "./paint.js";
import {meshNames, generated, options, readOptions, setOptions, validOptions,
        editIntervals, meshFields, report} from "./meshing.js";

const $ = id => document.getElementById(id);
const form = $("settings");
const defaults = {
  mesh: "uniform", length: "1", unit: "um", segments: "32", coordinates: "0, 0.5, 1",
  epsilon: "1.035e-10", profile: "sine", rho: "1000", center: "0.5", sigma: "0.1",
  left: "0", right: "0.2", mode: "dense", initial: "0"
};
const presets = {
  paint: {...defaults, segments:"16", paint:{
    regions:[{epsilon:"1.035e-10", rho:"450"}, {epsilon:"6.5e-11", rho:"-300"}],
    contacts:["0","0.2"], edges:Array.from({length:16}, (_,i) => +(i >= 8)), points:[0,1]
  }},
  interface: {...defaults, mesh:"custom", unit:"m", coordinates:"0, 1, 3", paint:{
    regions:[{epsilon:"1", rho:"-2"}, {epsilon:"4", rho:"4"}],
    contacts:["0","3"], edges:[0,1], points:[0,1]
  }},
  sine: defaults,
  three: {...defaults, mesh: "custom", unit: "m", coordinates: "0, 1, 3",
    epsilon: "1, 1", profile: "custom", rho: "-2, -2, -2", right: "9", initial: "2, 0, 4"},
  layer: {...defaults, mesh: "custom", unit: "m", coordinates: "0, 1, 3",
    epsilon: "1, 4", profile: "constant", rho: "0", right: "3"},
  gaussian: {...defaults, profile: "gaussian", rho: "500", segments: "64", right: "0"},
  constant: {...defaults, profile: "constant", rho: "200", right: "0"}
};
presets.manual = {...defaults, mesh:"manual", meshOptions:options([
  {width:"0.5",count:"12",ratio:"0.85"}, {width:"0.5",count:"12",ratio:"1.1764705882352942"}
]),paint:{...presets.paint.paint,edges:[0,1]}};
presets.rules = {...defaults, mesh:"rules",unit:"nm",meshOptions:options([
  {width:"400",count:"50",ratio:"1"},{width:"4",count:"5",ratio:"1"},
  {width:"400",count:"50",ratio:"1"}],{target:"105",minimum:"5"}),
  paint:{...presets.paint.paint,edges:[0,1,0]}};
presets.adaptive = {...presets.gaussian,mesh:"adaptive",meshOptions:options([
  {width:"1",count:"8",ratio:"1"}],{threshold:"0.01",growth:"2"})};
const modes = { dense:"DenseAD", sparse:"SparseAD", analytic:"解析" };
const profiles = { sine:"正弦波", gaussian:"高斯", constant:"均勻", custom:"自訂" };
const keys = Object.keys(defaults);
const painter = createPainter(() => { clearError(); fields(); discardPreview(); state(); });
function read() {
  const values = Object.fromEntries(keys.map(k => [k, form.elements.namedItem(k).value]));
  const paint = painter.get();
  if (paint) values.paint = paint;
  if (generated()) values.meshOptions = readOptions();
  return values;
}
const same = (a, b) => keys.every(k => a[k] === b[k]) && JSON.stringify(a.paint) === JSON.stringify(b.paint) &&
  JSON.stringify(a.meshOptions) === JSON.stringify(b.meshOptions);
const tag = run => "#" + String(run.id).padStart(2, "0");
const nameOf = run => (meshNames[run.inputs.mesh] ? meshNames[run.inputs.mesh]+" · " : "") +
  (run.inputs.paint ? "著色" : profiles[run.inputs.profile]);
const boundary = ({inputs:c}) => (c.paint ? c.paint.points.map(i => c.paint.contacts[i]) : [c.left,c.right])
  .map(v => number(Number(v))).join(" → ") + " V";
const seriesTitle = run => tag(run) + " " + nameOf(run) + " · " + boundary(run);
let current = null, counter = 0, quantity = "phi", page = 0;
let history = [], overlays = [], busy = false;
let previewing = false, lastMesh = "uniform";
let directEdges = null, intervalDraft = null;
const pageSize = 50;

function fields() {
  const custom = $("mesh").value === "custom";
  $("uniformSize").hidden = $("count").hidden = custom || generated();
  $("customSize").hidden = !custom;
  meshFields();
  const profile = $("profile").value;
  $("gauss").hidden = profile !== "gaussian";
  document.querySelectorAll(".dist").forEach(el => el.textContent = units[$("unit").value][1]);
  $("rhoLabel").textContent = {
    sine: "電荷密度振幅 ρ₀", gaussian: "峰值電荷密度 ρ₀",
    constant: "電荷密度 ρ", custom: "各頂點電荷密度 ρ"
  }[profile];
  $("sampling").textContent = {
    sine: "沿全長取一個正弦週期，於頂點取樣。",
    gaussian: "於頂點取樣，中心與標準差沿用網格單位。",
    constant: "所有頂點使用相同的電荷密度。",
    custom: "每個頂點一個值，以逗號或空格分隔。"
  }[profile];
  if (generated() && ["sine","gaussian"].includes(profile))
    $("sampling").textContent = "依控制體積積分平均，每次細分後重算。長度沿用網格單位。";
}

function state() {
  const config = read();
  $("preset").value = Object.keys(presets).find(k => same(config, presets[k])) || "edited";
  const dirty = !current || !same(config, current.inputs);
  $("state").classList.toggle("warn", dirty || !$("error").hidden);
  const previous = current ? " · 顯示 " + tag(current) : "";
  if (busy) $("state").textContent = "求解中" + previous;
  else if (!$("error").hidden) $("state").textContent = "請檢查設定" + previous;
  else if (dirty) $("state").textContent = "變更尚未執行" + previous;
  else $("state").textContent = "已求解 · " + tag(current);
}

function clearError() {
  $("error").hidden = true;
  form.querySelectorAll("[aria-invalid]").forEach(el => el.removeAttribute("aria-invalid"));
}

function showError(message, key) {
  $("error").textContent = message;
  $("error").hidden = false;
  if (key === "initial") $("advanced").open = true;
  const field = key && $(key);
  if (field) {
    field.setAttribute("aria-invalid", "true");
    field.focus({preventScroll: true});
  }
  (field?.closest("section") || document.querySelector(".results")).prepend($("error"));
  $("error").scrollIntoView({block:"center"});
  state();
}

function fill(config) {
  clearError();
  keys.forEach(k => form.elements.namedItem(k).value = config[k]);
  lastMesh = config.mesh;
  directEdges = intervalDraft = null;
  setOptions(config.meshOptions);
  discardPreview();
  painter.set(config.paint, presets.paint.paint);
  fields();
  state();
}
$("preset").onchange = () => fill(presets[$("preset").value]);
$("reset").onclick = () => fill(presets.paint);
editIntervals((i, add) => {
  painter.changeInterval(i,add);
  discardPreview();
  clearError();
  fields();
  state();
});
form.oninput = e => {
  if (e.target === $("preset") || e.target === $("file")) return;
  discardPreview();
  if (e.target === $("mesh") && generated() !== Object.hasOwn(meshNames,lastMesh)) {
    if (generated()) {
      directEdges = painter.edgeDraft();
      if (intervalDraft) {
        painter.restoreEdges(intervalDraft.edges);
        setOptions(intervalDraft.options);
      } else {
        const model = painter.intervals(lastMesh);
        if (!model) {
          $("mesh").value = lastMesh;
          showError("請先核對原始網格與配色。最多可轉換 256 個實體區間，也可載入參數式範例。","mesh");
          return;
        }
        setOptions(options(model.rows,{start:model.start}));
      }
    } else {
      intervalDraft = {edges:painter.edgeDraft(),options:readOptions()};
      if (directEdges) painter.restoreEdges(directEdges);
    }
  }
  lastMesh = $("mesh").value;
  if (["mesh","segments","coordinates","length","unit","start"].includes(e.target.id) ||
      e.target.closest("#intervals")) painter.syncMesh();
  clearError();
  fields();
  state();
};

function discardPreview() {
  if (previewing) report(current?.result,current?.inputs.unit);
  previewing = false;
}
$("preview").onclick = () => run(true);
async function run(preview=false) {
  if (busy) return;
  discardPreview();
  const inputs = read();
  busy = true;
  clearError();
  $("inputs").disabled = $("reset").disabled = $("run").disabled = true;
  $("run").querySelector("span").textContent = "求解中…";
  state();
  try {
    const response = await fetch(preview ? "api/mesh" : "api/poisson", {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(inputs)
    });
    const result = await response.json();
    if (!response.ok) {
      $("inputs").disabled = false;
      showError(result.error, result.field);
      return;
    }
    if (preview) {
      previewing = true;
      report(result,inputs.unit,true);
      $("meshReport").scrollIntoView({block:"nearest"});
      return;
    }
    // Every history entry owns both the original inputs and the returned values.
    const x = result.x, last = current?.result.x;
    overlays = last && x[0] === last[0] && x.at(-1) === last.at(-1) ? [current] : [];
    current = {id: ++counter, inputs, result};
    history = [current, ...history].slice(0, 12);
    overlays = overlays.filter(r => history.includes(r));
    page = 0;
    refresh();
    if (matchMedia("(max-width:900px)").matches && counter > 1)
      $("chart").scrollIntoView({block:"start", behavior:"smooth"});
  } catch (err) {
    console.error(err);
    showError("無法讀取模擬結果。請確認 Python 服務仍在執行，再試一次。");
  } finally {
    busy = false;
    $("inputs").disabled = $("reset").disabled = $("run").disabled = false;
    $("run").querySelector("span").textContent = "執行模擬";
    state();
  }
}
form.onsubmit = event => { event.preventDefault(); run(); };

function plot() {
  const runs = current ? [current, ...overlays] : [];
  $("dots").disabled = quantity === "field" ||
    (quantity === "rho" && runs.every(run => run.result.edge_rho));
  $("legend").replaceChildren();
  runs.forEach((record, i) => {
    const entry = document.createElement("span");
    const line = document.createElement("i");
    line.style.borderColor = colors[i];
    if (i) line.className = "reference";
    entry.append(line, seriesTitle(record));
    $("legend").append(entry);
  });
  draw($("plot"), runs, quantity, $("dots").checked);
}

function refresh() {
  const result = current?.result;
  previewing = false;
  report(result,current?.inputs.unit);
  $("total").textContent = history.length;
  $("csv").disabled = !current;
  for (const id of ["maximum","minimum","boundary","interior"]) $(id).textContent = "—";
  if (result) {
    const {phi, residual: r} = result;
    $("maximum").textContent = number(Math.max(...phi));
    $("minimum").textContent = number(Math.min(...phi));
    $("boundary").textContent = number(Math.max(Math.abs(r[0]),Math.abs(r.at(-1))), 3);
    if (r.length > 2) $("interior").textContent = number(Math.max(...r.slice(1,-1).map(Math.abs)), 3);
  }
  renderHistory();
  renderTable();
  plot();
  state();
}

function renderHistory() {
  const body = $("history").querySelector("tbody");
  body.replaceChildren();
  for (const record of history) {
    const row = body.insertRow();
    const active = current === record;
    row.classList.toggle("current", active);
    const toggle = document.createElement("input");
    toggle.type = "checkbox";
    toggle.setAttribute("aria-label", "疊圖 " + tag(record));
    toggle.checked = active || overlays.includes(record);
    toggle.disabled = active || (!toggle.checked && overlays.length >= colors.length - 1);
    toggle.onchange = () => {
      overlays = toggle.checked ? [...overlays,record] : overlays.filter(r => r !== record);
      renderHistory();
      plot();
    };
    row.insertCell().append(toggle);
    const config = record.inputs;
    row.insertCell().textContent = tag(record) + "  " + nameOf(record);
    row.insertCell().textContent = boundary(record);
    row.insertCell().textContent = record.result.x.length - 1;
    row.insertCell().textContent = modes[config.mode];
    const load = document.createElement("button");
    load.textContent = "載入";
    load.onclick = () => {
      if (busy) return;
      current = record;
      overlays = overlays.filter(r => r !== current);
      page = 0;
      fill(current.inputs);
      refresh();
    };
    const remove = document.createElement("button");
    remove.setAttribute("aria-label", "刪除 " + tag(record));
    remove.innerHTML = '<svg class="ico" aria-hidden="true"><use href="#i-remove"/></svg>';
    remove.onclick = () => {
      if (busy) return;
      history = history.filter(r => r !== record);
      if (active) current = history[0] || null;
      overlays = overlays.filter(r => r !== record && r !== current);
      page = 0;
      refresh();
    };
    row.insertCell().append(load, remove);
  }
}

const residualUnit = (data, i) => (i === 0 || i === data.x.length - 1) ? "V" : "C/m^2";
const contactAt = (d,i) => (i === 0 ? d.contacts?.[0] : i === d.x.length-1 ? d.contacts?.[1] : null);

function renderTable() {
  const table = $("values").querySelector("tbody");
  table.replaceChildren();
  const data = current?.result;
  const count = data?.x.length || 0;
  const first = page * pageSize, end = Math.min(first + pageSize, count);
  for (let i = first; i < end; i++) {
    const row = table.insertRow();
    row.insertCell().textContent = i;
    for (const key of ["x","phi","rho","field","residual"]) {
      const value = data[key][i];
      row.insertCell().textContent = value == null ? "—" : number(value, 9);
    }
    row.insertCell().textContent = residualUnit(data, i).replace("^2","²");
    row.insertCell().textContent = data.regions?.[i] ?? "—";
    row.insertCell().textContent = data.epsilon[i] == null ? "—" : number(data.epsilon[i], 9);
    row.insertCell().textContent = data.edge_rho?.[i] == null ? "—" : number(data.edge_rho[i], 9);
    row.insertCell().textContent = contactAt(data, i) ?? "—";
  }
  $("page").textContent = (current ? tag(current) + " · " + (first + 1) + "–" + end + " / " + count : "尚無資料");
  $("previous").disabled = page === 0;
  $("next").disabled = end >= count;
  $("values").querySelector(".scroll").scrollTop = 0;
}

function download(filename, type, content) {
  const url = URL.createObjectURL(new Blob([content], {type}));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

$("csv").onclick = () => {
  const d = current.result;
  const lines = ["vertex,x_m,phi_V,rho_C_per_m3,right_epsilon_F_per_m,right_E_V_per_m,residual,residual_unit,right_region,right_rho_C_per_m3,contact"];
  d.x.forEach((x, i) => lines.push([i,x,d.phi[i],d.rho[i],d.epsilon[i],d.field[i],
    d.residual[i],residualUnit(d,i),d.regions?.[i],d.edge_rho?.[i],contactAt(d,i)].join(",")));
  download("poisson-" + current.id + ".csv", "text/csv;charset=utf-8", lines.join("\r\n"));
};
$("save").onclick = () => download("poisson.json", "application/json", JSON.stringify(read(), null, 2));
$("load").onclick = () => $("file").click();
$("file").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    if (file.size > 2097152) throw Error();
    const data = JSON.parse(await file.text());
    if (!keys.every(k => typeof data[k] === "string") ||
        ("paint" in data && !validPaint(data.paint)) ||
        !Object.hasOwn(modes, data.mode) || !Object.hasOwn(profiles, data.profile) ||
        !Object.hasOwn(units, data.unit) ||
        (!["uniform","custom"].includes(data.mesh) &&
         (!Object.hasOwn(meshNames,data.mesh) || !validOptions(data.meshOptions)))) throw Error();
    fill(data);
  } catch {
    showError("設定檔無效。請選擇由本介面儲存的 JSON 檔案。");
  } finally {
    event.target.value = "";
  }
};

for (const button of document.querySelectorAll("[data-quantity]")) {
  button.onclick = () => {
    quantity = button.dataset.quantity;
    for (const tab of button.parentElement.children) tab.setAttribute("aria-pressed", tab === button);
    plot();
  };
}
for (const name of ["history", "data"]) {
  $(name + "Tab").onclick = () => {
    const showData = name === "data";
    $("historyTab").setAttribute("aria-pressed", !showData);
    $("dataTab").setAttribute("aria-pressed", showData);
    $("history").hidden = showData;
    $("values").hidden = !showData;
  };
}
$("previous").onclick = () => { page--; renderTable(); };
$("next").onclick = () => { page++; renderTable(); };
$("dots").onchange = plot;
$("help").onclick = () => $("guide").showModal();
$("close").onclick = () => $("guide").close();
$("expand").onclick = () => {
  const open = $("chart").classList.toggle("expanded");
  $("expand").querySelector("use").setAttribute("href", open ? "#i-x" : "#i-expand");
  $("expand").title = open ? "縮小圖表" : "放大圖表";
  $("expand").setAttribute("aria-label", $("expand").title);
};
document.addEventListener("keydown", e => {
  if ($("guide").open) return;
  if (e.key === "Escape" && $("chart").classList.contains("expanded")) $("expand").click();
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") { e.preventDefault(); run(); }
});
new ResizeObserver(plot).observe($("viewport"));
fill(presets.paint);
run();
