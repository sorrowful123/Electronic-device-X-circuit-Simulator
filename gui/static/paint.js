import {materials, number, terminals, units} from "./plot.js";
import {boundaries, generated} from "./meshing.js";

const $ = id => document.getElementById(id);
const letters = "ABCDEFGH";
const strip = $("strip");

export function validPaint(p) {
  const indices = (a, size) => Array.isArray(a) && a.every(i => Number.isInteger(i) && i >= 0 && i < size);
  return p && Array.isArray(p.regions) && p.regions.length >= 1 && p.regions.length <= letters.length &&
    p.regions.every(r => r && typeof r.rho === "string" && typeof r.epsilon === "string") &&
    Array.isArray(p.contacts) && p.contacts.length === 2 && p.contacts.every(v => typeof v === "string") &&
    indices(p.edges, p.regions.length) && p.edges.length > 0 && p.edges.length <= 16384 &&
    indices(p.points, 2) && p.points.length === 2;
}

// Work in the displayed length unit. The server revalidates the actual SI mesh.
function positions(kind=$("mesh").value) {
  if (kind !== "uniform" && kind !== "custom") return boundaries();
  if (kind === "uniform") {
    const n = Number($("segments").value), length = Number($("length").value);
    if (!Number.isInteger(n) || n < 1 || n > 16384 || !Number.isFinite(length) || length <= 0) return [];
    return Array.from({length:n+1}, (_, i) => length * (i/n));
  }
  const parts = $("coordinates").value.trim().split(/\s*[,，]\s*|\s+/);
  if (parts.length > 16385 || parts.includes("")) return [];
  const x = parts.map(Number);
  return x.every((v,i) => Number.isFinite(v) && (!i || v > x[i-1])) ? x : [];
}

function swatch(el, letter, color) {
  el.textContent = letter;
  el.style.setProperty("--swatch", color);
}

export function createPainter(changed) {
  let active = false, data, region = 0, contact = 0, xs = [], fractions = [];
  let last = null, hover = 0, undo = [];
  const n = () => xs.length - 1;
  const ready = () => active && n() > 0 && data.edges.length === n();
  const locked = () => $("inputs").disabled;
  function refreshBrushes() {
    function palette(id, labels, colors, selected, pick) {
      const container = $(id);
      container.replaceChildren();
      for (let i = 0; i < labels.length; ++i) {
        const button = document.createElement("button");
        button.type = "button";
        swatch(button, labels[i], colors[i]);
        button.setAttribute("aria-pressed", i === selected);
        button.onclick = () => { pick(i); refreshBrushes(); };
        container.append(button);
      }
    }
    palette("regions", letters.slice(0, data.regions.length), materials, region, i => region = i);
    palette("contacts", "PQ", terminals, contact, i => contact = i);
    $("addRegion").disabled = data.regions.length === letters.length;
    document.querySelectorAll(".letter").forEach(el => el.textContent = letters[region]);
    $("pointLetter").textContent = "PQ"[contact];
    $("paintEpsilon").value = data.regions[region].epsilon;
    $("paintRho").value = data.regions[region].rho;
    $("paintV").value = data.contacts[contact];
    swatch($("edgeHint"), letters[region], materials[region]);
    swatch($("pointHint"), "PQ"[contact], terminals[contact]);
    $("applyRange").textContent = "套用 " + letters[region];
  }
  function draw() {
    if (!ready() || !strip.clientWidth) return;
    const width = strip.clientWidth, height = strip.clientHeight, ratio = devicePixelRatio || 1;
    strip.width = Math.round(width * ratio);
    strip.height = Math.round(height * ratio);
    const ctx = strip.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.font = "600 13px sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const gap = width / n() > 6 ? 1.5 : 0;
    data.edges.forEach((brush, i) => {
      const x = width * fractions[i], w = width * (fractions[i+1] - fractions[i]);
      ctx.fillStyle = materials[brush];
      ctx.fillRect(x, 0, Math.max(1/ratio, w - (w > 6 ? gap : 0)), height);
      if (w > 24) {
        ctx.fillStyle = "white";
        ctx.fillText(letters[brush], x + w/2, height/2 + 1);
      }
    });
    ["left", "right"].forEach((key, i) => {
      const k = data.points[i], button = $(key + "Point");
      swatch(button, "PQ"[k], terminals[k]);
      const x = i ? xs.at(-1) : xs[0];
      const label = number(x, 7) + " " + units[$("unit").value][1] + " · " + data.contacts[k] + " V";
      $(key + "Label").textContent = label;
      button.setAttribute("aria-label", (i ? "右" : "左") + "端 " + "PQ"[k] + " " + label);
    });
    inspect(hover);
  }
  function inspect(i) {
    hover = i;
    const brush = data.edges[i], r = data.regions[brush];
    $("inspect").textContent = (generated() ? "區間 " : "第 ") + (i + 1) + (generated() ? " · " : " 段 · ") + letters[brush] +
      " · ε = " + r.epsilon + " F/m  ·  ρ = " + r.rho + " C/m³";
  }
  function syncMesh() {
    if (!active) return;
    xs = positions();
    fractions = xs.map(x => (x - xs[0]) / (xs.at(-1) - xs[0]));
    $("meshInfo").textContent = n() > 0 ? n() + " 段 · " + xs.length + " 頂點" : "請檢查網格";
    if (generated() && n() > 0) $("meshInfo").textContent = n()+" 個實體區間";
    $("mismatch").hidden = ready();
    $("lineEditor").hidden = !ready();
    $("resetEdges").hidden = n() <= 0;
    $("mismatch").querySelector("span").textContent = n() > 0 ?
      "網格從 " + data.edges.length + " 段改為 " + n() + " 段。請還原段數或重設線段著色。" :
      "請先輸入有效的長度和段數，或嚴格遞增的座標。";
    if (ready()) {
      if (+$("to").value > n() || !$("to").value) $("to").value = n();
      if (+$("from").value > n() || !$("from").value) $("from").value = 1;
      hover = Math.min(hover, n()-1);
      draw();
    }
  }
  function remember() {
    undo = [...undo.slice(-19), {edges:data.edges.slice(), points:data.points.slice()}];
    $("undo").disabled = false;
  }
  function clearHistory() {
    undo = [];
    last = null;
    $("undo").disabled = true;
    $("from").value = 1;
    $("to").value = "";
  }
  function enable(on) {
    active = on;
    document.querySelectorAll(".paintOnly").forEach(el => el.hidden = !on);
    document.querySelectorAll(".numeric").forEach(el => el.hidden = on);
    $("paintMode").setAttribute("aria-pressed", on);
    $("numericMode").setAttribute("aria-pressed", !on);
    if (on) {
      refreshBrushes();
      syncMesh();
    }
  }
  $("paintMode").onclick = () => { enable(true); changed(); };
  $("numericMode").onclick = () => { enable(false); changed(); };
  $("addRegion").onclick = () => {
    data.regions.push({...data.regions[region]});
    region = data.regions.length - 1;
    refreshBrushes();
    changed();
    $("paintEpsilon").select();
  };
  $("paintEpsilon").oninput = e => { data.regions[region].epsilon = e.target.value; draw(); };
  $("paintRho").oninput = e => { data.regions[region].rho = e.target.value; draw(); };
  $("paintV").oninput = e => { data.contacts[contact] = e.target.value; draw(); };
  $("resetEdges").onclick = () => {
    if (locked() || n() < 1) return;
    data.edges = Array(n()).fill(0);
    clearHistory();
    syncMesh();
    changed();
  };
  $("undo").onclick = () => {
    if (locked() || !undo.length) return;
    Object.assign(data, undo.pop());
    $("undo").disabled = !undo.length;
    syncMesh();
    changed();
  };
  ["leftPoint", "rightPoint"].forEach((id, i) => {
    $(id).onclick = () => {
      if (locked() || !ready() || data.points[i] === contact) return;
      remember();
      data.points[i] = contact;
      draw();
      changed();
    };
  });
  function paint(a, b) {
    data.edges.fill(region, Math.min(a,b), Math.max(a,b)+1);
    hover = b;
    draw();
    changed();
  }
  $("applyRange").onclick = () => {
    if (locked() || !ready()) return;
    const a = +$("from").value, b = +$("to").value;
    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 1 || a > b || b > n()) {
      $("inspect").textContent = "請輸入 1 至 " + n() + " 的段號，起始段不得大於結束段。";
      return;
    }
    remember();
    paint(a-1, b-1);
  };
  function edgeAt(event) {
    const bounds = strip.getBoundingClientRect();
    const f = (event.clientX - bounds.left) / bounds.width;
    let lo = 0, hi = n();
    while (hi - lo > 1) {
      const mid = (hi + lo) >> 1;
      if (fractions[mid] <= f) lo = mid;
      else hi = mid;
    }
    return lo;
  }
  strip.onpointerdown = e => {
    if (!e.isPrimary || e.button !== 0 || locked() || !ready()) return;
    strip.setPointerCapture(e.pointerId);
    remember();
    last = edgeAt(e);
    paint(last, last);
  };
  strip.onpointermove = e => {
    if (!e.isPrimary || locked() || !ready()) return;
    const i = edgeAt(e);
    if (last === null) inspect(i);
    else if (last !== i) { paint(last, i); last = i; }
  };
  strip.onlostpointercapture = () => { last = null; };
  new ResizeObserver(draw).observe(strip);
  return {
    syncMesh,
    edgeDraft: () => data.edges.slice(),
    restoreEdges(edges) {
      data.edges = edges.slice();
      clearHistory();
    },
    // On first entering interval mode, compress adjacent runs of the same material.
    intervals(kind) {
      const coords = positions(kind);
      const size = coords.length-1;
      if (size < 1 || (active && data.edges.length !== size)) return null;
      const rows = [], colors = [];
      let start = 0;
      for (let i=0; i<size; ++i) {
        if (kind === "uniform" && i+1 < size && (!active || data.edges[i] === data.edges[i+1])) continue;
        rows.push({end:String(coords[i+1]), count:String(i+1-start), ratio:"1"});
        colors.push(active ? data.edges[i] : 0);
        start = i+1;
      }
      if (rows.length > 256) return null;
      data.edges = colors;
      clearHistory();
      return {start:String(coords[0]),rows};
    },
    changeInterval(i, add) {
      if (add) data.edges.splice(i,0,0);
      else data.edges.splice(i,1);
      clearHistory();
      syncMesh();
    },
    get: () => active ? structuredClone(data) : null,
    set(config, fallback) {
      data = structuredClone(config || fallback);
      if (!config) data.edges = Array(Math.max(1, positions().length - 1)).fill(0);
      region = contact = hover = 0;
      clearHistory();
      enable(Boolean(config));
    }
  };
}
