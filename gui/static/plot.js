// Inputs use SI. Keep vertex and edge sampling distinct, including on nonuniform grids.
export const units = { m: [1, "m"], mm: [1e-3, "mm"], um: [1e-6, "μm"], nm: [1e-9, "nm"] };
export const colors = ["#008c82", "#7357cd", "#cb621f", "#2e78cf", "#bc478e", "#727f29"];
export const materials = ["#2677c6", "#e08a27", "#238969", "#9760bf", "#c85546", "#727b2d", "#288ea6", "#676c87"];
export const terminals = ["#ca4267", "#7053d0"];
const quantities = {
  phi: ["電位 φ", "V"], rho: ["電荷密度 ρ", "C/m³"], field: ["電場 E", "V/m"]
};

export function number(value, digits = 5) {
  if (value === 0) return "0";
  if (Math.abs(value) < 1e-4 || Math.abs(value) >= 1e6)
    return value.toExponential(digits - 1).replace(/\.?0+e/, "e");
  return String(Number(value.toPrecision(digits)));
}

function node(parent, name, attrs, text) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== undefined) el.textContent = text;
  parent.append(el);
  return el;
}

function extent(arrays) {
  let lo = Infinity, hi = -Infinity;
  for (const array of arrays) for (const value of array) {
    lo = Math.min(lo, value);
    hi = Math.max(hi, value);
  }
  return [lo, hi];
}

function yScale(min, max) {
  const magnitude = Math.max(Math.abs(min), Math.abs(max));
  // Do not magnify roundoff in an effectively constant electric field.
  if (max - min <= magnitude * 1e-8) {
    const pad = magnitude * 0.1 || 1;
    min -= pad;
    max += pad;
  }
  const step = (max - min) / 5;
  const base = 10 ** Math.floor(Math.log10(step));
  const stride = [1, 2, 2.5, 5, 10].find(x => x * base >= step) * base;
  const bottom = Math.floor(min / stride), top = Math.ceil(max / stride);
  const ticks = Array.from({ length: top - bottom + 1 }, (_, i) => (bottom + i) * stride);
  return { lo: ticks[0], hi: ticks.at(-1), ticks };
}

function nearest(xs, x, edge) {
  let low = 0, high = xs.length - 1;
  while (high - low > 1) {
    const mid = (low + high) >> 1;
    if (xs[mid] <= x) low = mid;
    else high = mid;
  }
  return edge || x - xs[low] < xs[high] - x ? low : high;
}

export function draw(svg, runs, key, dots) {
  svg.replaceChildren();
  svg.onpointermove = svg.onpointerdown = svg.onkeydown = svg.onfocus = null;
  const width = svg.clientWidth, height = svg.clientHeight;
  const text = (x, y, content, anchor = "middle") =>
    node(svg, "text", {x, y, fill: "#5c7186", "text-anchor": anchor}, content);
  if (!runs.length || !width) {
    text(width / 2, height / 2, "執行模擬後顯示曲線");
    return;
  }
  const { result, inputs } = runs[0];
  const [scale, unit] = units[inputs.unit];
  const [label, symbol] = quantities[key];
  const edge = key === "field" || (key === "rho" && !!result.edge_rho);
  const samples = d => key === "rho" && d.edge_rho ? d.edge_rho : d[key];
  const [xmin, xmax] = extent(runs.map(r => r.result.x));
  const { lo, hi, ticks } = yScale(...extent(runs.map(r => samples(r.result))));
  const bottom = height - 49, top = inputs.paint ? 50 : 38;
  const digits = Math.max(4, 2 + Math.ceil(Math.log10(Math.max(Math.abs(hi), Math.abs(lo)) / (hi - lo))));
  const left = Math.max(46, Math.max(...ticks.map(t => number(t, digits).length)) * 7 + 16);
  const right = width - (width < 450 ? 29 : 34);
  const X = x => left + (x - xmin) / (xmax - xmin) * (right - left);
  const Y = y => bottom - (y - lo) / (hi - lo) * (bottom - top);
  svg.setAttribute("aria-label", label + "曲線，使用左右方向鍵查看主紀錄數值");
  const gradient = node(node(svg, "defs", {}), "linearGradient", {id: "area", x2: "0", y2: "1"});
  node(gradient, "stop", {offset: 0, "stop-color": colors[0], "stop-opacity": .15});
  node(gradient, "stop", {offset: 1, "stop-color": colors[0], "stop-opacity": .012});
  text(6, 20, label + " (" + symbol + ")", "start");
  // A saved run owns this band. Editing the brushes cannot change past results.
  if (inputs.paint) {
    const {points} = inputs.paint;
    // A painted interval may contain many solved edges after refinement.
    const edges = result.regions.map(letter => "ABCDEFGH".indexOf(letter));
    for (let i = 0; i < edges.length;) {
      let end = i + 1;
      while (end < edges.length && edges[end] === edges[i]) ++end;
      const rect = node(svg, "rect", {class:"band", x:X(result.x[i]), y:30,
        width:X(result.x[end]) - X(result.x[i]), height:6, fill:materials[edges[i]]});
      node(rect, "title", {}, "區域 " + result.regions[i] + " · 第 " + (i+1) + " 至 " + end + " 段");
      i = end;
    }
    points.forEach((brush, i) => {
      node(svg, "circle", {cx:X(i ? result.x.at(-1) : result.x[0]), cy:33, r:5,
        stroke:"white", "stroke-width":1, fill:terminals[brush]});
    });
  }
  const offset = Math.abs(xmin) > 100 * (xmax - xmin) ? xmin : 0;
  const xTitle = offset ? "相對位置 x − (" + offset / scale + " " + unit + ")" : "位置 x";
  text((left + right) / 2, height - 5, xTitle + " (" + unit + ")");
  const xticks = width < 510 ? 4 : width > 880 ? 10 : 5;
  for (let i = 0; i <= xticks; i++) {
    const dx = (xmax - xmin) * (i / xticks);
    const px = left + (right - left) * (i / xticks);
    node(svg, "line", {x1:px, y1:top, x2:px, y2:bottom, stroke:"#edf1f5"});
    text(px, bottom + 21, number((xmin - offset + dx) / scale, 5));
  }
  for (const t of ticks) {
    node(svg, "line", {x1: left, y1: Y(t), x2: right, y2: Y(t),
      stroke: t === 0 ? "#b9cbd4" : "#dce5eb", "stroke-dasharray": t === 0 ? "" : "4 4"});
    text(left - 10, Y(t) + 4, number(t, digits), "end");
  }

  runs.forEach(({result: data}, index) => {
    const xs = data.x, ys = samples(data);
    const edge = ys.length < xs.length;
    const color = colors[index];
    const points = ys.map((v, i) => {
      const point = X(xs[i]) + " " + Y(v);
      return edge ? point + " H" + X(xs[i + 1]) : point;
    });
    const path = "M" + points.join(" L");
    if (index === 0) {
      node(svg, "path", {d: path + " V" + bottom + " H" + X(xs[0]) + " Z", fill: "url(#area)"});
    }
    node(svg, "path", {class: "series", d: path, stroke: color, "stroke-width": index ? 2.1 : 2.7,
      "stroke-dasharray": index ? "7 5" : "", "stroke-linejoin": "round", fill: "none"});
    if (dots && !edge) {
      const stride = Math.ceil(xs.length * 10 / (right - left));
      xs.forEach((x, i) => {
        if (i % stride && i !== xs.length - 1) return;
        node(svg, "circle", {class: "vertex", cx: X(x), cy: Y(ys[i]), r: xs.length > 50 ? 2.4 : 3.5,
          stroke: color, "stroke-width": 1.9, fill: "white"});
      });
    }
  });

  const probe = node(svg, "g", {display: "none", "pointer-events": "none"});
  const xs = result.x, ys = samples(result);
  let cursor = Math.floor(ys.length / 2);
  function inspect(i) {
    cursor = Math.max(0, Math.min(ys.length - 1, i));
    const x0 = xs[cursor], x1 = xs[cursor + 1];
    const cx = edge ? (X(x0) + X(x1)) / 2 : X(x0);
    const cy = Y(ys[cursor]);
    const pos = (offset ? "Δx " : "") + number((x0-offset) / scale, 6) +
      (edge ? " – " + number((x1-offset) / scale, 6) : "");
    const line1 = (edge ? "第 " + (cursor+1) + " 段" : "頂點 " + cursor) + " · " + pos + " " + unit;
    const line2 = number(ys[cursor], 8) + " " + symbol;
    probe.replaceChildren();
    probe.removeAttribute("display");
    node(probe, "line", {x1: cx, x2: cx, y1: top, y2: bottom, stroke: "#66899b", "stroke-dasharray": "3 3"});
    node(probe, "circle", {cx, cy, r: 5, fill: colors[0], stroke: "white", "stroke-width": 2});
    const w = Math.min(width - 8, Math.max(160, line1.length * 8 + 32, line2.length * 9 + 18));
    const x = Math.max(4, cx + w + 15 < width ? cx + 12 : cx - w - 12);
    const y = Math.min(bottom - 58, Math.max(top - 8, cy - 30));
    node(probe, "rect", {x, y, width:w, height:58, rx:7, fill:"#122b40"});
    node(probe, "text", {x:x+12, y:y+21, fill:"#cbdae6"}, line1);
    node(probe, "text", {x:x+12, y:y+43, fill:"white", "font-size":15, "font-weight":600}, line2);
  }
  svg.onpointermove = svg.onpointerdown = e => {
    const f = (e.clientX - svg.getBoundingClientRect().left - left) / (right - left);
    inspect(nearest(xs, xmin + f * (xmax - xmin), edge));
  };
  svg.onfocus = () => inspect(cursor);
  svg.onpointerleave = svg.onblur = () => probe.setAttribute("display", "none");
  svg.onkeydown = e => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      inspect(cursor + (e.key === "ArrowRight" ? 1 : -1));
    }
  };
}
