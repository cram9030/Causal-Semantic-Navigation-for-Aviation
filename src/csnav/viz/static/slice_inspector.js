"use strict";
(() => {
  const D = JSON.parse(document.getElementById("data").textContent);
  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";
  const NAME = { joint: "joint", two_stage: "two stage" };
  const noiseOf = (run) => run.split("/")[0], modeOf = (run) => run.split("/")[1];
  const NOISE = [...new Set(D.runs.map(noiseOf))], MODES = [...new Set(D.runs.map(modeOf))];
  const COLOR = Object.fromEntries(NOISE.map((n, i) => [n, ["var(--s1)", "var(--s2)", "var(--s4)"][i]]));
  const runName = (run) => noiseOf(run) + (MODES.length > 1 ? ", " + (NAME[modeOf(run)] || modeOf(run)) : "");
  const S = { noise: NOISE[0], mode: MODES[0], track: "all", measure: "horizontal_m", slice: 0, row: null, junction: null, node: "presence",
              layers: { detections: true, solver: true, prediction: false, truth: false } };

  function el(tag, attrs, ...kids) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) k.startsWith("on") ? n.addEventListener(k.slice(2), v) : v != null && n.setAttribute(k, v);
    n.append(...kids.filter((k) => k != null));
    return n;
  }
  function svg(tag, attrs, ...kids) {
    const n = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) k.startsWith("on") ? n.addEventListener(k.slice(2), v) : v != null && n.setAttribute(k, v);
    n.append(...kids);
    return n;
  }
  const press = (f) => ({ onclick: f, tabindex: 0, role: "button", onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); f(); } } });
  const tip = (text) => ({
    onmousemove: (e) => { const t = $("tip"); t.textContent = text; t.hidden = false; t.style.left = Math.min(e.clientX + 14, innerWidth - 290) + "px"; t.style.top = e.clientY + 14 + "px"; },
    onmouseleave: () => { $("tip").hidden = true; },
  });
  const num = (v) => {
    if (v == null) return "n/a";
    if (typeof v !== "number") return Array.isArray(v) ? (v.length ? v.join(", ") : "none") : String(v);
    if (Number.isInteger(v)) return String(v);
    const a = Math.abs(v);
    return v.toFixed(a >= 100 ? 0 : a >= 10 ? 1 : a >= 0.1 || a === 0 ? 2 : 3);
  };
  const pct = (v) => (v == null ? "n/a" : v > 0.995 && v < 1 ? ">99%" : v > 0 && v < 0.005 ? "<1%" : Math.round(100 * v) + "%");
  const key = (k) => k.replace(/^absent/, "not there").replace(/_m$/, " (m)").replace(/_s$/, " (s)").replace(/_deg$/, " (°)").replace(/_per_m2$/, " per m²").replace(/_/g, " ");
  const share = (v) => (100 * v).toFixed(1) + "%";
  const isShare = (k) => /^(clear|partial|hidden|absent|in_view|probability|count_right|change_p)|_probability|_share|relative|missed/.test(k);
  const show = (k, v) => (/^(lat|lon)_deg$/.test(k) ? v.toFixed(6) : isShare(k) && typeof v === "number" ? (/relative/.test(k) ? (v > 0 ? "+" : "") + (100 * v).toFixed(1) + "%" : pct(v)) : num(v));
  const view = (s, run) => s.runs[run || `${S.noise}/${S.mode}`];
  const title = (s) => `Track ${s.track}, slice t = ${s.index}`;
  // Symbols are written "x̂_{t|t-1}". Subscripts get the numbers of the open slice, row and intersection.
  // The slice before is the one this one was started from, which is not t - 1 if slices were skipped.
  const before = (t) => { const i = D.slices.findIndex((s) => s.track === cur().track && s.index === t), p = D.slices[i - 1]; return D.chained && p && p.track === cur().track ? p.index : t - 1; };
  const filled = (sub, t) => sub.replace(/t-1/g, String(before(t))).replace(/\bt\b/g, String(t)).replace(/\bg\b/g, streetId() ?? "g").replace(/\bk\b/g, S.row ?? "k").replace(/\bj\b/g, S.junction ?? "j");
  function parts(symbol, t = cur().index) {
    if (/^[gkj]$/.test(symbol)) return [[`${symbol} = ${{ g: streetId(), k: S.row, j: S.junction }[symbol] ?? "none"}`, ""]];
    const m = symbol.match(/^(.*?)_\{(.*)\}$/);
    return m ? [[m[1], filled(m[2], t)]] : [[symbol, ""]];
  }
  const symSvg = (symbol, x, y, t, anchor = "middle") => svg("text", { class: "sym", x, y, "text-anchor": anchor }, ...parts(symbol, t).flatMap(([a, b]) => [svg("tspan", {}, a), ...(b ? [svg("tspan", { class: "sub", dy: 4 }, b)] : [])]));
  const symHtml = (symbol) => parts(symbol).flatMap(([a, b]) => [el("i", {}, a), ...(b ? [el("sub", {}, b)] : [])]);
  const picked = () => D.slices.map((s, i) => [s, i]).filter(([s]) => S.track === "all" || s.track === +S.track);
  const quantile = (xs, q) => { const a = [...xs].sort((x, y) => x - y), p = q * (a.length - 1), i = Math.floor(p); return a[i] + (a[Math.min(i + 1, a.length - 1)] - a[i]) * (p - i); };
  const legend = (id, items) => $(id).replaceChildren(...items.map(([color, label, cls]) => { const i = el("i", { class: cls || "" }); i.style.background = color; return el("span", {}, i, label); }));
  const table = (heads, rows) => el("table", {}, el("thead", {}, el("tr", {}, ...heads.map(([h, c]) => el("th", { class: c || "" }, h)))), el("tbody", {}, ...rows));
  const td = (v, cls) => el("td", { class: cls || "" }, v);
  const allRight = (s) => { const x = view(s).scores.updated; return x.ids_given > 0 && x.ids_right === x.ids_given; };

  function niceStep(span, count) { const raw = span / count, p = 10 ** Math.floor(Math.log10(raw)); return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw); }

  function tiles() {
    const rows = picked().map(([s]) => view(s).scores.updated), size = rows.map((r) => Math.abs(r[S.measure]));
    const before = picked().map(([s]) => Math.abs(view(s).scores.prediction[S.measure]));
    const given = rows.reduce((a, r) => a + r.ids_given, 0), right = rows.reduce((a, r) => a + r.ids_right, 0);
    const tile = (label, value, note) => el("div", { class: "tile" }, el("span", {}, label), el("b", {}, value), el("small", {}, note));
    $("tiles").replaceChildren(
      tile("Slices", String(rows.length), runName(`${S.noise}/${S.mode}`)),
      tile("Median error", num(quantile(size, 0.5)) + " m", "prediction " + num(quantile(before, 0.5)) + " m"),
      tile("90% are within", num(quantile(size, 0.9)) + " m", "prediction " + num(quantile(before, 0.9)) + " m"),
      tile("Worst", num(Math.max(...size)) + " m", "prediction " + num(Math.max(...before)) + " m"),
      tile("Right CSJ rows", given ? pct(right / given) : "n/a", right + " of " + given + " detections"),
      tile("All rows right", pct(given ? rows.filter((r) => r.ids_given && r.ids_right === r.ids_given).length / rows.filter((r) => r.ids_given).length : null), "solver claims " + pct(given ? rows.filter((r) => r.ids_given).reduce((a, r) => a + r.p_ca, 0) / rows.filter((r) => r.ids_given).length : null)));
  }

  function dots() {
    const W = 560, H = 230, L = 14, R = 14, B = 34, list = picked();
    const v = (s) => view(s).scores.updated[S.measure], signed = S.measure !== "horizontal_m";
    const values = list.map(([s]) => v(s));
    let lo = signed ? Math.min(...values, 0) : 0, hi = Math.max(...values, signed ? 0 : 0.01);
    const step = niceStep(Math.max(hi - lo, 1e-3), 6);
    lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step + 1e-9) * step;
    const bins = 36, x = (a) => L + ((a - lo) / (hi - lo)) * (W - L - R), stack = Array.from({ length: bins }, () => []);
    for (const item of list) stack[Math.min(bins - 1, Math.max(0, Math.floor(((v(item[0]) - lo) / (hi - lo)) * bins)))].push(item);
    const tallest = Math.max(...stack.map((b) => b.length)), gap = Math.min(13, (H - B - 12) / tallest), r = Math.min(5.5, Math.max(4, gap / 2));
    const g = [];
    for (let t = lo; t <= hi + step / 2; t += step) g.push(svg("line", { class: "grid", x1: x(t), x2: x(t), y1: 6, y2: H - B }), svg("text", { x: x(t), y: H - B + 16, "text-anchor": "middle" }, String(+t.toFixed(6))));
    g.push(svg("text", { x: W / 2, y: H - 3, "text-anchor": "middle" }, "error (m)"));
    stack.forEach((bin, b) => bin.sort((p, q) => allRight(q[0]) - allRight(p[0])).forEach(([s, i], k) => g.push(svg("circle", {
      class: "dot" + (i === S.slice ? " on" : ""), cx: L + ((b + 0.5) / bins) * (W - L - R), cy: H - B - r - 1 - k * gap, r,
      fill: allRight(s) ? "var(--s1)" : "var(--s2)", "aria-label": title(s), ...press(() => open(i)),
      ...tip(`${title(s)}\nerror ${num(v(s))} m\nCSJ rows right: ${view(s).scores.updated.ids_right} of ${view(s).scores.updated.ids_given}`) }))));
    $("dots").setAttribute("viewBox", `0 0 ${W} ${H}`); $("dots").replaceChildren(...g);
    legend("legend-dots", [["var(--s1)", "all CSJ rows right"], ["var(--s2)", "at least one row wrong, or none given"]]);
  }

  function cdf() {
    const W = 560, H = 230, L = 40, R = 14, B = 34, T = 8, sources = ["prediction", ...D.runs], look = (k) => (k === "prediction" ? ["var(--s3)", 2, null, D.chained ? "prediction (N1), chosen run" : "prediction (N1)"] : [COLOR[noiseOf(k)], k === D.runs[0] ? 5 : 2, modeOf(k) === MODES[0] ? null : "7 5", runName(k)]);
    const data = sources.map((k) => [k, picked().map(([s]) => Math.max(Math.abs((k === "prediction" ? view(s).scores.prediction : view(s, k).scores.updated)[S.measure]), 1e-3)).sort((a, b) => a - b)]);
    const all = data.flatMap(([, d]) => d), a = Math.floor(Math.log10(Math.min(...all))), b = Math.max(Math.ceil(Math.log10(Math.max(...all))), a + 1);
    const x = (v) => L + ((Math.log10(v) - a) / (b - a)) * (W - L - R), y = (p) => T + (1 - p) * (H - B - T), g = [];
    for (const p of [0, 0.25, 0.5, 0.75, 1]) g.push(svg("line", { class: "grid", x1: L, x2: W - R, y1: y(p), y2: y(p) }), svg("text", { x: L - 6, y: y(p) + 4, "text-anchor": "end" }, pct(p)));
    for (let t = a; t <= b; t++) g.push(svg("text", { x: x(10 ** t), y: H - B + 16, "text-anchor": "middle" }, String(+(10 ** t).toPrecision(1))));
    g.push(svg("text", { x: (L + W) / 2, y: H - 3, "text-anchor": "middle" }, "size of the error (m)"));
    for (const [k, d] of data) {
      let path = `M${x(d[0])},${y(0)}`;
      d.forEach((v, i) => { path += `H${x(v)}V${y((i + 1) / d.length)}`; });
      g.push(svg("path", { d: path + `H${W - R}`, fill: "none", stroke: look(k)[0], "stroke-width": look(k)[1], "stroke-dasharray": look(k)[2], "stroke-linejoin": "round" }));
    }
    const cross = svg("line", { class: "grid", y1: T, y2: H - B, visibility: "hidden" });
    g.push(cross, svg("rect", { x: L, y: T, width: W - L - R, height: H - B - T, fill: "transparent",
      onmousemove: (e) => {
        const box = $("cdf").getBoundingClientRect(), px = ((e.clientX - box.left) / box.width) * W, at = 10 ** (a + ((px - L) / (W - L - R)) * (b - a));
        cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
        tip(`within ${num(at)} m:\n` + data.map(([k, d]) => `${look(k)[3]} ${pct(d.filter((v) => v <= at).length / d.length)}`).join("\n")).onmousemove(e);
      },
      onmouseleave: () => { cross.setAttribute("visibility", "hidden"); $("tip").hidden = true; } }));
    $("cdf").setAttribute("viewBox", `0 0 ${W} ${H}`); $("cdf").replaceChildren(...g);
    legend("legend-cdf", sources.map((k) => [look(k)[0], look(k)[3], "key" + (look(k)[2] ? " dash" : "")]));
  }

  function flight() {
    const list = picked(), W = 1240, H = 200, L = 44, R = 10, B = 48, T = 8, v = (s) => view(s).scores.updated[S.measure];
    const values = list.map(([s]) => v(s)), step = niceStep(Math.max(Math.max(...values, 0) - Math.min(...values, 0), 1e-3), 4);
    const lo = Math.floor(Math.min(...values, 0) / step) * step, hi = Math.max(Math.ceil(Math.max(...values, 0) / step) * step, lo + step);
    const x = (i) => L + ((i + 0.5) / list.length) * (W - L - R), y = (a) => T + ((hi - a) / (hi - lo)) * (H - B - T), g = [];
    for (let t = lo; t <= hi + step / 2; t += step) g.push(svg("line", { class: "grid", x1: L, x2: W - R, y1: y(t), y2: y(t) }), svg("text", { x: L - 6, y: y(t) + 4, "text-anchor": "end" }, String(+t.toFixed(6))));
    const near = new Set(chainWindow().map(([, i]) => i)), shaded = list.map(([, i], k) => [i, k]).filter(([i]) => near.has(i)).map(([, k]) => k), wide = (W - L - R) / list.length;
    if (shaded.length) g.unshift(svg("rect", { class: "band", x: x(Math.min(...shaded)) - wide / 2, y: T, width: wide * (Math.max(...shaded) - Math.min(...shaded) + 1), height: H - B - T }));
    const every = Math.max(1, Math.ceil(list.length / 40));
    list.forEach(([s], k) => { if (s.index % every === 0) g.push(svg("text", { x: x(k), y: H - B + 14, "text-anchor": "middle" }, String(s.index))); });
    let from = 0;
    list.forEach(([s], i) => {
      const last = i === list.length - 1 || list[i + 1][0].track !== s.track;
      if (!last) return;
      g.push(svg("text", { x: (x(from) + x(i)) / 2, y: H - B + 29, "text-anchor": "middle" }, "track " + s.track + ", slice t"));
      g.push(svg("path", { d: list.slice(from, i + 1).map(([t], k) => `${k ? "L" : "M"}${x(from + k)},${y(v(t))}`).join(""), fill: "none", stroke: "var(--line)", "stroke-width": 2 }));
      from = i + 1;
    });
    list.forEach(([s, i], k) => g.push(svg("circle", { class: "dot" + (i === S.slice ? " on" : ""), cx: x(k), cy: y(v(s)), r: 5, fill: allRight(s) ? "var(--s1)" : "var(--s2)", "aria-label": title(s), ...press(() => open(i)), ...tip(`${title(s)}\nerror ${num(v(s))} m`) })));
    g.push(svg("text", { x: W / 2, y: H - 4, "text-anchor": "middle" }, "error in meters"));
    $("flight").setAttribute("viewBox", `0 0 ${W} ${H}`); $("flight").replaceChildren(...g);
  }

  function allTable() {
    const rows = picked().map(([s, i]) => { const p = view(s).scores.prediction, q = view(s).scores.updated;
      return el("tr", { class: "click" + (i === S.slice ? " on" : ""), ...press(() => open(i)) }, td(title(s)), td(num(p.horizontal_m), "num"), td(num(q.horizontal_m), "num"), td(num(q.along_m), "num"), td(num(q.cross_m), "num"), td(num(q.height_m), "num"), td(`${q.ids_right} of ${q.ids_given}`, "num"), td(q.ids_given ? pct(q.p_ca) : "none given", "num"), td(num(q.pieces), "num")); });
    $("all").className = "scroll";
    $("all").replaceChildren(table([["Slice"], ["Prediction error (m)", "num"], ["Error (m)", "num"], ["Along (m)", "num"], ["Cross (m)", "num"], ["Height (m)", "num"], ["Rows right", "num"], ["Claimed", "num"], ["Pieces", "num"]], rows));
  }

  const cur = () => D.slices[S.slice], trace = () => view(cur()).trace;
  const streetId = () => ((trace().rows[S.row] || {}).segment || {}).street_id;
  const streetName = (g) => (trace().streets[g] || { street: {} }).street.name || `street ${g}`;
  // An intersection by the streets that cross there. Its number j is only a place in this slice's list.
  const crossing = (j) => [...new Set(trace().junctions[j].inter.rows.map((r) => (trace().rows[r] ? trace().rows[r].segment.street || r : null)).filter(Boolean))].join(" × ") || "rows " + trace().junctions[j].inter.rows.join(", ");
  const meeting = (j) => trace().junctions[j].inter.rows.join("+");
  // The slice before or after the open one in the same track, as a position in D.slices; -1 at the ends.
  const neighbor = (step) => { const i = S.slice + step; return D.slices[i] && D.slices[i].track === cur().track ? i : -1; };
  function detState(id) {
    const d = trace().detections[id];
    if (!d) return ["#fff", "junction"];
    if (d.status !== "matched") return ["var(--s3)", d.status === "partial" ? "partial detection" : d.status];
    return view(cur()).truth.right[id] ? ["var(--s1)", "right CSJ rows"] : ["var(--s2)", "wrong CSJ rows"];
  }

  // The part of the frame on show: its left and top pixel and how many times it is enlarged. Lines and numbers keep
  // their size on screen (--u is one over the enlargement), so a road stays visible under its line.
  const MAX_ZOOM = 12, Z = { x: 0, y: 0, k: 1, slice: null };
  let dragged = false;
  function zoomed() {
    const [w, h] = cur().size, box = $("frame").querySelector("svg");
    Z.k = Math.min(MAX_ZOOM, Math.max(1, Z.k)); Z.x = Math.min(w - w / Z.k, Math.max(0, Z.x)); Z.y = Math.min(h - h / Z.k, Math.max(0, Z.y));
    box.setAttribute("viewBox", `${Z.x} ${Z.y} ${w / Z.k} ${h / Z.k}`);
    box.style.setProperty("--u", 1 / Z.k);
    box.classList.toggle("near", Z.k > 1);
    $("zoom-out").disabled = $("zoom-all").disabled = Z.k <= 1; $("zoom-in").disabled = Z.k >= MAX_ZOOM;
    $("zoom-at").textContent = `${Z.k.toFixed(1)}×`;
  }
  // Enlarge by ``by``, keeping what lies at the share (fx, fy) of the view in place.
  function zoomBy(by, fx = 0.5, fy = 0.5) {
    const [w, h] = cur().size, k = Math.min(MAX_ZOOM, Math.max(1, Z.k * by));
    Z.x += fx * (w / Z.k - w / k); Z.y += fy * (h / Z.k - h / k); Z.k = k;
    zoomed();
  }
  function pan(dx, dy) { const [w, h] = cur().size; Z.x -= dx * w / Z.k; Z.y -= dy * h / Z.k; zoomed(); } // shares of the view
  function zoomControls() {
    const box = $("frame"), at = new Map();
    const share = (e) => { const r = box.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; };
    const middle = () => { const p = [...at.values()]; return [0, 1].map((i) => p.reduce((sum, q) => sum + q[i], 0) / p.length); };
    const spread = () => { const [p, q] = [...at.values()], r = box.getBoundingClientRect(); return Math.hypot((p[0] - q[0]) * r.width, (p[1] - q[1]) * r.height); };
    let start = null;
    box.addEventListener("wheel", (e) => {
      if (e.deltaY > 0 && Z.k <= 1) return; // nothing left to zoom out of: let the page scroll
      e.preventDefault();
      zoomBy(Math.exp(-Math.max(-100, Math.min(100, e.deltaY * (e.deltaMode ? 30 : 1))) * 0.003), ...share(e));
    }, { passive: false });
    box.addEventListener("dblclick", (e) => { e.preventDefault(); zoomBy(2, ...share(e)); });
    box.addEventListener("pointerdown", (e) => { if (e.button) return; if (!at.size) { dragged = false; start = [e.clientX, e.clientY]; } at.set(e.pointerId, share(e)); });
    addEventListener("pointermove", (e) => {
      if (!at.has(e.pointerId)) return;
      if (!dragged && at.size < 2 && Math.hypot(e.clientX - start[0], e.clientY - start[1]) < 4) return; // still a click
      dragged = true;
      const from = middle(), apart = at.size > 1 ? spread() : 0;
      at.set(e.pointerId, share(e));
      const to = middle();
      pan(to[0] - from[0], to[1] - from[1]);
      if (apart) zoomBy(spread() / apart, ...to);
    });
    for (const end of ["pointerup", "pointercancel"]) addEventListener(end, (e) => at.delete(e.pointerId));
    box.addEventListener("click", (e) => { if (dragged) { e.stopPropagation(); dragged = false; } }, true); // the end of a drag picks nothing
    $("zoom-in").onclick = () => zoomBy(1.6); $("zoom-out").onclick = () => zoomBy(1 / 1.6); $("zoom-all").onclick = () => zoomBy(0);
  }

  function frame() {
    const s = cur(), [w, h] = s.size, lw = w / 200, onScreen = (v) => `calc(${v}px * var(--u))`, g = [svg("image", { href: s.image, width: w, height: h })];
    const path = (parts, color, dash, wide) => parts.map((p) => svg("path", { d: "M" + p.map((q) => q.join(",")).join("L"), fill: "none", stroke: color, style: `stroke-width:${onScreen(wide ? lw * 2.4 : lw)}${dash ? `;stroke-dasharray:${dash}` : ""}` }));
    for (const [name, on, dash] of [["truth", S.layers.truth, null], ["prediction", S.layers.prediction, `${onScreen(lw * 3)} ${onScreen(lw * 2)}`], ["updated", S.layers.solver, null]]) {
      if (!on) continue;
      const color = name === "truth" ? "#fff" : name === "prediction" ? "#ffd84d" : "#8ec5ff";
      for (const [row, views] of Object.entries(view(s).lines)) g.push(...path(views[name] || [], color, dash, row === S.row));
    }
    if (S.layers.detections) for (const d of s.detections) {
      const [color, what] = detState(d.id);
      if (d.kind === "junction") { g.push(svg("circle", { cx: d.px[0][0], cy: d.px[0][1], r: d.r, fill: "none", stroke: "#fff", style: `stroke-width:${onScreen(lw)}` })); continue; }
      if (d.px.length < 2) continue;
      const m = d.px[Math.floor(d.px.length / 2)], t = trace().detections[d.id], pick = () => { if (t.rows.length) { pickRow(t.rows[0]); } else if (best(t)) pickRow(best(t)); };
      g.push(svg("path", { d: "M" + d.px.map((q) => q.join(",")).join("L"), fill: "none", stroke: color, style: `stroke-width:${onScreen(lw * 2.2)}`, "stroke-linecap": "round", ...press(pick), ...tip(`Detection ${d.id}: ${what}\n${t.rows.length ? "CSJ rows " + num(t.rows) : "most likely " + likely(t)}\ntruth ${Object.keys(view(s).truth.rows[d.id] || {}).join(", ") || "none"}`) }));
      g.push(svg("text", { x: m[0], y: m[1], style: `font-size:${onScreen(w / 34)}`, "text-anchor": "middle" }, String(d.id)));
    }
    $("frame").replaceChildren(svg("svg", { viewBox: `0 0 ${w} ${h}` }, ...g));
    if (Z.slice !== S.slice) Object.assign(Z, { x: 0, y: 0, k: 1, slice: S.slice }); // another slice shows other ground
    zoomed();
    legend("legend-frame", [["var(--s1)", "right CSJ rows", "key"], ["var(--s2)", "wrong CSJ rows", "key"], ["var(--s3)", "partial or false", "key"], ["#8ec5ff", "map from updated state", "key"], ["#ffd84d", "map from predicted state", "key"]]);
    const names = { detections: "Detections", solver: "Map, updated state", prediction: "Map, predicted state", truth: "Map, true state" };
    $("layers").replaceChildren(...Object.keys(names).map((k) => { const box = el("input", { type: "checkbox", onchange: () => { S.layers[k] = !S.layers[k]; frame(); } }); box.checked = S.layers[k]; return el("label", {}, box, " " + names[k]); }));
  }

  const best = (d) => (Object.entries(d.row_probability).filter(([k]) => trace().rows[k]).sort((a, b) => b[1] - a[1])[0] || [])[0];
  const likely = (d) => [...Object.entries(d.row_probability).sort((a, b) => b[1] - a[1]).filter(([, p]) => p >= 0.01).slice(0, 4).map(([k, p]) => `${k} ${pct(p)}`), ...(d.false_probability >= 0.01 ? ["false " + pct(d.false_probability)] : [])].join(", ") || "none";
  // Picking a row also picks one of its intersections (a detected one if it has any), unless the open one already is.
  function pickRow(id) {
    S.row = id;
    const at = ((trace().rows[id] || {}).segment || { intersections: [] }).intersections.map(String);
    if (!at.includes(S.junction)) S.junction = at.find((j) => trace().junctions[j].presence_j.status === "detected") ?? at[0] ?? null;
    slice();
  }
  function pickStreet(g) { const rows = trace().streets[g].street.rows; pickRow(rows.find((r) => trace().rows[r].presence.status === "detected") ?? rows[0]); }
  function pickJunction(j) { S.junction = String(j); const rows = trace().junctions[j].inter.rows.filter((r) => trace().rows[r]); if (!rows.includes(S.row) && rows.length) S.row = rows[0]; slice(); }

  function rowsTable() {
    const t = trace(), order = { detected: 0, "in pieces": 1, "not detected": 2 };
    const rows = Object.entries(t.rows).sort((a, b) => order[a[1].presence.status] - order[b[1].presence.status] || b[1].occ_hat.in_view - a[1].occ_hat.in_view).map(([id, r]) =>
      el("tr", { class: "click" + (id === S.row ? " on" : ""), ...press(() => pickRow(id)) }, td(id), td(r.segment.street || ""), td(r.presence.status), td([...r.presence.detections, ...Object.entries(r.presence.pieces).map(([d, p]) => `${d} (${pct(p)})`)].join(", ") || "none"), td(pct(r.occ_hat.clear), "num"), td(pct(r.occ_hat.partial), "num"), td(pct(r.occ_hat.hidden), "num"), td(pct(r.occ_hat.absent), "num"), td(pct(r.occ_hat.in_view), "num"), td(cur().outside[id] == null ? "" : pct(cur().outside[id]), "num")));
    $("rows").replaceChildren(table([["CSJ row"], ["Street"], ["Object Presence"], ["Detections"], ["Clear", "num"], ["Partial", "num"], ["Hidden", "num"], ["Not there", "num"], ["In view", "num"], ["Road not in mask", "num"]], rows));
  }

  function nodeValues(id) {
    const t = trace(), spec = D.dag.nodes.find((n) => n.id === id), truth = view(cur()).truth, own = {};
    const known = (spec.plate === "row" ? (t.rows[S.row] || {})[id] : spec.plate === "junction" ? (t.junctions[S.junction] || {})[id] : spec.plate === "street" ? (t.streets[streetId()] || {})[id] : null) || t.nodes[id];
    const errors = (e) => Object.assign(own, { error_along_m: e.along_m, error_cross_m: e.cross_m, error_height_m: e.height_m });
    if (id === "x") Object.assign(own, truth.x);
    if (id === "upd") errors(view(cur()).scores.updated);
    if (id === "pred") errors(view(cur()).scores.prediction);
    if (id === "prev" && known && neighbor(-1) >= 0) errors(view(D.slices[neighbor(-1)]).scores.updated);
    if (id === "presence") for (const d of (known && known.detections) || []) own[`detection ${d} covers`] = Object.keys(truth.rows[d] || {});
    return [known || {}, own];
  }
  const top = (k) => { const m = ["clear", "partial", "hidden", "absent"].sort((a, b) => (k[b] || 0) - (k[a] || 0))[0]; return `${m === "absent" ? "not there" : m} ${pct(k[m])}`; };
  const BRIEF = { prev: (k, o) => (o.error_along_m == null ? "from the slice before" : `error ${num(Math.hypot(o.error_along_m, o.error_cross_m))} m`), noise_x: (k) => `±${num(k.sigma_lateral_m)} m (1σ)`, pred: (k) => `±${num(k.sigma_lateral_m)} m (1σ)`, upd: () => `error ${num(view(cur()).scores.updated.horizontal_m)} m`, x: (k, o) => `${num(Math.hypot(o.east_m, o.north_m))} m from predicted`,
    noise_O: (k) => (k.seconds_since_previous == null ? "no slice before" : `changed: ${pct(k.change_probability)}`),
    presence: (k) => (k.status === "in pieces" ? `in pieces: ${num(Object.keys(k.pieces))}` : k.status), presence_j: (k) => (k.status === "detected" ? `${k.probability_seen_whole >= 0.5 ? "whole" : "in part"} (${k.detection})` : k.status),
    occ_hat: top, occ_hat_prev: top, street_hat: top, street_hat_prev: top, street: (k) => k.name || `${k.rows.length} rows`, occ_j_hat: top,
    segment: (k) => k.street || "", inter: (k) => `${k.rows.length} rows meet`, loc_hat: (k) => `off by ${num(Math.abs(k.off_centerline_after_update_m))} m`, center_hat: (k) => `off by ${num(k.off_center_after_update_m)} m`, hat_FoV: (k) => `${k.candidate_rows} rows`, Label: (k) => `${k.road_detections} roads, ${k.junction_detections} junctions`,
    noise_center: (k) => `±${num(k.sigma_whole_m)} or ±${num(k.sigma_part_m)} m`, loc: (k) => `${num(k.distance_from_predicted_m)} m away`, center: (k) => `${num(k.distance_from_predicted_m)} m away` };
  function brief(id) {
    const [known, own] = nodeValues(id);
    if (!Object.keys(known).length && !Object.keys(own).length) return "";
    if (BRIEF[id]) return BRIEF[id](known, own);
    const [k, v] = Object.entries(known)[0];
    return (/^sigma/.test(k) ? "±" : "") + show(k, v).replace(/^\+(?=.*%)/, /sigma/.test(k) ? "" : "+") + (/_m$/.test(k) ? " m" : /_deg$/.test(k) ? "°" : "");
  }

  // The open slice and up to two on either side, in the same track.
  const chainWindow = () => D.slices.map((s, i) => [s, i]).filter(([s, i]) => s.track === cur().track && Math.abs(i - S.slice) <= 2);
  function chainView() {
    const list = chainWindow(), W = 1240, CW = 196, GAP = (W - 28 - 5 * CW) / 4, H = 142, g = [];
    const place = new Map(list.map(([, i]) => [i, 14 + (i - S.slice + 2) * (CW + GAP)]));
    for (const [s, i] of list) {
      const x = place.get(i), v = view(s), r = v.trace.rows[S.row], now = r && r.occ_hat, y = 12;
      const line = (symbol, text, k) => [symSvg(symbol, x + 10, y + 36 + 24 * k, s.index, "start"), svg("text", { x: x + 84, y: y + 36 + 24 * k }, text)];
      g.push(svg("g", { class: "card" + (i === S.slice ? " on" : ""), "aria-label": `chain ${title(s)}`, ...press(() => open(i)) },
        svg("rect", { x, y, width: CW, height: 118, rx: 8 }), svg("text", { class: "h", x: x + 10, y: y + 17 }, `t = ${s.index}`),
        ...line("x̂_{t|t-1}", `${num(v.scores.prediction.horizontal_m)} m off`, 0), ...line("x̂_{t|t}", `${num(v.scores.updated.horizontal_m)} m off`, 1),
        ...line("Ô_{k,t}", now ? top(now) : "not in view", 2), ...line("κ_{k,t}", r ? r.presence.status : "", 3)));
      if (place.has(i + 1)) {
        const a = x + CW, b = place.get(i + 1), n = view(D.slices[i + 1]).trace.nodes.noise_O, on = D.chained;
        g.push(svg("path", { class: "edge out", "marker-end": "url(#arrowc)", "stroke-dasharray": on ? null : "4 4", d: `M${a + 2},${y + 56}L${b - 3},${y + 32}` }), svg("path", { class: "edge out", "marker-end": "url(#arrowc)", "stroke-dasharray": on ? null : "4 4", d: `M${a + 2},${y + 80}L${b - 3},${y + 80}` }));
        g.push(svg("text", { x: (a + b) / 2, y: y + 22, "text-anchor": "middle" }, "+ v Δt"), svg("text", { x: (a + b) / 2, y: y + 98, "text-anchor": "middle" }, on && n.seconds_since_previous != null ? pct(n.change_probability) : ""));
      }
    }
    g.unshift(svg("defs", {}, svg("marker", { id: "arrowc", viewBox: "0 0 8 8", refX: 8, refY: 4, markerWidth: 5, markerHeight: 5, orient: "auto" }, svg("path", { d: "M0,0L8,4L0,8z", fill: "var(--s2)" }))));
    $("chainview").replaceChildren(svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "The slices around this one" }, ...g));
  }

  function graph() {
    const t = trace(), W = 1000, BW = 235, RH = 27, X = [8, 382, 757], order = { detected: 0, "in pieces": 1, "not detected": 2 };
    const rows = Object.entries(t.rows).filter(([id, r]) => r.occ_hat.in_view >= 0.5 || r.presence.status !== "not detected" || id === S.row).sort((a, b) => order[a[1].presence.status] - order[b[1].presence.status]).map(([id]) => id);
    // Rows under their street; the streets of detected rows come first. A street's name takes a line of its own.
    const groups = [...new Set(rows.map((id) => t.rows[id].segment.street_id))].map((g) => [g, rows.filter((id) => t.rows[id].segment.street_id === g)]), lines = groups.flatMap(([g, ids]) => [[g, null], ...ids.map((id) => [g, id])]);
    const at = new Map(lines.map(([, id], i) => [id, i]).filter(([id]) => id)), mean = (ids) => { const p = ids.filter((r) => at.has(r)).map((r) => at.get(r)); return p.length ? p.reduce((a, b) => a + b, 0) / p.length : 1e3; };
    const dets = Object.entries(t.detections).filter(([, d]) => d.status !== "no centerline").map(([id, d]) => [id, mean(d.rows.length ? d.rows : [best(d)]), d]).sort((a, b) => a[1] - b[1]);
    const joins = Object.entries(t.junctions).filter(([, j]) => j.occ_j_hat.in_view >= 0.5 && j.inter.rows.some((r) => at.has(r))).map(([id, j]) => [id, mean(j.inter.rows), j]).sort((a, b) => a[1] - b[1]);
    const count = Math.max(lines.length, dets.length, joins.length), H = 16 + count * RH, y = (i, n) => 8 + (i + 0.5) * ((H - 16) / n), g = [], mine = new Set(t.rows[S.row] ? t.rows[S.row].segment.intersections.map(String) : []);
    const near = new Set(joins.filter(([id]) => mine.has(id)).flatMap(([, , j]) => j.inter.rows)), link = (xa, ya, xb, yb, attrs) => g.push(svg("path", { d: `M${xa},${ya}C${(xa + xb) / 2},${ya} ${(xa + xb) / 2},${yb} ${xb},${yb}`, ...attrs }));
    dets.forEach(([, , d], i) => { for (const [r, p] of Object.entries(d.row_probability)) if (at.has(r) && p >= 0.02) link(X[0] + BW, y(i, dets.length), X[1], y(at.get(r), lines.length), { fill: "none", stroke: d.status === "matched" ? "var(--s1)" : "var(--s3)", "stroke-width": 1 + 4 * Math.min(p, 1), "stroke-dasharray": d.status === "matched" ? null : "6 4", opacity: r === S.row ? 1 : 0.55, ...tip(`P(row ${r}) = ${pct(p)}`) }); });
    joins.forEach(([id, , j], i) => { for (const r of j.inter.rows) if (at.has(r)) link(X[1] + BW, y(at.get(r), lines.length), X[2], y(i, joins.length), { class: "link", stroke: mine.has(id) ? "var(--s2)" : null, style: mine.has(id) ? "stroke:var(--s2)" : null, "stroke-width": mine.has(id) ? 2.2 : 1.2 }); });
    const box = (x, yy, text, cls, label, f, hint) => g.push(svg("g", { class: "gnode" + cls, "aria-label": label, ...press(f), ...tip(hint) }, svg("rect", { x, y: yy - 11, width: BW, height: 22, rx: 5 }), svg("text", { x: x + 7, y: yy + 4 }, text.length > 40 ? text.slice(0, 39) + "…" : text)));
    dets.forEach(([id, , d], i) => box(X[0], y(i, dets.length), `detection ${id}: ${d.status === "matched" ? d.rows.join("+") : likely(d)}`, "", `graph detection ${id}`, () => { const r = d.rows[0] || best(d); if (r) pickRow(r); }, `Detection ${id}, ${d.status}\n${likely(d)}`));
    lines.forEach(([gId, id], i) => {
      if (!id) { const h = t.streets[gId]; g.push(svg("text", { class: "street", x: X[1], y: y(i, lines.length) + 7 }, `${streetName(gId)}: ${top(h.street_hat)}`)); return; }
      const r = t.rows[id]; box(X[1], y(i, lines.length), `k = ${id} ${r.presence.status}, ${top(r.occ_hat)}`, id === S.row ? " on" : near.has(id) ? " near" : "", `graph row ${id}`, () => pickRow(id), `CSJ row ${id} ${r.segment.street || ""}\n${r.presence.status}\nclear ${pct(r.occ_hat.clear)}, partial ${pct(r.occ_hat.partial)}, hidden ${pct(r.occ_hat.hidden)}, not there ${pct(r.occ_hat.absent)}`); });
    joins.forEach(([id, , j], i) => box(X[2], y(i, joins.length), `j = ${id} ${BRIEF.presence_j(j.presence_j)}, ${top(j.occ_j_hat)}`, id === S.junction ? " on" : "", `graph intersection ${id}`, () => pickJunction(id), `Intersection ${id}, ${crossing(id)}\nrows ${j.inter.rows.join(", ")}\n${j.presence_j.status}${j.inter.covered_by_other_discs_share > 0 ? `\n${pct(j.inter.covered_by_other_discs_share)} under other discs on the map` : ""}`));
    $("graph").replaceChildren(svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Detections, rows by street, and intersections" }, ...g));
    legend("legend-graph", [["var(--s1)", "matched detection, sets position", "key"], ["var(--s3)", "partial detection, probabilities only", "key dash"], ["var(--s2)", "intersections of the picked row", "key"], ["var(--s1)", "rows that meet it there", "box"]]);
  }

  const CX = 166, CY = 70, BW = 142, BH = 56;
  function dag() {
    const at = Object.fromEntries(D.dag.nodes.map((n) => [n.id, [20 + n.x * CX, 12 + n.y * CY]])), g = [svg("defs", {}, ...[1, 2].map((k) => svg("marker", { id: "arrow" + k, viewBox: "0 0 8 8", refX: 8, refY: 4, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" }, svg("path", { d: "M0,0L8,4L0,8z", fill: `var(--s${k})` }))))];
    for (const [plate, name] of Object.entries(D.dag.plates)) {
      const ys = D.dag.nodes.filter((n) => n.plate === plate).map((n) => at[n.id][1]), xs = D.dag.nodes.filter((n) => n.plate === plate).map((n) => at[n.id][0]), pick = plate === "row" ? S.row : plate === "street" ? streetId() : S.junction;
      g.push(svg("rect", { class: "plate", x: Math.min(...xs) - 10, y: Math.min(...ys) - 24, width: Math.max(...xs) - Math.min(...xs) + BW + 20, height: Math.max(...ys) - Math.min(...ys) + BH + 34, rx: 10 }), svg("text", { x: Math.max(...xs) + BW, y: Math.min(...ys) - 8, "text-anchor": "end" }, `${name}; shown: ${pick ?? "none"}`));
    }
    const edges = D.dag.edges.map(([a, b]) => [a, b, b === S.node ? 1 : a === S.node ? 2 : 0]).sort((p, q) => p[2] - q[2]);
    for (const [a, b, rank] of edges) {
      const [ax, ay] = at[a], [bx, by] = at[b], same = Math.abs(ax - bx) < 1, near = Math.abs(ay - by) < 1.3 * CY, right = ax + BW, down = by > ay;
      const d = same && !near ? `M${right},${ay + BH / 2}C${right + 26},${ay + BH / 2} ${right + 26},${by + BH / 2} ${right},${by + BH / 2}` : same ? `M${ax + BW / 2},${ay + (down ? BH : 0)}L${bx + BW / 2},${by + (down ? 0 : BH)}` : `M${ax + BW},${ay + BH / 2}C${ax + BW + 45},${ay + BH / 2} ${bx - 45},${by + BH / 2} ${bx},${by + BH / 2}`;
      g.push(svg("path", { "marker-end": rank ? `url(#arrow${rank})` : null, class: "edge" + (rank === 1 ? " in" : rank === 2 ? " out" : ""), d }));
    }
    for (const n of D.dag.nodes) {
      const [x, y] = at[n.id], value = brief(n.id), mid = x + BW / 2;
      g.push(svg("g", { class: `nodebox ${n.kind}${n.id === S.node ? " on" : ""}${n.plate !== "slice" && !value && n.kind !== "noise" ? " off" : ""}`, "data-node": n.id, "aria-label": `${n.label} (${n.id})`, ...press(() => { S.node = n.id; dag(); node(); }) },
        svg("rect", { x, y, width: BW, height: BH, rx: n.kind === "noise" ? 2 : n.kind === "computed" || n.kind === "state" ? 22 : 6 }),
        ...(n.symbol ? [symSvg(n.symbol, mid, y + 16)] : []), svg("text", { x: mid, y: y + 33, "text-anchor": "middle" }, n.label), svg("text", { class: "v", x: mid, y: y + 48, "text-anchor": "middle" }, value.length > 24 ? value.slice(0, 23) + "…" : value)));
    }
    const wide = Math.max(...D.dag.nodes.map((n) => n.x)), tall = Math.max(...D.dag.nodes.map((n) => n.y));
    $("dag").replaceChildren(svg("svg", { viewBox: `0 0 ${40 + wide * CX + BW} ${36 + tall * CY + BH}` }, ...g));
    const r = trace().rows[S.row];
    $("dagfor").textContent = `for slice t = ${cur().index}` + (r ? `, CSJ row k = ${S.row}${r.segment.street ? " (" + r.segment.street + ")" : ""}` : "") + (S.junction != null ? `, intersection j = ${S.junction} (${crossing(S.junction)})` : "");
    legend("legend-dag", [["var(--surface)", "world", "box"], ["var(--hidden)", "hidden, solved for", "box"], ["var(--noise)", "noise", "box"], ["var(--computed)", "computed", "box"], ["var(--state)", "state estimate", "box"], ["var(--s1)", "causes of the picked node", "key"], ["var(--s2)", "what it causes", "key"]]);
  }

  // One probability table. ``mark`` is the row to highlight; a row can carry a click.
  function probabilities({ title: name, head, rows, bands, observed }, mark = -1, go = null) {
    let note = "";
    if (bands) {
      const [from, key_] = observed, v = nodeValues(from)[0][key_];
      if (v != null) { mark = bands.findIndex((b) => Math.abs(v) < b); if (mark < 0) mark = bands.length; note = " The marked line is what was measured here."; }
    }
    return el("div", {}, el("div", { class: "cap" }, name + "." + note), table(head.map((h, i) => [h, i ? "num" : ""]), rows.map((r, i) => el("tr", { class: (i === mark ? "on" : "") + (go ? " click" : ""), ...(go ? press(() => go(i)) : {}) }, ...r.map((c, k) => td(typeof c === "number" ? (c > 0 && c < 0.001 ? "<0.1%" : c < 0.1 ? (100 * c).toFixed(1) + "%" : pct(c)) : String(c), k ? "num" : ""))))));
  }
  const three = (o, s = "") => ["clear", "partial", "hidden"].map((k) => o[k + s]), four = (o, s = "") => [...three(o, s), o["absent" + s]];
  function solved(id, known) {
    const t = trace(), head = ["", "clear", "partial", "hidden"], head4 = [...head, "not there"], out = [];
    if (id === "occ_hat" && known.clear != null) out.push(probabilities({ title: "P(row's state)", head: head4, rows: [["before this frame", ...four(known, "_before")], ["with this frame, the row alone", ...four(known, "_alone")], ["with this frame and its street", ...four(known)]] }, 2));
    if (id === "street_hat" && known.clear != null) out.push(probabilities({ title: "P(street's condition)", head: head4, rows: [["before this frame", ...four(known, "_before")], ["with this frame", ...four(known)]] }, 1));
    if (["street", "street_hat"].includes(id) && t.streets[streetId()]) {
      const rows = t.streets[streetId()].street.rows;
      out.push(probabilities({ title: "The street's rows. Click one to open it", head: ["CSJ row", ...head4.slice(1), "presence"], rows: rows.map((r) => [r, ...four(t.rows[r].occ_hat), t.rows[r].presence.status]) }, rows.indexOf(S.row), (i) => pickRow(rows[i])));
    }
    if (id === "occ_j_hat" && known.clear != null) out.push(probabilities({ title: "P(intersection's state | everything measured)", head, rows: [["with this frame", ...three(known)]] }));
    if ((id === "occ_j_hat" || id === "inter" || id === "presence_j") && t.junctions[S.junction]) {
      const rows = t.junctions[S.junction].inter.rows.filter((r) => t.rows[r]);
      out.push(probabilities({ title: "The rows that meet here. Click one to open it", head: ["CSJ row", "clear", "partial", "hidden", "presence"], rows: rows.map((r) => [r, ...three(t.rows[r].occ_hat), t.rows[r].presence.status]) }, rows.indexOf(S.row), (i) => pickRow(rows[i])));
    }
    if (id === "presence" && known.status) {
      const effect = t.influence.rows[S.row], rows = Object.entries(t.detections).filter(([, d]) => (d.row_probability[S.row] || 0) >= 0.005).sort((a, b) => b[1].row_probability[S.row] - a[1].row_probability[S.row]);
      out.push(probabilities({ title: "P(detection shows this row)", head: ["Detection", "probability", "as"], rows: rows.map(([d, v]) => [d, v.row_probability[S.row], v.status === "matched" ? "match" : "piece"]) }));
      if (effect) out.push(probabilities({ title: "P(a clean detection shows this row), and what it would be without the partial detections", head: ["", "probability"], rows: [["with everything", effect.now], ["without any partial detection", effect.without_any], ...Object.entries(effect.without).filter(([, p]) => Math.abs(p - effect.now) >= 0.005).map(([d, p]) => [`without detection ${d}`, p])] }, 0));
      const links = (t.rows[S.row] ? t.rows[S.row].segment.intersections : []).flatMap((j) => t.junctions[j].inter.rows.filter((r) => r !== S.row && t.rows[r]).map((r) => [j, r]));
      const same = ((t.streets[streetId()] || { street: { rows: [] } }).street.rows).filter((r) => r !== S.row);
      if (same.length) out.push(probabilities({ title: "Other rows of its street. Click one to open it", head: ["CSJ row", "presence", "row state"], rows: same.map((r) => [r, t.rows[r].presence.status, top(t.rows[r].occ_hat)]) }, -1, (i) => pickRow(same[i])));
      if (links.length) out.push(probabilities({ title: "Rows connected to this one through an intersection. Click one to open it", head: ["Through", "CSJ row", "presence", "row state"], rows: links.map(([j, r]) => [`intersection ${j}`, r, t.rows[r].presence.status, top(t.rows[r].occ_hat)]) }, -1, (i) => pickRow(links[i][1])));
    }
    return out;
  }

  function node() {
    const n = D.dag.nodes.find((m) => m.id === S.node), [known, own] = nodeValues(S.node), label = (id) => D.dag.nodes.find((m) => m.id === id);
    const plain = (v) => (v && typeof v === "object" && !Array.isArray(v) ? Object.entries(v).map(([d, p]) => `${d} (${pct(p)})`).join(", ") || "none" : v);
    const list = (o) => el("table", {}, el("tbody", {}, ...Object.entries(o).map(([k, v]) => el("tr", {}, td(key(k)), td(show(k, plain(v)), "num")))));
    const links = (ids) => (ids.length ? ids.map((id) => el("button", { type: "button", onclick: () => { S.node = id; dag(); node(); } }, ...(label(id).symbol ? [...symHtml(label(id).symbol), " "] : []), label(id).label)) : ["none"]);
    const kids = [el("h4", {}, ...(n.symbol ? [...symHtml(n.symbol), " "] : []), n.label), el("div", { class: "hint" }, n.mechanism)];
    const step = n.id === "prev" || n.id === "pred" || n.id === "occ_hat_prev" || n.id === "street_hat_prev" ? -1 : n.id === "upd" ? 1 : 0, to = step ? neighbor(step) : -1;
    if (D.chained && to >= 0) kids.push(el("button", { type: "button", id: "chain", onclick: () => { S.node = n.id === "occ_hat_prev" ? "occ_hat" : n.id === "street_hat_prev" ? "street_hat" : step < 0 ? "upd" : "prev"; open(to); } }, step < 0 ? `Open slice t = ${D.slices[to].index}, where this was computed` : `Open slice t = ${D.slices[to].index}, which starts from this state`));
    if (n.id === "prev" && !Object.keys(known).length) kids.push(el("div", {}, D.chained ? "The first slice starts on the trajectory, not from an earlier answer." : "Slices were solved separately, from the simulator's stored prediction."));
    const cpt = [...solved(n.id, known), ...((view(cur()).tables[n.id] || D.tables[S.noise][n.id] || []).map((t) => probabilities(t)))];
    if (cpt.length) kids.push(el("h5", {}, "Conditional probabilities"), ...cpt);
    const which = n.plate === "street" && S.row ? `Value, ${streetName(streetId())}` : n.plate === "row" && S.row ? `Value, CSJ row ${S.row}` : n.plate === "junction" && S.junction != null ? `Value, intersection ${S.junction}` : "Value";
    if (Object.keys(known).length) kids.push(el("h5", {}, which), list(known));
    if (Object.keys(own).length) kids.push(el("h5", {}, "Truth (simulator)"), list(own));
    if (!Object.keys(known).length && !Object.keys(own).length) kids.push(el("h5", {}, "Value"), n.plate === "slice" ? "Not observed." : "Nothing for this one in this slice.");
    if (!cpt.length) kids.push(el("h5", {}, "Conditional probabilities"), n.id === "noise_radius" ? "None: radius is not used as evidence." : "None: given its causes, this follows without chance.");
    kids.push(el("h5", {}, "Causes"), ...links(D.dag.edges.filter((e) => e[1] === n.id).map((e) => e[0])), el("h5", {}, "What it causes"), ...links(D.dag.edges.filter((e) => e[0] === n.id).map((e) => e[1])));
    $("node").replaceChildren(...kids);
  }

  function streets() {
    const t = trace(), rows = Object.entries(t.rows).filter(([, r]) => r.presence.status !== "detected" && r.occ_hat.in_view >= 0.5).map(([id, r]) => [id, r, t.streets[r.segment.street_id].street.rows.filter((o) => t.rows[o].presence.status === "detected")]).sort((a, b) => b[2].length - a[2].length || a[1].occ_hat.absent - b[1].occ_hat.absent);
    $("streets").replaceChildren(rows.length ? table([["CSJ row"], ["Street"], ["Object Presence"], ["Detected rows of its street"], ["It is there: alone", "num"], ["with its street", "num"], ["Clear: alone", "num"], ["with its street", "num"]], rows.map(([id, { occ_hat: o, segment, presence }, seen]) =>
      el("tr", { class: "click" + (id === S.row ? " on" : ""), ...press(() => { S.node = "occ_hat"; pickRow(id); }) }, td(id), td(segment.street || ""), td(presence.status), td(seen.join(", ") || "none"), td(share(1 - o.absent_alone), "num"), td(share(1 - o.absent), "num"), td(share(o.clear_alone), "num"), td(share(o.clear), "num")))) : "Every row in view was detected.");
  }

  function influence() {
    const { ids, detections: all } = trace().influence, entries = Object.entries(all);
    $("influence-note").textContent = entries.length ? `Partial detections never set position, but they count for the IDs. With all of them the best set of IDs has ${pct(ids.now)}; without any it would have ${pct(ids.without_any)}. Taken out one at a time:` : "No partial detections in this slice.";
    $("influence").replaceChildren(...(entries.length ? [table([["Partial detection"], ["Which row it is a piece of"], ["Touches"], ["Best set without it", "num"], ["Best set with it", "num"]], entries.map(([d, v]) => el("tr", { class: "click", ...press(() => { const r = best(trace().detections[d]); if (r) pickRow(r); }) }, td(d), td(likely({ row_probability: v.rows, false_probability: v.false_probability }), "wrap"), td(v.touches.length ? "intersection " + v.touches.join(", ") : "none"), td(pct(v.ids_without), "num"), td(pct(ids.now), "num"))))] : []));
  }

  function sets() {
    const h = trace().hypotheses, names = Object.keys(h[0].terms), first = h[0].roads, truth = view(cur()).truth.x;
    $("sets").replaceChildren(table([["Probability", "num"], ["Error (m)", "num"], ["What differs from the best set"], ...names.map((n) => [n, "num"])], h.map((s, i) => {
      const ids = [...new Set([...Object.keys(first), ...Object.keys(s.roads)])], differ = ids.filter((d) => String(first[d]) !== String(s.roads[d]));
      const what = i === 0 ? Object.entries(s.roads).map(([d, r]) => `${d} → ${r.join("+")}`).join("; ") || "nothing matched" : differ.map((d) => `${d} → ${s.roads[d] ? s.roads[d].join("+") : "partial or false"}`).join("; ") || "intersections: " + ([...new Set([...Object.keys(h[0].junctions), ...Object.keys(s.junctions)])].filter((d) => h[0].junctions[d] !== s.junctions[d]).map((d) => `${d} → ${s.junctions[d] ?? "false"}`).join("; ") || "none");
      return el("tr", { class: i ? "" : "on" }, td(pct(s.probability), "num"), td(num(Math.hypot(s.east_m - truth.east_m, s.north_m - truth.north_m)), "num"), td(what, "wrap"), ...names.map((n) => td(num(s.terms[n]), "num"))); })));
  }

  function detections() {
    const s = cur();
    $("detections").replaceChildren(table([["Detection"], ["Answer"], ["CSJ rows given"], ["Truth: rows under it"], ["Probability by row"], ["Sets position"], ["Length (m)", "num"], ["Width (m)", "num"], ["Bearing (°)", "num"]], Object.entries(trace().detections).map(([id, d]) => {
      const matched = d.status === "matched", ok = view(s).truth.right[id];
      return el("tr", {}, td(id), td(matched ? (ok ? "right" : "wrong") : d.status, matched ? (ok ? "ok" : "no") : ""), td(num(d.rows)), td(Object.entries(view(s).truth.rows[id] || {}).map(([k, m]) => `${k} (${Math.round(m)} m)`).join(", ") || "none"), td(d.status === "no centerline" ? "not estimated: no centerline could be fitted" : likely(d), "wrap"), td(matched ? "yes" : "no"), td(num(d.length_m), "num"), td(num(d.width_m), "num"), td(num(d.bearing_deg), "num")); })));
  }

  function values() {
    const names = Object.keys(Object.values(D.noise)[0]), rows = [];
    const small = (v) => (v !== 0 && Math.abs(v) < 0.01 ? v.toExponential(1) : String(+v.toPrecision(3)));
    const what = { outcomes: ["seen whole", "clean stretch", "no clean detection"], junction_outcomes: ["seen whole", "seen in part", "not detected"] };
    for (const n of names) {
      const first = D.noise[NOISE[0]][n], states = typeof first === "object" ? Object.keys(first) : [null];
      for (const s of states) (what[n] || [null]).forEach((label, i) => rows.push(el("tr", {}, td([key(n), s, label].filter(Boolean).join(", ")), ...NOISE.map((k) => { const v = s ? D.noise[k][n][s] : D.noise[k][n]; return td(small(label ? v[i] : v), "num"); }))));
    }
    $("values").className = "scroll";
    $("values").replaceChildren(table([["Noise value"], ...NOISE.map((k) => [k, "num"])], rows));
  }

  function choose(id, options, value, f) {
    const box = $(id);
    box.replaceChildren(...options); box.value = value ?? ""; box.disabled = !options.length;
    box.onchange = () => f(box.value);
  }
  const option = (value, text) => el("option", { value }, text);
  function pickers() {
    const t = trace(), order = { detected: 0, "in pieces": 1, "not detected": 2 }, tracks = [...new Set(picked().map(([s]) => s.track))];
    choose("pick-slice", tracks.map((n) => el("optgroup", { label: `Track ${n}` }, ...picked().filter(([s]) => s.track === n).map(([s, i]) => option(i, `track ${n}, t = ${s.index} (error ${num(view(s).scores.updated.horizontal_m)} m)`)))), S.slice, (i) => open(+i));
    choose("pick-street", Object.keys(t.streets).sort((a, b) => streetName(a).localeCompare(streetName(b))).map((g) => option(g, `${streetName(g)} (${t.streets[g].street.rows.length} rows)`)), streetId(), pickStreet);
    choose("pick-row", Object.entries(t.rows).sort((a, b) => order[a[1].presence.status] - order[b[1].presence.status]).map(([id, r]) => option(id, `${id} ${r.segment.street || ""} (${r.presence.status})`)), S.row, pickRow);
    choose("pick-junction", Object.entries(t.junctions).sort((a, b) => order[a[1].presence_j.status] - order[b[1].presence_j.status]).map(([j, v]) => option(j, `${j}: ${crossing(j)} (${v.presence_j.status})`)), S.junction, pickJunction);
  }

  function slice() {
    const t = trace();
    // The same intersection has another number in another slice: find it again by the rows that meet there.
    if (S.junction == null || !t.junctions[S.junction] || S.at !== S.slice) S.junction = S.meeting ? (Object.keys(t.junctions).find((j) => meeting(j) === S.meeting) ?? null) : null;
    if (!t.rows[S.row]) S.row = Object.keys(t.rows).sort((a, b) => ("detected" === t.rows[b].presence.status) - ("detected" === t.rows[a].presence.status))[0] || null;
    if (S.junction == null && S.row) { const at = t.rows[S.row].segment.intersections; S.junction = String(at.find((j) => t.junctions[j].presence_j.status === "detected") ?? at[0] ?? Object.keys(t.junctions)[0] ?? ""); if (!S.junction) S.junction = null; }
    S.at = S.slice; S.meeting = S.junction == null ? null : meeting(S.junction);
    const s = cur(), q = view(s).scores.updated, order = picked().map(([, i]) => i), k = order.indexOf(S.slice);
    $("which").textContent = title(s);
    $("facts").textContent = `Error ${num(q.horizontal_m)} m, predicted ${num(view(s).scores.prediction.horizontal_m)} m. ${q.ids_given ? `CSJ rows right for ${q.ids_right} of ${q.ids_given} detections; solver claims ${pct(q.p_ca)}` : "No detection was clean enough to match, so the prediction was not corrected by a road"}. ${cur().facts}`;
    $("back").disabled = k <= 0; $("next").disabled = k < 0 || k === order.length - 1;
    $("back").onclick = () => open(order[k - 1]); $("next").onclick = () => open(order[k + 1]);
    pickers(); frame(); rowsTable(); chainView(); graph(); streets(); dag(); node(); influence(); sets(); detections();
    history.replaceState(null, "", `#t${s.track}s${s.index}`);
  }
  function overview() { tiles(); dots(); cdf(); flight(); allTable(); }
  function open(i) { S.slice = i; overview(); slice(); }

  $("mode").append(...MODES.map((m) => el("option", { value: m }, NAME[m] || m)));
  $("noise").append(...NOISE.map((m) => el("option", { value: m }, m)));
  values(); zoomControls();
  $("track").append(el("option", { value: "all" }, "All"), ...[...new Set(D.slices.map((s) => s.track))].map((t) => el("option", { value: t }, String(t))));
  for (const id of ["noise", "mode", "track", "measure"]) $(id).addEventListener("change", (e) => {
    S[id] = e.target.value;
    if (id === "track" && !picked().some(([, i]) => i === S.slice)) S.slice = picked()[0][1];
    overview(); slice();
  });
  const wanted = D.slices.findIndex((s) => `#t${s.track}s${s.index}` === location.hash);
  const worst = D.slices.reduce((b, s, i) => (view(s).scores.updated.horizontal_m > view(D.slices[b]).scores.updated.horizontal_m ? i : b), 0);
  open(wanted >= 0 ? wanted : worst);
})();
