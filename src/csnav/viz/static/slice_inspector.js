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
  const S = { noise: NOISE[0], mode: MODES[0], track: "all", measure: "horizontal_m", slice: 0, row: null, node: "presence",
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
  const key = (k) => k.replace(/_m$/, " (m)").replace(/_s$/, " (s)").replace(/_deg$/, " (°)").replace(/_per_m2$/, " per m²").replace(/_/g, " ");
  const isShare = (k) => /^(clear|partial|hidden|in_view|probability|count_right)|_probability|relative|missed/.test(k);
  const show = (k, v) => (/^(lat|lon)_deg$/.test(k) ? v.toFixed(6) : isShare(k) && typeof v === "number" ? (/relative/.test(k) ? (v > 0 ? "+" : "") + (100 * v).toFixed(1) + "%" : pct(v)) : num(v));
  const view = (s, run) => s.runs[run || `${S.noise}/${S.mode}`];
  const title = (s) => `Track ${s.track}, slice ${s.index}`;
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
    const list = picked(), W = 1240, H = 190, L = 44, R = 10, B = 34, T = 8, v = (s) => view(s).scores.updated[S.measure];
    const values = list.map(([s]) => v(s)), step = niceStep(Math.max(Math.max(...values, 0) - Math.min(...values, 0), 1e-3), 4);
    const lo = Math.floor(Math.min(...values, 0) / step) * step, hi = Math.max(Math.ceil(Math.max(...values, 0) / step) * step, lo + step);
    const x = (i) => L + ((i + 0.5) / list.length) * (W - L - R), y = (a) => T + ((hi - a) / (hi - lo)) * (H - B - T), g = [];
    for (let t = lo; t <= hi + step / 2; t += step) g.push(svg("line", { class: "grid", x1: L, x2: W - R, y1: y(t), y2: y(t) }), svg("text", { x: L - 6, y: y(t) + 4, "text-anchor": "end" }, String(+t.toFixed(6))));
    let from = 0;
    list.forEach(([s], i) => {
      const last = i === list.length - 1 || list[i + 1][0].track !== s.track;
      if (!last) return;
      g.push(svg("text", { x: (x(from) + x(i)) / 2, y: H - B + 18, "text-anchor": "middle" }, "track " + s.track));
      g.push(svg("path", { d: list.slice(from, i + 1).map(([t], k) => `${k ? "L" : "M"}${x(from + k)},${y(v(t))}`).join(""), fill: "none", stroke: "var(--line)", "stroke-width": 2 }));
      from = i + 1;
    });
    list.forEach(([s, i], k) => g.push(svg("circle", { class: "dot" + (i === S.slice ? " on" : ""), cx: x(k), cy: y(v(s)), r: 5, fill: allRight(s) ? "var(--s1)" : "var(--s2)", "aria-label": title(s), ...press(() => open(i)), ...tip(`${title(s)}\nerror ${num(v(s))} m`) })));
    g.push(svg("text", { x: W / 2, y: H - 4, "text-anchor": "middle" }, "slices in flight order; error in meters"));
    $("flight").setAttribute("viewBox", `0 0 ${W} ${H}`); $("flight").replaceChildren(...g);
  }

  function allTable() {
    const rows = picked().map(([s, i]) => { const p = view(s).scores.prediction, q = view(s).scores.updated;
      return el("tr", { class: "click" + (i === S.slice ? " on" : ""), ...press(() => open(i)) }, td(title(s)), td(num(p.horizontal_m), "num"), td(num(q.horizontal_m), "num"), td(num(q.along_m), "num"), td(num(q.cross_m), "num"), td(num(q.height_m), "num"), td(`${q.ids_right} of ${q.ids_given}`, "num"), td(q.ids_given ? pct(q.p_ca) : "none given", "num"), td(num(q.pieces), "num")); });
    $("all").className = "scroll";
    $("all").replaceChildren(table([["Slice"], ["Prediction error (m)", "num"], ["Error (m)", "num"], ["Along (m)", "num"], ["Cross (m)", "num"], ["Height (m)", "num"], ["Rows right", "num"], ["Claimed", "num"], ["Pieces", "num"]], rows));
  }

  const cur = () => D.slices[S.slice], trace = () => view(cur()).trace;
  // The slice before or after the open one in the same track, as a position in D.slices; -1 at the ends.
  const neighbor = (step) => { const i = S.slice + step; return D.slices[i] && D.slices[i].track === cur().track ? i : -1; };
  function detState(id) {
    const d = trace().detections[id];
    if (!d) return ["#fff", "junction"];
    if (d.status !== "matched") return ["var(--s3)", d.status];
    return view(cur()).truth.right[id] ? ["var(--s1)", "right CSJ rows"] : ["var(--s2)", "wrong CSJ rows"];
  }

  function frame() {
    const s = cur(), [w, h] = s.size, lw = w / 200, g = [svg("image", { href: s.image, width: w, height: h })];
    const path = (parts, color, dash, wide) => parts.map((p) => svg("path", { d: "M" + p.map((q) => q.join(",")).join("L"), fill: "none", stroke: color, "stroke-width": wide ? lw * 2.4 : lw, "stroke-dasharray": dash || null }));
    for (const [name, on, dash] of [["truth", S.layers.truth, null], ["prediction", S.layers.prediction, `${lw * 3} ${lw * 2}`], ["updated", S.layers.solver, null]]) {
      if (!on) continue;
      const color = name === "truth" ? "#fff" : name === "prediction" ? "#ffd84d" : "#8ec5ff";
      for (const [row, views] of Object.entries(view(s).lines)) g.push(...path(views[name] || [], color, dash, row === S.row));
    }
    if (S.layers.detections) for (const d of s.detections) {
      const [color, what] = detState(d.id);
      if (d.kind === "junction") { g.push(svg("circle", { cx: d.px[0][0], cy: d.px[0][1], r: d.r, fill: "none", stroke: "#fff", "stroke-width": lw })); continue; }
      if (d.px.length < 2) continue;
      const m = d.px[Math.floor(d.px.length / 2)], t = trace().detections[d.id], pick = () => { if (t.rows.length) { S.row = t.rows[0]; slice(); } };
      g.push(svg("path", { d: "M" + d.px.map((q) => q.join(",")).join("L"), fill: "none", stroke: color, "stroke-width": lw * 2.2, "stroke-linecap": "round", ...press(pick), ...tip(`Detection ${d.id}: ${what}\nCSJ rows ${num(t.rows)}\ntruth ${Object.keys(view(s).truth.rows[d.id] || {}).join(", ") || "none"}`) }));
      g.push(svg("text", { x: m[0], y: m[1], "font-size": w / 34, "text-anchor": "middle" }, String(d.id)));
    }
    $("frame").replaceChildren(svg("svg", { viewBox: `0 0 ${w} ${h}` }, ...g));
    legend("legend-frame", [["var(--s1)", "right CSJ rows", "key"], ["var(--s2)", "wrong CSJ rows", "key"], ["var(--s3)", "piece or false", "key"], ["#8ec5ff", "map from updated state", "key"], ["#ffd84d", "map from predicted state", "key"]]);
    const names = { detections: "Detections", solver: "Map, updated state", prediction: "Map, predicted state", truth: "Map, true state" };
    $("layers").replaceChildren(...Object.keys(names).map((k) => { const box = el("input", { type: "checkbox", onchange: () => { S.layers[k] = !S.layers[k]; frame(); } }); box.checked = S.layers[k]; return el("label", {}, box, " " + names[k]); }));
  }

  function rowsTable() {
    const t = trace(), order = { detected: 0, "in pieces": 1, "not detected": 2 };
    const rows = Object.entries(t.rows).sort((a, b) => order[a[1].presence.status] - order[b[1].presence.status] || b[1].occ_hat.in_view - a[1].occ_hat.in_view).map(([id, r]) =>
      el("tr", { class: "click" + (id === S.row ? " on" : ""), ...press(() => { S.row = id; slice(); }) }, td(id), td(r.segment.street || ""), td(r.presence.status), td(num([...r.presence.detections, ...r.presence.pieces])), td(pct(r.occ_hat.clear), "num"), td(pct(r.occ_hat.partial), "num"), td(pct(r.occ_hat.hidden), "num"), td(pct(r.occ_hat.in_view), "num"), td(cur().hidden[id] == null ? "" : pct(cur().hidden[id]), "num")));
    $("rows").replaceChildren(table([["CSJ row"], ["Street"], ["Object Presence"], ["Detections"], ["Clear", "num"], ["Partial", "num"], ["Hidden", "num"], ["In view", "num"], ["Truth: covered", "num"]], rows));
  }

  function nodeValues(id) {
    const t = trace(), spec = D.dag.nodes.find((n) => n.id === id), truth = view(cur()).truth, covered = cur().hidden[S.row], own = {};
    const known = spec.per_row ? (t.rows[S.row] || {})[id] || t.nodes[id] : t.nodes[id];
    if (id === "x") Object.assign(own, truth.x);
    if (id === "occ" && covered != null) own.surface_covered_probability = covered;
    if (id === "upd") { const e = view(cur()).scores.updated; Object.assign(own, { error_along_m: e.along_m, error_cross_m: e.cross_m, error_height_m: e.height_m }); }
    if (id === "pred") { const e = view(cur()).scores.prediction; Object.assign(own, { error_along_m: e.along_m, error_cross_m: e.cross_m, error_height_m: e.height_m }); }
    if (id === "prev" && known && neighbor(-1) >= 0) { const e = view(D.slices[neighbor(-1)]).scores.updated; Object.assign(own, { error_along_m: e.along_m, error_cross_m: e.cross_m, error_height_m: e.height_m }); }
    if (id === "presence") for (const d of (known && known.detections) || []) own[`detection ${d} covers`] = Object.keys(truth.rows[d] || {});
    return [known || {}, own];
  }
  const BRIEF = { prev: (k, o) => (o.error_along_m == null ? "from the slice before" : `error ${num(Math.hypot(o.error_along_m, o.error_cross_m))} m`), cause: (k) => `prior: clear ${pct(k.clear_prior)}`, noise_x: (k) => `±${num(k.sigma_lateral_m)} m (1σ)`, pred: (k) => `±${num(k.sigma_lateral_m)} m (1σ)`, upd: (k, o) => `error ${num(view(cur()).scores.updated.horizontal_m)} m`, x: (k, o) => `${num(Math.hypot(o.east_m, o.north_m))} m from predicted`,
    presence: (k) => k.status, occ_hat: (k) => { const m = ["clear", "partial", "hidden"].sort((a, b) => k[b] - k[a])[0]; return `${m} ${pct(k[m])}`; }, occ: (k, o) => `covered ${pct(o.surface_covered_probability)}`,
    segment: (k) => k.objectid, loc_hat: (k) => `off by ${num(k.off_centerline_after_update_m)} m`, center_hat: (k) => `off by ${num(k.off_center_after_update_m)} m`, hat_FoV: (k) => `${k.candidate_rows} rows`, Label: (k) => `${k.road_detections} roads, ${k.junction_detections} junctions`,
    loc: (k) => `${num(k.distance_from_predicted_m)} m away`, center: (k) => `${num(k.distance_from_predicted_m)} m away`, inter: (k) => `${k.junctions.length} in reach` };
  function brief(id) {
    const [known, own] = nodeValues(id);
    if (!Object.keys(known).length && !Object.keys(own).length) return "";
    if (BRIEF[id]) return BRIEF[id](known, own);
    const [k, v] = Object.entries(known)[0];
    return show(k, v) + (/_m$/.test(k) ? " m" : /_deg$/.test(k) ? "°" : "");
  }

  const CX = 178, CY = 58, BW = 150, BH = 40;
  function dag() {
    const at = Object.fromEntries(D.dag.nodes.map((n) => [n.id, [14 + n.x * CX, 12 + n.y * CY]])), g = [svg("defs", {}, ...[1, 2].map((k) => svg("marker", { id: "arrow" + k, viewBox: "0 0 8 8", refX: 8, refY: 4, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" }, svg("path", { d: "M0,0L8,4L0,8z", fill: `var(--s${k})` }))))];
    const edges = D.dag.edges.map(([a, b]) => [a, b, b === S.node ? 1 : a === S.node ? 2 : 0]).sort((p, q) => p[2] - q[2]);
    for (const [a, b, rank] of edges) {
      const [ax, ay] = at[a], [bx, by] = at[b], same = Math.abs(ax - bx) < 1, near = Math.abs(ay - by) < 2.2 * CY, right = ax + BW;
      const d = same && !near ? `M${right},${ay + BH / 2}C${right + 26},${ay + BH / 2} ${right + 26},${by + BH / 2} ${right},${by + BH / 2}` : same ? `M${ax + BW / 2},${ay + (by > ay ? BH : 0)}L${bx + BW / 2},${by + (by > ay ? 0 : BH)}` : `M${ax + BW},${ay + BH / 2}C${ax + BW + 45},${ay + BH / 2} ${bx - 45},${by + BH / 2} ${bx},${by + BH / 2}`;
      g.push(svg("path", { "marker-end": rank ? `url(#arrow${rank})` : null, class: "edge" + (rank === 1 ? " in" : rank === 2 ? " out" : ""), d }));
    }
    for (const n of D.dag.nodes) {
      const [x, y] = at[n.id], value = brief(n.id);
      g.push(svg("g", { class: `nodebox ${n.kind}${n.id === S.node ? " on" : ""}${n.per_row && !value && n.kind !== "noise" ? " off" : ""}`, "aria-label": n.label, ...press(() => { S.node = n.id; dag(); node(); }) },
        svg("rect", { x, y, width: BW, height: BH, rx: n.kind === "noise" ? 2 : n.kind === "computed" || n.kind === "state" ? 18 : 6 }),
        svg("text", { x: x + BW / 2, y: y + (value ? 16 : 24), "text-anchor": "middle" }, n.label), svg("text", { class: "v", x: x + BW / 2, y: y + 32, "text-anchor": "middle" }, value)));
    }
    $("dag").replaceChildren(svg("svg", { viewBox: `0 0 ${14 * 2 + 5 * CX + BW} ${12 * 2 + 10.8 * CY + BH}` }, ...g));
    const r = trace().rows[S.row];
    $("dagfor").textContent = r ? `for CSJ row ${S.row}${r.segment.street ? ", " + r.segment.street : ""}` : "";
    legend("legend-dag", [["var(--surface)", "world", "box"], ["var(--hidden)", "hidden, solved for", "box"], ["var(--noise)", "noise", "box"], ["var(--computed)", "computed", "box"], ["var(--state)", "state estimate", "box"], ["var(--s1)", "causes of the picked node", "key"], ["var(--s2)", "what it causes", "key"]]);
  }

  function node() {
    const n = D.dag.nodes.find((m) => m.id === S.node), [known, own] = nodeValues(S.node), label = (id) => D.dag.nodes.find((m) => m.id === id).label;
    const list = (o) => el("table", {}, el("tbody", {}, ...Object.entries(o).map(([k, v]) => el("tr", {}, td(key(k)), td(show(k, v), "num")))));
    const links = (ids) => (ids.length ? ids.map((id) => el("button", { type: "button", onclick: () => { S.node = id; dag(); node(); } }, label(id))) : ["none"]);
    const kids = [el("h4", {}, n.label), el("div", { class: "hint" }, n.mechanism)];
    const step = n.id === "prev" || n.id === "pred" ? -1 : n.id === "upd" ? 1 : 0, to = step ? neighbor(step) : -1;
    if (D.chained && to >= 0) kids.push(el("button", { type: "button", id: "chain", onclick: () => { S.node = step < 0 ? "upd" : "prev"; open(to); } }, step < 0 ? `Open slice ${D.slices[to].index}, where this state was computed` : `Open slice ${D.slices[to].index}, which starts from this state`));
    if (n.id === "prev" && !Object.keys(known).length) kids.push(el("div", {}, D.chained ? "The first slice starts on the trajectory, not from an earlier answer." : "Slices were solved separately, from the simulator's stored prediction."));
    if (Object.keys(known).length) kids.push(el("h5", {}, n.per_row && S.row ? `Value, CSJ row ${S.row}` : "Value"), list(known));
    if (Object.keys(own).length) kids.push(el("h5", {}, "Truth (simulator)"), list(own));
    if (!Object.keys(known).length && !Object.keys(own).length) kids.push(el("h5", {}, "Value"), n.per_row ? "Nothing for this row in this slice." : "Not observed.");
    kids.push(el("h5", {}, "Causes"), ...links(D.dag.edges.filter((e) => e[1] === n.id).map((e) => e[0])), el("h5", {}, "What it causes"), ...links(D.dag.edges.filter((e) => e[0] === n.id).map((e) => e[1])));
    $("node").replaceChildren(...kids);
  }

  function sets() {
    const h = trace().hypotheses, names = Object.keys(h[0].terms), first = h[0].roads, truth = view(cur()).truth.x;
    $("sets").replaceChildren(table([["Probability", "num"], ["Error (m)", "num"], ["What differs from the best set"], ...names.map((n) => [n, "num"])], h.map((s, i) => {
      const ids = [...new Set([...Object.keys(first), ...Object.keys(s.roads)])], differ = ids.filter((d) => String(first[d]) !== String(s.roads[d]));
      const what = i === 0 ? Object.entries(s.roads).map(([d, r]) => `${d} → ${r.join("+")}`).join("; ") || "nothing matched" : differ.map((d) => `${d} → ${s.roads[d] ? s.roads[d].join("+") : "piece"}`).join("; ") || "junctions only";
      return el("tr", { class: i ? "" : "on" }, td(pct(s.probability), "num"), td(num(Math.hypot(s.east_m - truth.east_m, s.north_m - truth.north_m)), "num"), td(what, "wrap"), ...names.map((n) => td(num(s.terms[n]), "num"))); })));
  }

  function detections() {
    const s = cur();
    $("detections").replaceChildren(table([["Detection"], ["Answer"], ["CSJ rows given"], ["Truth: rows under it"], ["Probability by row"], ["Clean"], ["Length (m)", "num"], ["Width (m)", "num"], ["Bearing (°)", "num"]], Object.entries(trace().detections).map(([id, d]) => {
      const matched = d.status === "matched", ok = view(s).truth.right[id];
      return el("tr", {}, td(id), td(matched ? (ok ? "right" : "wrong") : d.status, matched ? (ok ? "ok" : "no") : ""), td(num(d.rows)), td(Object.entries(view(s).truth.rows[id] || {}).map(([k, m]) => `${k} (${Math.round(m)} m)`).join(", ") || "none"), td(Object.entries(d.row_probability).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, p]) => `${k} ${pct(p)}`).join(", ") || "none"), td(d.clean ? "yes" : "no"), td(num(d.length_m), "num"), td(num(d.width_m), "num"), td(num(d.bearing_deg), "num")); })));
  }

  function values() {
    const names = Object.keys(Object.values(D.noise)[0]), rows = [];
    const small = (v) => (v !== 0 && Math.abs(v) < 0.01 ? v.toExponential(1) : String(+v.toPrecision(3)));
    const what = { outcomes: ["seen whole", "clean stretch", "no clean detection"] };
    for (const n of names) {
      const first = D.noise[NOISE[0]][n], states = typeof first === "object" ? Object.keys(first) : [null];
      for (const s of states) (what[n] || [null]).forEach((label, i) => rows.push(el("tr", {}, td([key(n), s, label].filter(Boolean).join(", ")), ...NOISE.map((k) => { const v = s ? D.noise[k][n][s] : D.noise[k][n]; return td(small(label ? v[i] : v), "num"); }))));
    }
    $("values").className = "scroll";
    $("values").replaceChildren(table([["Noise value"], ...NOISE.map((k) => [k, "num"])], rows));
  }

  function slice() {
    const t = trace();
    if (!t.rows[S.row]) S.row = Object.keys(t.rows).sort((a, b) => ("detected" === t.rows[b].presence.status) - ("detected" === t.rows[a].presence.status))[0] || null;
    const s = cur(), q = view(s).scores.updated, order = picked().map(([, i]) => i), k = order.indexOf(S.slice);
    $("which").textContent = title(s);
    $("facts").textContent = `Error ${num(q.horizontal_m)} m, predicted ${num(view(s).scores.prediction.horizontal_m)} m. ${q.ids_given ? `CSJ rows right for ${q.ids_right} of ${q.ids_given} detections; solver claims ${pct(q.p_ca)}` : "No detection was clean enough to match, so the prediction was not corrected by a road"}.`;
    $("back").disabled = k <= 0; $("next").disabled = k < 0 || k === order.length - 1;
    $("back").onclick = () => open(order[k - 1]); $("next").onclick = () => open(order[k + 1]);
    frame(); rowsTable(); dag(); node(); sets(); detections();
    history.replaceState(null, "", `#t${s.track}s${s.index}`);
  }
  function overview() { tiles(); dots(); cdf(); flight(); allTable(); }
  function open(i) { S.slice = i; overview(); slice(); }

  $("mode").append(...MODES.map((m) => el("option", { value: m }, NAME[m] || m)));
  $("noise").append(...NOISE.map((m) => el("option", { value: m }, m)));
  values();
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
