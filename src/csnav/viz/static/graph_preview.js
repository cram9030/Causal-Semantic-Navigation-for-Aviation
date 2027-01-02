"use strict";
(() => {
  const G = JSON.parse(document.getElementById("data").textContent), $ = (id) => document.getElementById(id);
  const S = { graph: Math.min(1, G.length - 1), other: 0, node: null };
  const make = (ns) => (tag, attrs, ...kids) => {
    const n = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) k.startsWith("on") ? n.addEventListener(k.slice(2), v) : v != null && n.setAttribute(k, v);
    n.append(...kids);
    return n;
  };
  const el = make(null), svg = make("http://www.w3.org/2000/svg");
  // "row" and "disc" are the code's words for a CSJ ID and an intersection.
  const words = (id) => id.replace(/_/g, " ").replace(/^row\b/, "CSJ ID").replace(/^disc\b/, "intersection").replace(/^./, (c) => c.toUpperCase());
  const key = (e) => e.join(" "), about = (id) => (G[S.graph].nodes[id] || G[S.other].nodes[id] || {}).about || "";
  const group = (id) => (G.find((g) => g.nodes[id]).nodes[id].group || "");
  const look = (id) => (/_noise$/.test(id) ? "noise" : /^Bookkeeping/.test(group(id)) ? "book" : /^Evidence/.test(group(id)) ? "evidence" : /^The world/.test(group(id)) ? "hidden" : "seen");
  const shown = (id) => (look(id) !== "noise" || $("noise").checked) && (look(id) !== "book" || $("bookkeeping").checked);

  // Places come from all graphs together, so that a node stays put when another graph is picked.
  function places() {
    const nodes = [...new Set(G.flatMap((g) => Object.keys(g.nodes)))].filter(shown);
    const edges = [...new Map(G.flatMap((g) => g.edges).map((e) => [key(e), e])).values()].filter(([a, b]) => a !== b && nodes.includes(a) && nodes.includes(b));
    const col = Object.fromEntries(nodes.map((n) => [n, 0]));
    for (let i = 0; i < nodes.length; i++) for (const [a, b] of edges) col[b] = Math.min(nodes.length, Math.max(col[b], col[a] + 1));
    for (const n of nodes) { const to = edges.filter((e) => e[0] === n).map((e) => col[e[1]]); if (to.length && !edges.some((e) => e[1] === n)) col[n] = Math.min(...to) - 1; }
    // An edge over several columns gets a lane of its own in each column between, so that it passes no box. Edges of one cause share it.
    const columns = [], links = new Set(), routes = {}, lane = (n) => n.includes("@");
    const put = (n, c) => { columns[c] ||= []; if (!columns[c].includes(n)) columns[c].push(n); };
    for (const n of nodes) put(n, col[n]);
    for (const e of edges) {
      const route = [e[0]];
      for (let c = col[e[0]] + 1; c < col[e[1]]; c++) { route.push(`${e[0]}@${c}`); put(`${e[0]}@${c}`, c); }
      route.push(e[1]);
      routes[key(e)] = route;
      route.slice(1).forEach((n, k) => links.add(`${route[k]} ${n}`));
    }
    const near = {};
    for (const l of links) { const [a, b] = l.split(" "); (near[a] ||= []).push(b); (near[b] ||= []).push(a); }
    const size = (n) => (lane(n) ? 0.4 : 1), height = (c) => c.reduce((s, n) => s + size(n), 0), tallest = Math.max(...columns.map(height)), y = {};
    const settle = (c) => { let top = (tallest - height(c)) / 2; for (const n of c) { y[n] = top + size(n) / 2; top += size(n); } };
    columns.forEach(settle);
    for (let pass = 0; pass < 24; pass++) for (const c of pass % 2 ? [...columns].reverse() : columns) {
      const want = Object.fromEntries(c.map((n) => [n, near[n] ? near[n].reduce((s, m) => s + y[m], 0) / near[n].length : y[n]]));
      settle(c.sort((p, q) => want[p] - want[q]));
    }
    const at = Object.fromEntries(columns.flatMap((c, k) => c.map((n) => [n, [20 + k * 230, 20 + (y[n] - 0.5) * 62]])));
    return { at, routes, lane, wide: columns.length, tall: tallest };
  }

  function difference() {
    const a = G[S.graph], b = G[S.other], ea = new Set(a.edges.map(key)), eb = new Set(b.edges.map(key));
    return {
      goneNodes: Object.keys(b.nodes).filter((n) => !a.nodes[n]), newNodes: Object.keys(a.nodes).filter((n) => !b.nodes[n]),
      goneEdges: b.edges.filter((e) => !ea.has(key(e))), newEdges: a.edges.filter((e) => !eb.has(key(e))),
      street: a.one_street !== b.one_street, sigma: Object.keys(a.map_sigma_m).filter((k) => a.nodes[k] && b.nodes[k] && a.map_sigma_m[k] !== b.map_sigma_m[k]),
    };
  }

  const BW = 160, BH = 36;
  function draw() {
    const a = G[S.graph], d = difference(), { at, routes, lane, wide, tall } = places(), g = [];
    const marker = (id, color) => svg("marker", { id, viewBox: "0 0 8 8", refX: 8, refY: 4, markerWidth: 7, markerHeight: 7, markerUnits: "userSpaceOnUse", orient: "auto" }, svg("path", { d: "M0,0L8,4L0,8z", fill: color }));
    g.push(svg("defs", {}, marker("m", "var(--ink2)"), marker("min", "var(--s1)"), marker("mout", "var(--s2)"), marker("mgone", "var(--bad)"), marker("mnew", "var(--good)")));
    const fresh = new Set(d.newEdges.map(key)), lost = new Set(d.goneEdges.map(key));
    const order = (e) => (lost.has(key(e)) || fresh.has(key(e)) ? 2 : e.includes(S.node) ? 1 : 0);
    for (const e of [...a.edges, ...d.goneEdges].filter(([p, q]) => p !== q && at[p] && at[q]).sort((p, q) => order(p) - order(q))) {
      const state = lost.has(key(e)) ? "gone" : fresh.has(key(e)) ? "new" : "", side = e[1] === S.node ? "in" : e[0] === S.node ? "out" : "";
      const line = routes[key(e)].map((n) => at[n]).map(([x, y], k, all) => {
        if (!k) return `M${x + BW},${y + BH / 2}`;
        const from = all[k - 1][0] + BW, mid = (from + x) / 2, last = k === all.length - 1;
        return `C${mid},${all[k - 1][1] + BH / 2} ${mid},${y + BH / 2} ${x},${y + BH / 2}${last ? "" : `H${x + BW}`}`;
      }).join("");
      g.push(svg("path", { class: `edge ${state || side}${S.node && !side ? " dim" : ""}`, "data-edge": key(e), "marker-end": `url(#m${state || side})`, d: line }));
    }
    for (const [n, [x, y]] of Object.entries(at)) {
      if (lane(n)) continue;
      const gone = !a.nodes[n];
      if (gone && !d.goneNodes.includes(n)) continue;
      const state = gone ? " gone" : d.newNodes.includes(n) ? " new" : (n === "street_state" && d.street) || d.sigma.includes(n) ? " changed" : "";
      const pick = () => { S.node = S.node === n ? null : n; draw(); };
      g.push(svg("g", { class: `nodebox ${look(n)}${state}${n === S.node ? " on" : ""}`, "data-node": n, tabindex: 0, role: "button", "aria-label": words(n), onclick: pick,
        onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); document.querySelector(`[data-node="${n}"]`).focus(); } },
        onmousemove: (e) => { const t = $("tip"); t.textContent = `${words(n)}\n${about(n)}`; t.hidden = false; t.style.left = Math.min(e.clientX + 14, innerWidth - 290) + "px"; t.style.top = e.clientY + 14 + "px"; }, onmouseleave: () => { $("tip").hidden = true; } },
      svg("rect", { x, y, width: BW, height: BH, rx: 6 }), svg("text", { x: x + BW / 2, y: y + BH / 2 + 4, "text-anchor": "middle" }, words(n) + (n === "street_state" && a.one_street ? " (one for all)" : ""))));
    }
    const W = 40 + (wide - 1) * 230 + BW, H = 40 + (tall - 1) * 62 + BH;
    $("dag").replaceChildren(svg("svg", { viewBox: `0 0 ${W} ${H}`, style: `min-width:${Math.round(0.85 * W)}px`, role: "group", "aria-label": `Graph ${a.name}` }, ...g));
    $("about").textContent = `${a.name}: ${a.about}`;
    $("refused").hidden = !a.refused;
    $("refused").textContent = a.refused ? `The solver refuses this graph: ${a.refused}` : "";
    side(d);
  }

  const list = (head, items) => (items.length ? [el("h5", {}, head), el("ul", {}, ...items.map((t) => el("li", {}, t)))] : []);
  function side(d) {
    const a = G[S.graph], b = G[S.other], arrow = ([p, q]) => `${words(p)} → ${words(q)}`;
    const extra = [...(d.street ? [a.one_street ? "All CSJ IDs share one street" : "Each CSJ ID is on its own street"] : []), ...d.sigma.map((k) => `${words(k)}: ${a.map_sigma_m[k]} m instead of ${b.map_sigma_m[k]} m`)];
    const lists = [...list("Nodes removed", d.goneNodes.map(words)), ...list("Edges removed", d.goneEdges.map(arrow)), ...list("Nodes added", d.newNodes.map(words)), ...list("Edges added", d.newEdges.map(arrow)), ...list("Also changed", extra)];
    $("changes").replaceChildren(el("h4", {}, a === b ? a.name : `${a.name} compared with ${b.name}`), el("p", {}, `${Object.keys(a.nodes).length} kinds of node, ${a.edges.length} kinds of edge`), ...(lists.length ? lists : a === b ? [] : [el("p", {}, "No difference")]));
    const n = S.node;
    if (!n || !(a.nodes[n] || b.nodes[n])) return $("node").replaceChildren(el("p", { class: "hint" }, "Click a node to see its causes and effects."));
    const from = a.nodes[n] ? a : b, self = from.edges.some(([p, q]) => p === n && q === n);
    $("node").replaceChildren(el("h4", {}, words(n)), el("p", { class: "hint" }, `${n} in the file`), el("p", {}, about(n)), ...(from === b ? [el("p", {}, `Not in ${a.name}. Shown as in ${b.name}:`)] : []),
      ...list("Causes", from.edges.filter((e) => e[1] === n && e[0] !== n).map((e) => words(e[0]))), ...list("Effects", from.edges.filter((e) => e[0] === n && e[1] !== n).map((e) => words(e[1]))),
      ...(self ? [el("p", {}, "Each copy also follows on from the one before it.")] : []), ...(from.map_sigma_m[n] ? [el("p", {}, `Standard deviation ${from.map_sigma_m[n]} m`)] : []));
  }

  for (const id of ["graph", "other"]) {
    $(id).append(...G.map((g, i) => el("option", { value: i }, g.name)));
    $(id).value = S[id];
    $(id).addEventListener("change", () => { S[id] = +$(id).value; draw(); });
  }
  for (const id of ["noise", "bookkeeping"]) $(id).addEventListener("change", draw);
  const swatch = (label, style, cls) => { const i = el("i", { class: cls }); i.style.background = style; return el("span", {}, i, label); };
  $("legend").append(swatch("the world", "var(--hidden)", "box"), swatch("what is seen, and of which landmark", "var(--state)", "box"), swatch("evidence", "var(--computed)", "box"), swatch("noise input", "var(--noise)", "box"),
    swatch("removed", "var(--bad)", "key dash"), swatch("added or changed", "var(--good)", "key"), swatch("causes of the picked node", "var(--s1)", "key"), swatch("its effects", "var(--s2)", "key"));
  draw();
})();
