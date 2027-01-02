// Opens the graph preview and compares graphs: node graph_preview_browser.js <page>. Exits 1 on any failure.
const assert = require("assert");
const { chromium } = require("playwright");
(async () => {
  const browser = await chromium.launch(), page = await browser.newPage(), errors = [];
  page.setDefaultTimeout(5000);
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("file://" + process.argv[2]);
  const graphs = JSON.parse(await page.textContent("#data")), count = (s) => page.locator(s).count();
  const pick = (id, name) => page.selectOption("#" + id, { label: name });
  await page.check("#noise");
  await page.check("#bookkeeping");
  // With everything shown, each graph has its own nodes and edges, and what it lacks is drawn as removed.
  for (const g of graphs) {
    await pick("graph", g.name);
    assert.equal(await count("#dag .nodebox:not(.gone)"), Object.keys(g.nodes).length, g.name);
    assert.equal(await count("#dag .edge:not(.gone)"), g.edges.filter(([a, b]) => a !== b).length, g.name);
    assert.equal(await count("#dag .nodebox.gone"), Object.keys(graphs[0].nodes).filter((n) => !g.nodes[n]).length, g.name);
  }
  await pick("graph", "no_street");
  assert.deepEqual(await page.locator(".edge.gone").evaluateAll((es) => es.map((e) => e.dataset.edge)), ["street_state row_state"]);
  assert((await page.innerText("#changes")).includes("Street state → CSJ ID state"));
  await pick("graph", "one_street");
  assert((await page.innerText("#changes")).includes("All CSJ IDs share one street"));
  // The other way around, what was removed is added.
  await pick("graph", "base");
  await pick("other", "no_street");
  assert.equal(await count(".edge.new"), 1);
  await page.locator('[data-node="row_state"]').click();
  assert((await page.innerText("#node")).includes("Occlusion noise"));
  await page.uncheck("#noise");
  await page.uncheck("#bookkeeping");
  assert.equal(await count(".nodebox.noise, .nodebox.book"), 0);
  assert.deepEqual(errors, []);
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
