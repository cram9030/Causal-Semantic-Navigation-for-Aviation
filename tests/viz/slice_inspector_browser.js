// Opens the slice inspector and follows the chain: node slice_inspector_browser.js <page>. Exits 1 on any failure.
const assert = require("assert");
const { chromium } = require("playwright");
(async () => {
  const browser = await chromium.launch(), page = await browser.newPage(), errors = [];
  page.setDefaultTimeout(10000);
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
  await page.goto("file://" + process.argv[2]);
  const data = JSON.parse(await page.textContent("#data")), [first, second] = data.slices;
  const at = (s) => `Track ${s.track}, slice t = ${s.index}`, open = (s) => page.locator(`#flight [aria-label="${at(s)}"]`).click();
  await open(second);
  assert.equal(await page.locator("#dag .nodebox").count(), data.dag.nodes.length);
  // Symbols carry the slice's own numbers, and the slices around it are shown.
  assert.equal(await page.locator('#dag [data-node="pred"] text.sym').textContent(), `x̂${second.index}|${first.index}`);
  assert.equal(await page.locator('#dag [data-node="prev"] text.sym').textContent(), `x̂${first.index}|${first.index}`);
  const track = data.slices.filter((s, i) => s.track === second.track && Math.abs(i - 1) <= 2);
  assert.equal(await page.locator("#chainview .card").count(), track.length);
  await page.locator(`#chainview [aria-label="chain ${at(first)}"]`).click();
  assert.equal(await page.textContent("#which"), at(first));
  await open(second);
  const click = (id) => page.locator(`#dag [data-node="${id}"]`).click(), panel = () => page.innerText("#node");
  // Every noise node that is used shows its table; so do hidden and state nodes.
  for (const id of ["noise_O", "noise_L", "noise_loc", "noise_FoC", "noise_bearing", "noise_center", "noise_legs", "noise_x", "occ", "occ_j", "pred", "upd"]) {
    await click(id);
    assert((await page.locator("#node .cap").count()) >= 1, id);
  }
  // A row and the rows it meets at an intersection are reachable from each other.
  const trace = second.runs[data.runs[0]].trace, [j, meeting] = Object.entries(trace.junctions).find(([, v]) => v.inter.rows.filter((r) => trace.rows[r]).length > 1);
  await page.locator(`#graph [aria-label="graph intersection ${j}"]`).click();
  await click("presence_j");
  const other = meeting.inter.rows.filter((r) => trace.rows[r])[1];
  await page.locator("#node tr.click", { hasText: other }).first().click();
  assert((await page.textContent("#dagfor")).includes(`k = ${other}`));
  assert.equal(await page.locator("#influence tbody tr").count(), Object.keys(trace.influence.detections).length);
  // The lists open any slice, street, row and intersection; an intersection stays open from slice to slice.
  const traceOf = (s) => s.runs[data.runs[0]].trace, rowsAt = (t, n) => t.junctions[n].inter.rows.join("+"), first_ = traceOf(first);
  const [k1, k2] = Object.keys(first_.junctions).map((n) => [n, Object.keys(trace.junctions).find((m) => rowsAt(trace, m) === rowsAt(first_, n))]).find(([, m]) => m) || [];
  assert(k2, "no intersection is in both slices");
  await page.selectOption("#pick-slice", "0");
  assert.equal(await page.textContent("#which"), at(first));
  await page.selectOption("#pick-junction", k1);
  assert((await page.textContent("#dagfor")).includes(`intersection j = ${k1} (`));
  await page.selectOption("#pick-slice", "1");
  assert.equal(await page.inputValue("#pick-junction"), k2);
  for (const [id, values] of [["#pick-junction", Object.keys(trace.junctions)], ["#pick-row", Object.keys(trace.rows)], ["#pick-street", Object.keys(trace.streets)]]) {
    assert.deepEqual((await page.locator(`${id} option`).evaluateAll((o) => o.map((e) => e.value))).sort(), [...values].sort());
    for (const value of values.slice(0, 3)) { await page.selectOption(id, value); assert.equal(await page.inputValue(id), value); }
  }
  // Every row not detected is listed with what its street adds, and a street's node lists its rows.
  const missed = Object.values(trace.rows).filter((r) => r.presence.status !== "detected" && r.occ_hat.in_view >= 0.5).length;
  assert.equal(await page.locator("#streets tbody tr").count(), missed);
  const [street, { street: { rows: blocks } }] = Object.entries(trace.streets).sort((a, b) => b[1].street.rows.length - a[1].street.rows.length)[0];
  await page.selectOption("#pick-street", street);
  await click("street_hat");
  for (const row of blocks) assert((await panel()).includes(row));
  await click("prev");
  const came = data.slices[1].runs[data.runs[0]].trace.nodes.prev;
  assert((await page.innerText("#node")).includes(came.lat_deg.toFixed(6)));
  await page.click("#chain"); // back to the slice that computed it
  assert.equal(await page.textContent("#which"), at(first));
  assert((await page.innerText("#node")).replace(/\s/g, "").startsWith(`x̂${first.index}|${first.index}UpdatedState`));
  await page.click("#chain"); // and forward again
  assert.equal(await page.textContent("#which"), at(second));
  const claimed = async () => page.textContent("#facts"), before = await claimed();
  await page.selectOption("#noise", "measured");
  const error = data.slices[1].runs["measured/joint"].scores.updated.horizontal_m;
  assert(before !== (await claimed()) || error === second.runs[data.runs[0]].scores.updated.horizontal_m);
  await page.locator("summary", { hasText: "Noise values" }).click();
  assert.deepEqual(await page.locator("#values th").allTextContents(), ["Noise value", ...Object.keys(data.noise)]);
  assert.deepEqual(errors, []);
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
