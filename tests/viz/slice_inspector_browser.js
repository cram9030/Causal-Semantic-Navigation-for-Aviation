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
  const at = (s) => `Track ${s.track}, slice ${s.index}`, open = (s) => page.locator(`#flight [aria-label="${at(s)}"]`).click();
  const node = (label) => page.locator(`#dag [aria-label="${label}"]`).click();
  await open(second);
  assert.equal(await page.locator("#dag .nodebox").count(), data.dag.nodes.length);
  await node("Updated State, slice t-1");
  const came = data.slices[1].runs[data.runs[0]].trace.nodes.prev;
  assert((await page.innerText("#node")).includes(came.lat_deg.toFixed(6)));
  await page.click("#chain"); // back to the slice that computed it
  assert.equal(await page.textContent("#which"), at(first));
  assert((await page.innerText("#node")).startsWith("Updated State, slice t"));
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
