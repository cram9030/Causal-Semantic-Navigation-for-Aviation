/*
 * Drives the labeling page in a real browser: open the next window, draw, shift a road, finish, reopen.
 * tests/viz/test_occlusion_labeler.py starts the server and checks what was saved.
 *
 * Usage: node occlusion_labeler_browser.js <url> <leaflet dist directory or ""> <screenshot directory or "">
 */

var assert = require('assert');
var fs = require('fs');
var path = require('path');
var chromium = require('playwright').chromium;

(async function () {
  var url = process.argv[2], leaflet = process.argv[3], shots = process.argv[4];
  var browser = await chromium.launch();
  var page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  var errors = [];
  page.on('pageerror', function (error) { errors.push(error.message); });
  page.on('dialog', function (dialog) { dialog.accept(); });
  await page.route(/^https:/, function (route) {
    var file = leaflet && path.join(leaflet, path.basename(new URL(route.request().url()).pathname));
    if (/leaflet@|bootstrap@/.test(route.request().url()) && file && fs.existsSync(file)) {
      return route.fulfill({ path: file });
    }
    var tile = /\/tile\/(\d+)\/(\d+)\/(\d+)/.exec(route.request().url());
    var image = tile && shots && path.join(shots, 'basemap', tile.slice(1).join('_') + '.jpg');
    if (image && fs.existsSync(image) && /DPW/.test(route.request().url())) {
      return route.fulfill({ path: image });
    }
    return /leaflet@/.test(route.request().url()) ? route.continue() : route.abort();
  });
  async function shot(name) {
    if (shots) {
      await page.waitForTimeout(300);
      await page.screenshot({ path: path.join(shots, name + '.png') });
    }
  }
  function saved() {
    return page.waitForSelector('#ol-saving:text("All changes saved.")');
  }
  function share(id) {
    return page.locator('[data-item="' + id + '"] .ol-share').first().innerText();
  }

  await page.goto(url);
  await page.waitForSelector('#ol-open-next');
  await page.waitForSelector('.ol-next');
  assert.strictEqual(await page.locator('.ol-group').count(), 8, 'six groups and two of intersections');
  await shot('map_before');

  await page.click('#ol-open-next');
  await page.waitForFunction(function () {
    var image = document.querySelector('.leaflet-ol-image-pane img');
    return image && image.complete && image.naturalWidth > 2000;
  });
  assert.strictEqual(await page.locator('.ol-vintage').innerText(), 'v2026');

  assert.match(await page.locator('.ol-progress').innerText(), /v2026: 0 windows done/);

  // The window on screen: fractions of it, from its top left corner.
  var box = await page.locator('.leaflet-ol-image-pane img').boundingBox();
  async function at(x, y, act) {
    await page.mouse.move(box.x + x * box.width, box.y + y * box.height);
    if (act !== 'move') {
      await page.mouse[act || 'click'](...(act ? [] : [box.x + x * box.width, box.y + y * box.height]));
    }
  }
  async function outline(points) {
    for (var point of points) {
      await at(point[0], point[1]);
    }
  }

  // Everything west of a line, closed by Enter; the whole window, closed by a double click, then undone.
  await page.keyboard.press('d');
  await outline([[0.02, 0.02], [0.5, 0.02], [0.5, 0.98], [0.02, 0.98]]);
  await page.keyboard.press('Enter');
  await saved();
  assert.match(await share('35357'), /hidden$/);
  await outline([[0.01, 0.01], [0.99, 0.01], [0.99, 0.99]]);
  await page.mouse.dblclick(box.x + 0.01 * box.width, box.y + 0.99 * box.height);
  await page.waitForFunction(function () { return document.querySelectorAll('.leaflet-ol-polygons-pane path').length >= 2; });
  await saved();
  assert.match(await share('35507'), /hidden$/);
  await page.keyboard.press('Control+z');
  await saved();
  assert.match(await share('35507'), /clear$/);
  await page.keyboard.press('Escape');

  // Select the polygon, drag its right-hand corners west, then drag it as a whole.
  await at(0.25, 0.3);
  assert.strictEqual(await page.locator('.ol-vertex').count(), 4);
  await at(0.5, 0.02, 'down');
  await at(0.3, 0.05, 'move');
  await page.mouse.up();
  await saved();
  await at(0.1, 0.5, 'down');
  await at(0.12, 0.52, 'move');
  await page.mouse.up();
  await saved();
  await page.keyboard.press('Escape');

  // Shift a road by its handle, and annotate it.
  await page.waitForSelector('.ol-groups');
  await page.selectOption('#ol-mismatch-29343', 'shifted');
  await page.waitForSelector('.ol-shift');
  var grip = await page.locator('.ol-shift').boundingBox();
  await page.mouse.move(grip.x + grip.width / 2, grip.y + grip.height / 2);
  await page.mouse.down();
  await page.mouse.move(grip.x + grip.width / 2 - 8, grip.y - 12, { steps: 4 });
  await page.mouse.up();
  await saved();
  assert.ok(Number(await page.inputValue('#ol-shift')) > 0, 'dragged to the left of its direction');
  await page.fill('#ol-note', 'd n w: typing is not a shortcut');
  await page.check('#ol-unsure');
  await saved();

  // Map errors: from the card without opening it, and by key on the road picked on the map.
  await page.selectOption('#ol-mismatch-35621', 'wrong width');
  await saved();
  assert.match(await share('35621'), /left out/);
  await page.fill('#ol-width', '500');
  await page.press('#ol-width', 'Tab');
  assert.ok(await page.locator('text=must be between 1 and 100 m').isVisible());
  await page.fill('#ol-width', '26');
  await page.press('#ol-width', 'Tab');
  await page.waitForFunction(function () {
    return !/left out/.test(document.querySelector('[data-item="35621"] .ol-share').innerText);
  });
  await saved();
  await shot('real_width');
  await page.click('[data-item="35645"] .ol-itemhead');
  await page.locator('[data-item="35645"] .ol-itemhead').blur();
  await page.keyboard.press('e');
  await saved();
  assert.strictEqual(await page.inputValue('#ol-mismatch-35645'), 'wrong shape');
  await page.keyboard.press('e');
  await saved();
  assert.strictEqual(await page.inputValue('#ol-mismatch-35645'), 'ok');
  await page.click('[data-item="35645"] .ol-itemhead');
  await shot('labeling');

  // Hide and show the roads and the imagery.
  await page.evaluate(function () { document.activeElement.blur(); });
  await page.keyboard.press('i');
  assert.ok(await page.locator('text=Showing the 2025 basemap').isVisible());
  await page.keyboard.press('i');
  await page.keyboard.press('r');
  assert.strictEqual(await page.locator('.leaflet-ol-roads-pane path').count(), 1, 'only the frame');
  await page.keyboard.press('r');

  // Done: locked, and the progress panel counts it.
  await page.keyboard.press('w');
  await page.waitForSelector('#ol-reopen');
  await saved();
  assert.ok(await page.locator('#ol-draw').isDisabled());
  await page.waitForSelector('.ol-progress:has-text("v2026: 1 window done")');
  await page.click('#ol-back');
  await page.waitForSelector('[data-group="v2026 medium"] td');
  assert.match(await page.locator('[data-group="v2026 medium"]').innerText(), /in 1 window/);
  assert.strictEqual(await page.locator('[data-group="v2026 narrow"]').innerText().then(function (t) { return /1 unsure/.test(t); }), true);
  assert.match(await page.locator('[data-group="v2026 wide"]').innerText(), /1 road in 1 window/);
  await shot('map_after');

  // The other vintage is next; its imagery is not on disk, and nothing was downloaded unasked.
  await page.click('#ol-open-next');
  await page.waitForSelector('#ol-download-one');
  assert.strictEqual(await page.locator('.ol-vintage').innerText(), 'v2016');
  assert.ok(await page.locator('#ol-done').isDisabled());
  await page.click('#ol-back');
  await page.waitForSelector('#ol-open-next');

  assert.deepStrictEqual(errors, []);
  await browser.close();
  console.log('passed');
})().catch(function (error) {
  console.error(error);
  process.exit(1);
});
