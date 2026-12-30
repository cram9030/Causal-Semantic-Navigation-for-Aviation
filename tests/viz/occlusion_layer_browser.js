/*
 * Opens a feature map from disk with and without the occlusion layer file beside it.
 * Usage: node occlusion_layer_browser.js <feature_map.html> <leaflet dist directory or ""> <screenshot or "">
 */

var assert = require('assert');
var fs = require('fs');
var path = require('path');
var chromium = require('playwright').chromium;

(async function () {
  var file = process.argv[2], leaflet = process.argv[3], shot = process.argv[4];
  var layer = path.join(path.dirname(file), 'occlusion_layer.js');
  var browser = await chromium.launch();
  var page = await browser.newPage({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2 });
  var errors = [];
  page.on('pageerror', function (error) { errors.push(error.message); });
  if (leaflet) {
    await page.route(/^https:/, function (route) {
      var local = path.join(leaflet, path.basename(new URL(route.request().url()).pathname));
      return fs.existsSync(local) ? route.fulfill({ path: local }) : route.abort();
    });
  }

  await page.goto('file://' + file);
  var states = page.locator('label:has-text("occlusion states") input');
  await states.waitFor();
  assert.match(await page.locator('label:has-text("occlusion states")').innerText(), /v2026 .*\(1 windows\)/);
  var before = await page.locator('path.leaflet-interactive').count();
  await states.check();
  await page.locator('label:has-text("occlusion polygons") input').check();
  assert.ok(await page.locator('path.leaflet-interactive').count() > before + 10);
  if (shot) {
    await page.screenshot({ path: shot });
  }

  fs.renameSync(layer, layer + '.away');
  await page.goto('file://' + file);
  await page.waitForSelector('.leaflet-control-layers');
  await page.waitForTimeout(300);
  assert.strictEqual(await states.count(), 0);
  fs.renameSync(layer + '.away', layer);

  assert.deepStrictEqual(errors, []);
  await browser.close();
  console.log('passed');
})().catch(function (error) {
  console.error(error);
  process.exit(1);
});
