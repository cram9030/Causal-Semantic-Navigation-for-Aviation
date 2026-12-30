/*
 * Unit tests for the labeling page's editor and save queue, run under node.
 * Run: node tests/viz/test_occlusion_labeler.js (test_occlusion_labeler.py runs this under pytest.)
 */

var assert = require('assert');
var path = require('path');
var page = require(path.join(__dirname, '..', '..', 'src', 'csnav', 'viz', 'static', 'occlusion_labeler.js'));

var SQUARE = [[0, 0], [2, 0], [2, 2], [0, 2]];

function editor(overrides) {
  return page.csnavLabelEditor(Object.assign({
    status: 'started', polygons: [],
    rows: [{ id: '7', mismatch: 'ok', shift_m: 0, real_width_m: null, unsure: false, note: '' }],
    junctions: [{ id: '7+8', map_error: false, unsure: false, note: '' }]
  }, overrides));
}

function tick() {
  return new Promise(function (resolve) { setTimeout(resolve, 0); });
}

var tests = {
  'polygons can be drawn, moved, reshaped and deleted': function () {
    var e = editor();
    assert.ok(!e.addPolygon([[0, 0], [1, 1]]));
    assert.ok(e.addPolygon(SQUARE));
    e.movePolygon(0, 1, -1);
    assert.deepStrictEqual(e.polygons()[0], [[1, -1], [3, -1], [3, 1], [1, 1]]);
    e.moveVertex(0, 0, [0, -2]);
    e.insertVertex(0, 3, [0, 0]);
    assert.deepStrictEqual(e.polygons()[0], [[0, -2], [3, -1], [3, 1], [1, 1], [0, 0]]);
    e.deleteVertex(0, 1);
    e.deleteVertex(0, 1);
    assert.ok(!e.deleteVertex(0, 1), 'a triangle keeps its corners');
    assert.strictEqual(e.polygons()[0].length, 3);
    e.deletePolygon(0);
    assert.deepStrictEqual(e.polygons(), []);
    assert.ok(!e.deletePolygon(0));
  },
  'undo and redo step through every kind of change': function () {
    var e = editor();
    e.addPolygon(SQUARE);
    e.setRow('7', { mismatch: 'shifted' });
    e.setRow('7', { shift_m: -1.5 });
    e.setJunction('7+8', { unsure: true });
    var end = e.payload();
    var steps = 0;
    while (e.undo()) {
      steps += 1;
    }
    assert.strictEqual(steps, 4);
    assert.deepStrictEqual(e.payload(), editor().payload());
    while (e.redo()) {
      steps -= 1;
    }
    assert.strictEqual(steps, 0);
    assert.deepStrictEqual(e.payload(), end);
    e.undo();
    e.addPolygon(SQUARE);
    assert.ok(!e.canRedo(), 'a new change drops what was undone');
  },
  'only a shifted row keeps a shift, and no change is no step': function () {
    var e = editor();
    e.setRow('7', { mismatch: 'shifted', shift_m: 2 });
    e.setRow('7', { mismatch: 'not there' });
    assert.strictEqual(e.row('7').shift_m, 0);
    assert.ok(!e.setRow('7', { mismatch: 'not there' }));
  },
  'only a wrong width keeps a real width, and it can be moved too': function () {
    var e = editor();
    e.setRow('7', { mismatch: 'wrong width' });
    e.setRow('7', { real_width_m: 11, shift_m: 1 });
    assert.deepStrictEqual([e.row('7').real_width_m, e.row('7').shift_m], [11, 1]);
    e.setRow('7', { mismatch: 'shifted' });
    assert.deepStrictEqual([e.row('7').real_width_m, e.row('7').shift_m], [null, 1]);
  },
  'a finished window is locked until it is reopened': function () {
    var e = editor();
    e.addPolygon(SQUARE);
    e.finish();
    assert.ok(e.isDone() && !e.canUndo());
    assert.ok(!e.addPolygon(SQUARE) && !e.undo() && !e.setRow('7', { unsure: true }));
    e.reopen();
    assert.ok(e.addPolygon(SQUARE));
    assert.strictEqual(e.payload().status, 'started');
  },
  'saves go one at a time and end on the newest state': async function () {
    var sent = [], answers = [], heard = [];
    var queue = page.csnavSaveQueue(function (payload) {
      sent.push(payload);
      return new Promise(function (resolve) { answers.push(resolve); });
    }, function (state) { heard.push(state); });
    queue.push(1);
    queue.push(2);
    queue.push(3);
    assert.deepStrictEqual(sent, [1]);
    assert.ok(queue.pending());
    var idle = queue.idle();
    answers[0]('a');
    await tick();
    assert.deepStrictEqual(sent, [1, 3]);
    answers[1]('b');
    assert.strictEqual(await idle, true);
    assert.ok(!queue.pending());
    assert.deepStrictEqual(heard, ['saving', 'saving', 'saved']);
  },
  'a failed save stays pending and can be retried': async function () {
    var broken = true, sent = [], heard = [];
    var queue = page.csnavSaveQueue(function (payload) {
      sent.push(payload);
      return broken ? Promise.reject(new Error('down')) : Promise.resolve();
    }, function (state) { heard.push(state); });
    queue.push('x');
    assert.strictEqual(await queue.idle(), false);
    assert.ok(queue.pending());
    broken = false;
    queue.retry();
    assert.strictEqual(await queue.idle(), true);
    assert.deepStrictEqual(sent, ['x', 'x']);
    assert.deepStrictEqual(heard, ['saving', 'failed', 'saving', 'saved']);
  },
  'windows are filtered by vintage, status and width class': function () {
    var windows = [
      { vintage: 'a', status: 'done', classes: ['narrow'] }, { vintage: 'a', status: 'to do', classes: ['wide'] },
      { vintage: 'b', status: 'done', classes: ['narrow', 'wide'] }
    ];
    function count(filter) {
      return page.csnavFilterWindows(windows, filter).length;
    }
    assert.strictEqual(count({}), 3);
    assert.strictEqual(count({ vintage: 'a' }), 2);
    assert.strictEqual(count({ status: 'done', width_class: 'wide' }), 1);
  },
  'a vintage says how many windows are done and to go': function () {
    var open = { done: false }, closed = { done: true };
    assert.strictEqual(page.csnavVintageProgress(5, [20, 34], [open, closed, open]),
      '5 windows done, about 20 to 34 to go; 1 of 3 road groups finished');
    assert.strictEqual(page.csnavVintageProgress(1, [9, null], [open]),
      '1 window done, 9 or more to go; 0 of 1 road groups finished');
    assert.ok(/no more needed/.test(page.csnavVintageProgress(40, [0, 0], [closed])));
  },
  'a group says what is left': function () {
    function words(low, high, enough) {
      return page.csnavGroupStatus({ forecast: { low: low, high: high, available: 40, enough: enough, half_width_at_end: 0.134 } }, 0.1);
    }
    assert.ok(page.csnavGroupStatus({ done: true }, 0.1).indexOf('✓') === 0);
    assert.strictEqual(words(12, 20, 1), 'about 12 to 20 more windows');
    assert.strictEqual(words(12, null, 0.5), '12 or more windows to go, perhaps more than the 40 left');
    assert.ok(words(null, null, 0).indexOf('unlikely to reach ±10: labeling all 40 left gives about ±13') === 0);
  }
};

(async function () {
  var failures = 0;
  for (var name of Object.keys(tests)) {
    try {
      await tests[name]();
      console.log('ok   - ' + name);
    } catch (error) {
      failures += 1;
      console.log('FAIL - ' + name + '\n       ' + error.message);
    }
  }
  console.log(Object.keys(tests).length - failures + '/' + Object.keys(tests).length + ' passed');
  process.exit(failures === 0 ? 0 : 1);
})();
