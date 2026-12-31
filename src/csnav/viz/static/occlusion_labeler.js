/*
 * Occlusion labeling page: a map of the labeling windows, and a view to draw
 * polygons on one window's own imagery.
 *
 * The first half (editor state, save queue) makes no DOM or Leaflet calls and
 * is tested under node: tests/viz/test_occlusion_labeler.js. All geometry the
 * page shows, and every covered share, comes from the server
 * (csnav.occlusion_labels.server). Rings are [lon, lat] in WGS84 degrees.
 */

/** What a person has decided about one window, with undo. `win` is the server's description of it. */
function csnavLabelEditor(win) {
  function copy(value) {
    return JSON.parse(JSON.stringify(value));
  }

  var current = { polygons: copy(win.polygons), rows: {}, junctions: {}, status: win.status };
  var past = [];
  var future = [];
  win.rows.forEach(function (row) {
    current.rows[row.id] = { mismatch: row.mismatch, shift_m: row.shift_m, real_width_m: row.real_width_m,
                             unsure: row.unsure, note: row.note };
  });
  win.junctions.forEach(function (junction) {
    current.junctions[junction.id] = { map_error: junction.map_error, unsure: junction.unsure, note: junction.note };
  });

  /** Apply `change` to a copy; a finished window refuses changes until it is reopened. */
  function edit(change) {
    if (current.status === 'done') {
      return false;
    }
    var next = copy(current);
    if (change(next) === false || JSON.stringify(next) === JSON.stringify(current)) {
      return false;
    }
    past.push(current);
    future = [];
    current = next;
    return true;
  }

  function step(from, to) {
    if (current.status === 'done' || !from.length) {
      return false;
    }
    to.push(current);
    current = from.pop();
    return true;
  }

  return {
    polygons: function () {
      return current.polygons;
    },
    row: function (id) {
      return current.rows[id];
    },
    junction: function (id) {
      return current.junctions[id];
    },
    isDone: function () {
      return current.status === 'done';
    },
    /** Everything the server stores, as a copy. */
    payload: function () {
      return copy(current);
    },
    addPolygon: function (ring) {
      return ring.length >= 3 && edit(function (e) { e.polygons.push(copy(ring)); });
    },
    deletePolygon: function (index) {
      return edit(function (e) { return e.polygons.splice(index, 1).length > 0; });
    },
    movePolygon: function (index, dLon, dLat) {
      return edit(function (e) {
        e.polygons[index] = e.polygons[index].map(function (p) { return [p[0] + dLon, p[1] + dLat]; });
      });
    },
    moveVertex: function (index, vertex, point) {
      return edit(function (e) { e.polygons[index][vertex] = point.slice(); });
    },
    /** Add a corner after corner `vertex`. */
    insertVertex: function (index, vertex, point) {
      return edit(function (e) { e.polygons[index].splice(vertex + 1, 0, point.slice()); });
    },
    /** Remove a corner; a triangle keeps its three. */
    deleteVertex: function (index, vertex) {
      return edit(function (e) {
        if (e.polygons[index].length <= 3) {
          return false;
        }
        e.polygons[index].splice(vertex, 1);
      });
    },
    /** Change some of a row's fields. Only a movable row has a shift, and only a `wrong width` one a real width. */
    setRow: function (id, fields) {
      return edit(function (e) {
        Object.assign(e.rows[id], fields);
        if (['shifted', 'wrong width'].indexOf(e.rows[id].mismatch) < 0) {
          e.rows[id].shift_m = 0;
        }
        if (e.rows[id].mismatch !== 'wrong width') {
          e.rows[id].real_width_m = null;
        }
      });
    },
    setJunction: function (id, fields) {
      return edit(function (e) { Object.assign(e.junctions[id], fields); });
    },
    finish: function () {
      current.status = 'done';
    },
    reopen: function () {
      current.status = 'started';
    },
    undo: function () {
      return step(past, future);
    },
    redo: function () {
      return step(future, past);
    },
    canUndo: function () {
      return current.status !== 'done' && past.length > 0;
    },
    canRedo: function () {
      return current.status !== 'done' && future.length > 0;
    }
  };
}

/**
 * Sends one save at a time and always ends on the newest state.
 *
 * `send(payload)` returns a promise; `changed(state, value)` hears 'saving',
 * then 'saved' with the server's answer or 'failed' with the error. A failed
 * save stays pending until `retry()` or the next `push()`.
 */
function csnavSaveQueue(send, changed) {
  var waiting = null;
  var busy = false;
  var failed = false;
  var listeners = [];

  function settle() {
    var told = listeners;
    listeners = [];
    told.forEach(function (tell) { tell(!failed); });
  }

  function run() {
    if (busy || waiting === null) {
      return;
    }
    var payload = waiting;
    waiting = null;
    busy = true;
    failed = false;
    changed('saving');
    send(payload).then(
      function (answer) {
        busy = false;
        if (waiting !== null) {
          run();
        } else {
          changed('saved', answer);
          settle();
        }
      },
      function (error) {
        busy = false;
        failed = true;
        waiting = waiting === null ? payload : waiting;
        changed('failed', error);
        settle();
      }
    );
  }

  return {
    push: function (payload) {
      waiting = payload;
      run();
    },
    retry: run,
    /** Resolves to whether everything pushed so far is stored. */
    idle: function () {
      return new Promise(function (resolve) {
        if (!busy) {
          resolve(waiting === null);
        } else {
          listeners.push(resolve);
        }
      });
    },
    /** Whether something is not stored yet. */
    pending: function () {
      return busy || waiting !== null;
    }
  };
}

/** Which windows the map shows. `filter`: {vintage, status, width_class}; an empty value lets everything through. */
function csnavFilterWindows(windows, filter) {
  return windows.filter(function (win) {
    return (!filter.vintage || win.vintage === filter.vintage) &&
      (!filter.status || win.status === filter.status) &&
      (!filter.width_class || win.classes.indexOf(filter.width_class) >= 0);
  });
}

/** What still separates a group from its target, in words. `target` is a share (0-1). */
function csnavGroupStatus(group, target) {
  if (group.done) {
    return '✓ finished';
  }
  var f = group.forecast;
  if (!f) {
    return '';
  }
  var goal = '±' + Math.round(100 * target);
  if (!f.available) {
    return 'no windows left; ' + goal + ' not reached';
  }
  if (f.enough < 0.1) {
    return 'unlikely to reach ' + goal + ': labeling all ' + f.available + ' left gives about ±' +
      Math.round(100 * f.half_width_at_end);
  }
  if (f.high === null) {
    return (f.low === null ? 'more' : f.low + ' or more') + ' windows to go, perhaps more than the ' + f.available + ' left';
  }
  return 'about ' + (f.low === f.high ? f.low : f.low + ' to ' + f.high) + ' more windows';
}

/**
 * How far a vintage is, in words. `remaining` is [low, high] more windows, high null when they may run out;
 * `groups` are the vintage's groups.
 */
function csnavVintageProgress(done, remaining, groups) {
  var finished = groups.filter(function (g) { return g.done; }).length;
  var text = done + (done === 1 ? ' window' : ' windows') + ' done, ';
  if (finished === groups.length) {
    return text + 'no more needed: all ' + groups.length + ' road groups finished';
  }
  if (remaining[1] === null) {
    text += remaining[0] + ' or more to go';
  } else {
    text += 'about ' + (remaining[0] === remaining[1] ? remaining[0] : remaining[0] + ' to ' + remaining[1]) + ' to go';
  }
  return text + '; ' + finished + ' of ' + groups.length + ' road groups finished';
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    csnavLabelEditor: csnavLabelEditor,
    csnavSaveQueue: csnavSaveQueue,
    csnavFilterWindows: csnavFilterWindows,
    csnavGroupStatus: csnavGroupStatus,
    csnavVintageProgress: csnavVintageProgress
  };
}

/* Rendering below this line: DOM and Leaflet only. */

function csnavOcclusionLabeler(map, options) {
  var colors = options.colors;
  var panel = document.getElementById('ol-panel');
  var filter = { vintage: options.vintages[0], status: '', width_class: '' };
  var shown = { centerlines: true, junctions: true };
  var SYMBOLS = { started: '…', done: '✓', skipped: '–' };
  var overview = null;
  var streetLayers = null;
  var overviewView = null; // where the map was before a window was opened
  var view = null; // the open window
  var opening = 0;
  var message = null;
  var windowsLayer = L.layerGroup();

  [['ol-image', 250], ['ol-streets', 380], ['ol-roads', 410], ['ol-polygons', 420], ['ol-selected', 430]]
    .forEach(function (pane) { map.createPane(pane[0]).style.zIndex = pane[1]; });
  map.getPane('ol-selected').style.pointerEvents = 'none';
  var renderers = {};
  function svg(pane) {
    // SVG, not canvas: canvases of separate panes would cover each other's clicks.
    // The streets of the whole area take no clicks and are too many for SVG.
    renderers[pane] = renderers[pane] || (pane === 'ol-streets' ? L.canvas : L.svg)({ pane: pane });
    return { pane: pane, renderer: renderers[pane] };
  }

  /* ---- small helpers ---- */

  function el(tag, attributes, children) {
    var node = document.createElement(tag);
    Object.keys(attributes || {}).forEach(function (key) {
      var value = attributes[key];
      if (key.slice(0, 2) === 'on') {
        node.addEventListener(key.slice(2), value);
      } else if (key === 'text') {
        node.textContent = value;
      } else if (key === 'cls') {
        node.className = value;
      } else if (key in node && key !== 'list') {
        node[key] = value;
      } else {
        node.setAttribute(key, value);
      }
    });
    [].concat(children || []).forEach(function (child) {
      if (child) {
        node.appendChild(typeof child === 'string' ? document.createTextNode(child) : child);
      }
    });
    return node;
  }

  function request(path, body) {
    var init = body === undefined ? {} : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body)
    };
    return fetch(path, init).then(function (response) {
      return response.json().then(function (answer) {
        if (!response.ok) {
          throw new Error(answer.error || 'the server answered ' + response.status);
        }
        return answer;
      });
    }, function () {
      throw new Error('the labeling server does not answer; is scripts/label_occlusion.py still running?');
    });
  }

  function percent(share) {
    return Math.round(100 * share) + '%';
  }

  function plural(n, word) {
    return n + ' ' + word + (n === 1 ? '' : 's');
  }

  function rectangle(bounds) {
    return L.latLngBounds([bounds[1], bounds[0]], [bounds[3], bounds[2]]);
  }

  function key(vintage, block) {
    return 'vintage=' + encodeURIComponent(vintage) + '&block=' + block.join(',');
  }

  function same(a, b) {
    return a && b && a.vintage === b.vintage && a.block[0] === b.block[0] && a.block[1] === b.block[1];
  }

  function swatch(color) {
    return el('span', { cls: 'ol-swatch', style: 'background:' + color });
  }

  function fail(error) {
    message = error.message;
    render();
  }

  function render() {
    var top = panel.scrollTop;
    var focus = document.activeElement && panel.contains(document.activeElement) ? document.activeElement.id : '';
    panel.textContent = '';
    if (message) {
      panel.appendChild(el('div', { cls: 'ol-error', role: 'alert' }, [
        message + ' ', el('button', { text: 'Dismiss', onclick: function () { message = null; render(); } })
      ]));
    }
    (view ? labelingPanel() : overviewPanel()).forEach(function (node) {
      if (node) {
        panel.appendChild(node);
      }
    });
    panel.scrollTop = top;
    if (focus && document.getElementById(focus)) {
      document.getElementById(focus).focus();
    }
  }

  /* ---- map view ---- */

  function loadOverview() {
    return request('/api/overview').then(function (answer) {
      overview = answer;
      if (overview.download.running) {
        followDownload();
      }
      if (!view) {
        drawWindows();
      }
      render();
      prefetch();
    });
  }

  /** Have the server stitch the next window while this one is being labeled. */
  function prefetch() {
    overview.next.forEach(function (next) {
      var waiting = overview.to_download.windows.some(function (w) { return same(w, next); });
      if (!waiting) {
        new Image().src = '/api/image?' + key(next.vintage, next.block);
      }
    });
  }

  function drawWindows() {
    windowsLayer.clearLayers();
    var next = overview.next[0];
    csnavFilterWindows(overview.windows, filter).forEach(function (win) {
      var isNext = same(win, next);
      var color = colors.statuses[win.status];
      var box = rectangle(win.bounds);
      var text = win.vintage + ' window ID ' + win.block.join('-') + ': ' + win.status +
        (win.classes.length ? ' (' + win.classes.join(', ') + ' roads)' : ' (no countable roads)');
      L.rectangle(box, Object.assign(svg('ol-roads'), {
        color: isNext ? colors.selected : color, weight: isNext ? 5 : 2, fillColor: color,
        fillOpacity: win.status === 'to do' ? 0.05 : 0.15, dashArray: win.status === 'skipped' ? '5 5' : null
      })).bindTooltip(text).on('click', function () { open(win.vintage, win.block, false); }).addTo(windowsLayer);
      var badge = isNext ? 'NEXT' : win.changed.length ? '! changed' : SYMBOLS[win.status];
      if (badge) {
        L.marker(box.getCenter(), {
          interactive: false, keyboard: false,
          icon: L.divIcon({ className: '', html: '<div class="ol-badge' + (isNext ? ' ol-next' : '') + '">' + badge + '</div>',
                            iconSize: [0, 0] })
        }).addTo(windowsLayer);
      }
    });
    windowsLayer.addTo(map);
    applyStreets();
  }

  function applyStreets() {
    if (!streetLayers) {
      return;
    }
    Object.keys(streetLayers).forEach(function (name) {
      if (shown[name] && !view) {
        streetLayers[name].addTo(map);
      } else {
        streetLayers[name].remove();
      }
    });
  }

  function choice(name, label, values) {
    return el('label', {}, [label + ' ', el('select', {
      id: 'ol-filter-' + name,
      onchange: function (event) {
        filter[name] = event.target.value;
        drawWindows();
        render();
      }
    }, values.map(function (value) {
      return el('option', { value: value, text: value || 'all', selected: filter[name] === value });
    }))]);
  }

  function toggle(name, label) {
    return el('label', {}, [el('input', {
      type: 'checkbox', id: 'ol-show-' + name, checked: shown[name],
      onchange: function (event) {
        shown[name] = event.target.checked;
        applyStreets();
      }
    }), ' ' + label]);
  }

  function groupBlock(group, needsTarget) {
    var status = needsTarget ? csnavGroupStatus(group, options.target_half_width) : 'shown for information';
    var total = options.states.reduce(function (sum, s) { return sum + group.rows[s]; }, 0);
    var thing = needsTarget ? 'road' : 'intersection';
    return el('div', { cls: 'ol-group', 'data-group': group.vintage + ' ' + group.width_class }, [
      el('div', { cls: 'ol-grouphead' }, [
        el('b', { text: group.vintage + ' ' + group.width_class }), el('span', { text: status })
      ]),
      el('div', { cls: 'ol-dim', text: plural(total, thing) + ' in ' + plural(group.windows, 'window') +
        (total ? '; precision ±' + Math.round(100 * group.half_width) + ' points' +
          (needsTarget ? ' (target ±' + Math.round(100 * options.target_half_width) + ')' : '') : '') +
        (group.unsure ? '; ' + group.unsure + ' unsure' : '') + (group.map_errors ? '; ' + plural(group.map_errors, 'map error') + ' left out' : '') }),
      total ? el('table', {}, options.states.map(function (state) {
        var rate = group.rates[state];
        return el('tr', {}, [
          el('td', {}, [swatch(colors.states[state]), state]), el('td', { text: String(group.rows[state]) }),
          el('td', { text: percent(rate.mean) + ' (' + percent(rate.low) + ' to ' + percent(rate.high) + ')' })
        ]);
      })) : null,
      group.too_many_unsure ? el('div', { cls: 'ol-warn', text: 'More than ' + percent(options.unsure_warn_share) +
        ' of these are marked unsure and left out, which can bias the rates.' }) : null
    ]);
  }

  /** One line per vintage; windows labeled in any order count as done. */
  function progressLines(vintages) {
    return el('div', { cls: 'ol-progress' }, vintages.map(function (vintage) {
      var done = overview.windows.filter(function (w) { return w.vintage === vintage && w.status === 'done'; }).length;
      var groups = overview.groups.filter(function (g) { return g.vintage === vintage; });
      return el('p', {}, [el('b', { text: vintage + ': ' }), csnavVintageProgress(done, overview.remaining[vintage], groups)]);
    }));
  }

  /** The vintage's groups against the target, short enough to stay beside the drawing. */
  function groupTable(vintage) {
    var target = Math.round(100 * options.target_half_width);
    return el('table', { cls: 'ol-groups' }, [el('tr', {}, ['Roads', 'counted', 'precision (target ±' + target + ')', 'to go'].map(function (name) {
      return el('th', { text: name });
    }))].concat(overview.groups.filter(function (g) { return g.vintage === vintage; }).map(function (g) {
      var total = options.states.reduce(function (sum, s) { return sum + g.rows[s]; }, 0);
      return el('tr', {}, [
        el('td', { text: g.width_class }), el('td', { text: String(total) }),
        el('td', { text: (total ? '±' + Math.round(100 * g.half_width) : 'none yet') }),
        el('td', { text: csnavGroupStatus(g, options.target_half_width) })
      ]);
    })));
  }

  function overviewPanel() {
    if (!overview) {
      return [el('h1', { text: 'Occlusion labeling' }), el('p', { text: 'Loading the windows…' })];
    }
    var next = overview.next[0];
    var counts = {};
    overview.windows.forEach(function (win) {
      if (!filter.vintage || win.vintage === filter.vintage) {
        counts[win.status] = (counts[win.status] || 0) + 1;
      }
    });
    var changed = overview.windows.filter(function (win) { return win.changed.length; });
    var repeats = overview.repeats;
    var edges = options.width_class_edges_m;
    return [
      el('h1', { text: 'Occlusion labeling' }),
      next ? el('p', { text: 'Next: ' + next.vintage + ' window ID ' + next.block.join('-') +
        (next.repeat ? ' (a second look, to check consistency)' : '') }) :
        el('p', { text: 'Nothing left to label: every group is finished or has run out of windows.' }),
      next ? el('div', { cls: 'ol-bar' }, [
        el('button', { id: 'ol-open-next', cls: 'ol-main', text: 'Open next window', onclick: openNext })
      ]) : null,
      downloadBlock(),
      changed.length ? el('div', { cls: 'ol-warn' }, [
        plural(changed.length, 'labeled window') + ' no longer match the streets or imagery on disk. Their labels still count. ',
        el('button', { text: 'Review the first', onclick: function () { open(changed[0].vintage, changed[0].block, false); } })
      ]) : null,
      el('h2', { text: 'Map' }),
      el('div', { cls: 'ol-bar' }, [
        choice('vintage', 'Vintage', options.vintages), choice('status', 'Status', [''].concat(Object.keys(colors.statuses))),
        choice('width_class', 'Roads', [''].concat(options.width_classes))
      ]),
      el('div', { cls: 'ol-bar' }, [toggle('centerlines', 'CSJ centerlines'), toggle('junctions', 'junction circles')]),
      el('p', {}, Object.keys(colors.statuses).reduce(function (nodes, status) {
        return nodes.concat([swatch(colors.statuses[status]),
          (SYMBOLS[status] ? SYMBOLS[status] + ' ' : '') + status + ': ' + (counts[status] || 0) + '\u2003']);
      }, [])),
      counts.skipped ? el('p', { cls: 'ol-dim', text: 'Skipped windows have no usable imagery in this vintage.' }) : null,
      el('h2', { text: 'Progress (' + percent(options.ci) + ' credible intervals)' }),
      progressLines(options.vintages),
      el('p', { cls: 'ol-dim', text: 'Narrow is under ' + edges[0] + ' m, wide is ' + edges[1] + ' m or more.' })
    ].concat(
      overview.groups.map(function (g) { return groupBlock(g, true); }),
      [el('h2', { text: 'Intersections' })],
      overview.intersections.map(function (g) { return groupBlock(g, false); }),
      [
        el('h2', { text: 'Consistency' }),
        el('p', { text: repeats.rows ? 'Second looks at ' + plural(repeats.windows, 'window') + ': same state for ' +
          percent(repeats.same) + ' of ' + plural(repeats.rows, 'road') +
          (repeats.kappa === null ? '' : ', kappa ' + repeats.kappa.toFixed(2)) + '; covered share differs by ' +
          Math.round(100 * repeats.median_share_difference) + ' points (median).' :
          'No window has been labeled twice yet. A few finished ones will come back for a second look.' })
      ]
    );
  }

  /* ---- downloads ---- */

  function startDownload(windows) {
    request('/api/download', { windows: windows }).then(function (status) {
      overview.download = status;
      render();
      followDownload();
    }).catch(fail);
  }

  var following = false;
  function followDownload() {
    if (following) {
      return;
    }
    following = true;
    setTimeout(function poll() {
      request('/api/download').then(function (status) {
        overview.download = status;
        if (status.running) {
          render();
          setTimeout(poll, 1000);
          return null;
        }
        following = false;
        if (status.error) {
          message = 'The download stopped: ' + status.error;
        }
        var reload = view && view.win.imagery === 'not downloaded' ?
          open(view.win.vintage, view.win.block, view.win.repeat) : null;
        return Promise.all([loadOverview(), reload]);
      }).catch(function (error) {
        following = false;
        fail(error);
      });
    }, 1000);
  }

  function downloadBlock() {
    var status = overview.download;
    var todo = overview.to_download;
    if (status.running) {
      return el('p', { text: 'Downloading imagery: ' + status.done + ' of ' + plural(status.total, 'window') + '…' });
    }
    if (!todo.windows.length) {
      return null;
    }
    return el('div', { cls: 'ol-bar' }, [el('button', {
      id: 'ol-download', text: 'Download imagery for ' + plural(todo.windows.length, 'window') + ' (about ' +
        Math.max(1, Math.round(todo.mb)) + ' MB)',
      onclick: function () { startDownload(todo.windows); }
    })]);
  }

  /* ---- labeling view ---- */

  function openNext() {
    if (overview.next.length) {
      var next = overview.next[0];
      open(next.vintage, next.block, next.repeat);
    }
  }

  function open(vintage, block, repeat) {
    var ticket = ++opening;
    return leaveable().then(function (ok) {
      return ok ? request('/api/window?' + key(vintage, block) + (repeat ? '&repeat=1' : '')) : null;
    }).then(function (win) {
      if (win && ticket === opening) {
        show(win);
      }
    }).catch(fail);
  }

  /** Whether the open window's changes are all stored, so it can be left. */
  function leaveable() {
    if (!view) {
      return Promise.resolve(true);
    }
    if (document.activeElement && panel.contains(document.activeElement)) {
      document.activeElement.blur(); // stores a half-typed note
    }
    return view.queue.idle().then(function (stored) {
      if (!stored) {
        message = 'This window has changes that are not saved. Retry before leaving it.';
        render();
      }
      return stored;
    });
  }

  function close() {
    if (!view) {
      return;
    }
    stopDraft();
    view.layers.forEach(function (layer) { layer.remove(); });
    view.banner.remove();
    map.getContainer().classList.remove('ol-drawing');
    map.doubleClickZoom.enable();
    view = null;
  }

  function show(win) {
    if (!view) {
      overviewView = { center: map.getCenter(), zoom: map.getZoom() };
    }
    close();
    message = null;
    windowsLayer.remove();
    var banner = L.control({ position: 'topleft' });
    banner.onAdd = function () { return el('div', { cls: 'ol-banner', text: win.vintage }); };
    banner.addTo(map);
    view = {
      win: win, editor: csnavLabelEditor(win), drawing: false, draft: [], polygon: null, item: null,
      imagery: true, roads: true, saving: 'saved', banner: banner,
      image: L.imageOverlay('/api/image?' + key(win.vintage, win.block), rectangle(win.bounds), { pane: 'ol-image' }),
      frame: L.rectangle(rectangle(win.bounds), Object.assign(svg('ol-roads'), {
        color: '#ffffff', weight: 2, fill: false, interactive: false })),
      roadLayer: L.layerGroup(), polygonLayer: L.layerGroup(), handles: L.layerGroup(), selected: L.layerGroup(),
      draftLayer: L.layerGroup()
    };
    view.layers = [view.image, view.frame, view.roadLayer, view.polygonLayer, view.handles, view.selected, view.draftLayer];
    view.queue = queueFor(view);
    applyStreets();
    view.layers.slice(1).forEach(function (layer) { layer.addTo(map); });
    if (win.imagery === 'ready') {
      view.image.on('error', function () { fail(new Error("this window's imagery could not be read")); });
      view.image.addTo(map);
    }
    map.doubleClickZoom.disable();
    map.fitBounds(rectangle(win.bounds), { animate: false });
    panel.scrollTop = 0;
    redraw();
  }

  function queueFor(mine) {
    return csnavSaveQueue(function (payload) {
      var body = { vintage: mine.win.vintage, block: mine.win.block, repeat: mine.win.repeat, version: mine.win.version,
                   edit: payload.edit, refresh: payload.refresh === true };
      return request('/api/window', body).then(function (answer) {
        mine.win.version = answer.version; // the next save in the queue follows this one
        return answer;
      });
    }, function (state, value) {
      mine.saving = state;
      if (state === 'saved') {
        mine.win = Object.assign({}, mine.win, value);
      } else if (state === 'failed') {
        mine.error = value.message;
      }
      if (view === mine) {
        if (state === 'saved') {
          redraw();
        } else {
          render();
        }
      }
    });
  }

  /** Store the editor's state after a change; `ok` is what the editor answered. */
  function changed(ok) {
    if (ok) {
      view.queue.push({ edit: view.editor.payload() });
    }
    redraw();
    return ok;
  }

  function canEdit() {
    return view && view.win.imagery === 'ready' && !view.editor.isDone();
  }

  function itemOf(id) {
    return view.win.rows.concat(view.win.junctions).filter(function (item) { return item.id === id; })[0];
  }

  function pick(id) {
    view.item = view.item === id ? null : id;
    view.polygon = null;
    redraw();
    var card = panel.querySelector('.ol-picked');
    if (card) {
      card.scrollIntoView({ block: 'nearest' });
    }
  }

  function redraw() {
    drawRoads();
    drawPolygons();
    drawHandles();
    render();
  }

  function drawRoads() {
    view.roadLayer.clearLayers();
    view.selected.clearLayers();
    if (view.roads) {
      view.win.rows.concat(view.win.junctions).forEach(function (item) {
        var base = Object.assign(svg('ol-roads'), { color: colors.road });
        // Filled with nothing visible, so that a road can be clicked anywhere on its surface.
        L.geoJSON(item.outline, Object.assign({}, base, {
          style: { weight: 1.5, fill: true, fillOpacity: 0, dashArray: item.map_error ? '4 6' : null, opacity: item.map_error ? 0.6 : 1 }
        })).on('click', function (event) {
          if (!view.drawing) {
            L.DomEvent.stop(event);
            pick(item.id);
          }
        }).addTo(view.roadLayer);
        if (item.centerline) {
          L.geoJSON(item.centerline, Object.assign({}, base, {
            interactive: false, style: { weight: 1, dashArray: '6 4', opacity: 0.8 }
          })).addTo(view.roadLayer);
        }
      });
    }
    var item = view.item && itemOf(view.item);
    if (item) {
      L.geoJSON(item.outline, Object.assign(svg('ol-selected'), {
        interactive: false, style: { color: colors.selected, weight: 3, fill: false }
      })).addTo(view.selected);
    }
  }

  function latlngs(ring) {
    return ring.map(function (p) { return [p[1], p[0]]; });
  }

  function lonlat(latlng) {
    return [latlng.lng, latlng.lat];
  }

  function drawPolygons() {
    view.polygonLayer.clearLayers();
    view.shapes = view.editor.polygons().map(function (ring, index) {
      var picked = index === view.polygon;
      var shape = L.polygon(latlngs(ring), Object.assign(svg('ol-polygons'), {
        color: colors.polygon, weight: picked ? 3 : 2, fillOpacity: picked ? 0.25 : 0.12
      })).addTo(view.polygonLayer);
      shape.on('mousedown', function (event) {
        if (!view.drawing && index === view.polygon && canEdit()) {
          L.DomEvent.stop(event);
          dragPolygon(index, shape, event.latlng);
        }
      });
      shape.on('click', function (event) {
        if (!view.drawing) {
          L.DomEvent.stop(event);
          view.polygon = index;
          view.item = null;
          redraw();
        }
      });
      return shape;
    });
  }

  function dragPolygon(index, shape, start) {
    var ring = view.editor.polygons()[index];
    var by = [0, 0];
    map.dragging.disable();
    view.handles.clearLayers();
    function move(event) {
      by = [event.latlng.lng - start.lng, event.latlng.lat - start.lat];
      shape.setLatLngs(ring.map(function (p) { return [p[1] + by[1], p[0] + by[0]]; }));
    }
    function drop() {
      map.off('mousemove', move);
      document.removeEventListener('mouseup', drop);
      map.dragging.enable();
      if (by[0] || by[1]) {
        changed(view.editor.movePolygon(index, by[0], by[1]));
      } else {
        redraw();
      }
    }
    map.on('mousemove', move);
    document.addEventListener('mouseup', drop); // also when let go outside the map
  }

  function handle(at, kind, size) {
    return L.marker(at, {
      draggable: true, keyboard: false, icon: L.divIcon({ className: kind, iconSize: [size, size] })
    }).addTo(view.handles);
  }

  function drawHandles() {
    view.handles.clearLayers();
    if (!canEdit() || view.drawing) {
      return;
    }
    var ring = view.polygon === null ? null : view.editor.polygons()[view.polygon];
    if (ring) {
      ring.forEach(function (point, i) { cornerHandles(view.polygon, ring, i); });
    }
    var item = view.item && itemOf(view.item);
    if (item && options.movable.indexOf(item.mismatch) >= 0 && item.handle) {
      shiftHandle(item);
    }
  }

  /** A handle to move corner `i`, and one halfway to the next corner to add a new one. */
  function cornerHandles(index, ring, i) {
    var after = ring[(i + 1) % ring.length];
    function preview(count, event) {
      var moved = ring.slice();
      moved.splice(i + (count ? 0 : 1), count, lonlat(event.latlng));
      view.shapes[index].setLatLngs(latlngs(moved));
    }
    handle([ring[i][1], ring[i][0]], 'ol-vertex', 13)
      .on('drag', preview.bind(null, 1))
      .on('dragend', function (event) {
        changed(view.editor.moveVertex(index, i, lonlat(event.target.getLatLng())));
      })
      .on('click', function (event) {
        if (event.originalEvent.shiftKey) {
          changed(view.editor.deleteVertex(index, i));
        }
      });
    handle([(ring[i][1] + after[1]) / 2, (ring[i][0] + after[0]) / 2], 'ol-middle', 10)
      .on('drag', preview.bind(null, 0))
      .on('dragend', function (event) {
        changed(view.editor.insertVertex(index, i, lonlat(event.target.getLatLng())));
      });
  }

  /** Drag a road sideways: the handle stays on the line across the road, and the outline follows it. */
  function shiftHandle(item) {
    var at = item.handle;
    var scale = view.win.meters_per_degree;
    var by = 0;
    function place(meters) {
      return [at.lat + meters * at.left[1] / scale[1], at.lon + meters * at.left[0] / scale[0]];
    }
    handle([at.lat, at.lon], 'ol-shift', 18).on('drag', function (event) {
      var to = event.latlng;
      by = (to.lng - at.lon) * scale[0] * at.left[0] + (to.lat - at.lat) * scale[1] * at.left[1];
      event.target.setLatLng(place(by));
      view.selected.clearLayers();
      L.geoJSON(item.outline, Object.assign(svg('ol-selected'), {
        interactive: false, style: { color: colors.selected, weight: 3, fill: false },
        coordsToLatLng: function (c) {
          return L.latLng(c[1] + by * at.left[1] / scale[1], c[0] + by * at.left[0] / scale[0]);
        }
      })).addTo(view.selected);
    }).on('dragend', function () {
      setShift(item.id, view.editor.row(item.id).shift_m + by);
    });
  }

  function setShift(id, meters) {
    changed(view.editor.setRow(id, { shift_m: Math.round(100 * meters) / 100 }));
  }

  /** `text` as typed, in meters; empty takes the width back. */
  function setWidth(id, text) {
    var width = text === '' ? null : Number(text);
    var range = options.real_width_range_m;
    if (width !== null && !(width >= range[0] && width <= range[1])) {
      message = 'The real width must be between ' + range[0] + ' and ' + range[1] + ' m.';
      render();
      return;
    }
    message = null;
    changed(view.editor.setRow(id, { real_width_m: width }));
  }

  /* ---- drawing ---- */

  function startDrawing() {
    if (!canEdit()) {
      return;
    }
    view.drawing = true;
    view.polygon = null;
    map.getContainer().classList.add('ol-drawing');
    redraw();
  }

  function stopDraft() {
    if (view) {
      view.draft = [];
      view.draftLayer.clearLayers();
    }
  }

  function stopDrawing() {
    stopDraft();
    view.drawing = false;
    map.getContainer().classList.remove('ol-drawing');
    redraw();
  }

  function finishPolygon() {
    var ring = view.draft;
    if (ring.length < 3) {
      return;
    }
    stopDraft();
    changed(view.editor.addPolygon(ring)); // still drawing: the next polygon can follow at once
  }

  function drawDraft(cursor) {
    view.draftLayer.clearLayers();
    if (!view.draft.length) {
      return;
    }
    var line = Object.assign(svg('ol-polygons'), { color: colors.polygon, weight: 2, interactive: false });
    var points = latlngs(view.draft);
    L.polyline(points.concat(cursor ? [cursor] : []), line).addTo(view.draftLayer);
    if (cursor && points.length > 1) {
      L.polyline([cursor, points[0]], Object.assign({}, line, { dashArray: '4 5' })).addTo(view.draftLayer);
    }
    points.forEach(function (point, i) {
      L.circleMarker(point, Object.assign({}, line, {
        radius: i ? 3 : 6, fillColor: '#ffffff', fillOpacity: 1
      })).addTo(view.draftLayer);
    });
  }

  function near(point, latlng, pixels) {
    return map.latLngToContainerPoint([point[1], point[0]]).distanceTo(map.latLngToContainerPoint(latlng)) < pixels;
  }

  map.on('click', function (event) {
    if (!view) {
      return;
    }
    if (!view.drawing) {
      view.polygon = null;
      view.item = null;
      redraw();
      return;
    }
    var draft = view.draft;
    if (draft.length >= 3 && near(draft[0], event.latlng, 10)) {
      finishPolygon();
    } else if (!draft.length || !near(draft[draft.length - 1], event.latlng, 4)) { // a double click is one point
      draft.push(lonlat(event.latlng));
      drawDraft();
    }
  });
  map.on('dblclick', function () {
    if (view && view.drawing) {
      finishPolygon();
    }
  });
  map.on('mousemove', function (event) {
    if (view && view.drawing && view.draft.length) {
      drawDraft(event.latlng);
    }
  });

  /* ---- actions, keyboard ---- */

  function deletePolygon() {
    if (view.polygon !== null) {
      var index = view.polygon;
      view.polygon = null;
      changed(view.editor.deletePolygon(index));
    }
  }

  function history(step) {
    view.polygon = null;
    changed(view.editor[step]());
  }

  function finishWindow() {
    if (!canEdit()) {
      return;
    }
    if (view.draft.length) {
      message = 'A polygon is still being drawn. Close it with Enter, or drop it with Esc, before finishing the window.';
      render();
      return;
    }
    if (!view.editor.polygons().length &&
        !window.confirm('No polygons: every road in this window will be recorded as clear. Finish it?')) {
      return;
    }
    if (document.activeElement) {
      document.activeElement.blur();
    }
    view.editor.finish();
    if (view.drawing) {
      stopDrawing();
    }
    storeStatus();
  }

  function reopenWindow() {
    view.editor.reopen();
    storeStatus();
  }

  function storeStatus() {
    var mine = view;
    changed(true);
    mine.queue.idle().then(function (stored) {
      return stored ? loadOverview() : null;
    }).catch(fail);
  }

  /** Take over today's streets and imagery, keeping the polygons. */
  function refreshWindow() {
    var mine = view;
    mine.editor.reopen();
    mine.queue.push({ edit: mine.editor.payload(), refresh: true });
    mine.queue.idle().then(function (stored) {
      if (stored && view === mine) {
        return Promise.all([open(mine.win.vintage, mine.win.block, mine.win.repeat), loadOverview()]);
      }
      return null;
    }).catch(fail);
  }

  function backToMap() {
    leaveable().then(function (ok) {
      if (!ok || !view) {
        return null;
      }
      opening += 1;
      close();
      map.setView(overviewView.center, overviewView.zoom, { animate: false });
      drawWindows();
      panel.scrollTop = 0;
      render();
      return loadOverview();
    }).catch(fail);
  }

  function flip(what) {
    view[what] = !view[what];
    if (what === 'imagery') {
      view.image.setOpacity(view.imagery ? 1 : 0);
    }
    redraw();
  }

  /** Whether a row's decisions leave it out of the rates (the server's `RowLabel.map_error`). */
  function leftOut(row) {
    return options.map_errors.indexOf(row.mismatch) >= 0 && row.real_width_m === null;
  }

  function flipMapError() {
    var item = view.item && itemOf(view.item);
    if (item && 'mismatch' in item) {
      changed(view.editor.setRow(item.id, { mismatch: leftOut(view.editor.row(item.id)) ? 'ok' : 'wrong shape' }));
    } else if (item) {
      changed(view.editor.setJunction(item.id, { map_error: !view.editor.junction(item.id).map_error }));
    }
  }

  function flipUnsure() {
    var item = view.item && itemOf(view.item);
    if (item) {
      var isRow = 'mismatch' in item;
      var now = isRow ? view.editor.row(item.id) : view.editor.junction(item.id);
      changed(view.editor[isRow ? 'setRow' : 'setJunction'](item.id, { unsure: !now.unsure }));
    }
  }

  var KEYS = [
    ['D', 'draw a polygon', function () { if (view.drawing) { stopDrawing(); } else { startDrawing(); } }],
    ['Enter', 'close the polygon (or double click)', function () { finishPolygon(); }],
    ['Backspace', 'drop the last point, or delete the selected polygon', function () {
      if (view.drawing) {
        view.draft.pop();
        drawDraft();
      } else {
        deletePolygon();
      }
    }],
    ['Esc', 'drop the polygon being drawn, then stop drawing', function () {
      if (view.draft.length) {
        stopDraft();
      } else if (view.drawing) {
        stopDrawing();
      } else {
        view.polygon = null;
        view.item = null;
        redraw();
      }
    }],
    ['R', 'hide or show the CSJ roads', function () { flip('roads'); }],
    ['I', "switch between this vintage's imagery and the 2025 basemap", function () { flip('imagery'); }],
    ['E', 'mark the selected road or intersection as a map error, or undo that', flipMapError],
    ['U', 'mark the selected road unsure', flipUnsure],
    ['W', 'window done', finishWindow],
    ['N', 'next window', function () { openNext(); }],
    ['M', 'back to the map', backToMap]
  ];

  document.addEventListener('keydown', function (event) {
    var typing = /^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName) && event.target.type !== 'checkbox';
    if (!view || typing || event.altKey) {
      return;
    }
    if (event.ctrlKey || event.metaKey) {
      var letter = event.key.toLowerCase();
      if (letter === 'z' || letter === 'y') {
        event.preventDefault();
        if (view.draft.length) {
          view.draft.pop();
          drawDraft();
        } else {
          history(letter === 'y' || event.shiftKey ? 'redo' : 'undo');
        }
      }
      return;
    }
    if (event.key === 'Enter' && event.target.tagName === 'BUTTON' && !view.draft.length) {
      return; // presses the button
    }
    var name = { Escape: 'Esc', Delete: 'Backspace' }[event.key] || event.key;
    KEYS.forEach(function (entry) {
      if (entry[0].toLowerCase() === name.toLowerCase()) {
        event.preventDefault();
        entry[2]();
      }
    });
  });

  window.addEventListener('beforeunload', function (event) {
    if (view && view.queue.pending()) {
      event.preventDefault();
      event.returnValue = '';
    }
  });

  /* ---- labeling panel ---- */

  function noteBox(id, value, store) {
    return el('textarea', {
      id: 'ol-note', value: value, placeholder: 'note', 'aria-label': 'note for ' + id, disabled: !canEdit(),
      onchange: function (event) { store({ note: event.target.value }); }
    });
  }

  function unsureBox(value, store) {
    return el('label', {}, [el('input', {
      type: 'checkbox', id: 'ol-unsure', checked: value, disabled: !canEdit(),
      onchange: function (event) { store({ unsure: event.target.checked }); }
    }), ' unsure']);
  }

  function itemCard(item, title, detail, always, controls) {
    var picked = view.item === item.id;
    return el('div', {
      cls: 'ol-item' + (picked ? ' ol-picked' : '') + (item.counted ? '' : ' ol-uncounted'), 'data-item': item.id
    }, [
      el('button', { cls: 'ol-itemhead', 'aria-expanded': String(picked), onclick: function () { pick(item.id); } }, [
        el('span', {}, [title, el('div', { cls: 'ol-dim', text: detail })]),
        el('span', { cls: 'ol-share' }, item.map_error ? 'map error, left out' : [
          swatch(colors.states[item.state]), percent(item.share) + ' ' + item.state + (item.unsure ? ' ?' : '')
        ])
      ])
    ].concat(always || [], picked ? controls() : []));
  }

  function rowCard(row) {
    var now = view.editor.row(row.id);
    function store(fields) {
      changed(view.editor.setRow(row.id, fields));
    }
    var detail = 'OBJECTID ' + row.id + ', ' + row.width_m.toFixed(1) + ' m wide' +
      (row.width_class ? ' (' + row.width_class + ')' : '') +
      (row.counted ? '' : '; not counted: ' + row.not_counted_because);
    var map = el('div', { cls: 'ol-map' + (now.mismatch === 'ok' ? '' : ' ol-off') }, [
      el('label', {}, ['Map outline: ', el('select', {
        id: 'ol-mismatch-' + row.id, disabled: !canEdit(),
        onchange: function (event) {
          if (options.movable.indexOf(event.target.value) >= 0) {
            view.item = row.id; // its handle and numbers are needed next
            view.polygon = null;
          }
          store({ mismatch: event.target.value });
        }
      }, options.mismatches.map(function (value) {
        return el('option', { value: value, selected: value === now.mismatch,
          text: value + ({ shifted: ' (move it)', 'wrong width': ' (give the real one)' }[value] ||
            (options.map_errors.indexOf(value) >= 0 ? ' (leave out)' : '')) });
      }))])
    ]);
    return itemCard(row, row.name || 'unnamed road', detail, map, function () {
      return [
        el('div', { cls: 'ol-bar' }, [unsureBox(now.unsure, store)]),
        now.mismatch === 'wrong width' ? el('div', { cls: 'ol-bar' }, [
          el('label', {}, ['real width ', el('input', {
            type: 'number', step: '0.5', min: options.real_width_range_m[0], max: options.real_width_range_m[1],
            id: 'ol-width', value: now.real_width_m === null ? '' : now.real_width_m, disabled: !canEdit(),
            onchange: function (event) { setWidth(row.id, event.target.value); }
          }), ' m']),
          el('span', { cls: 'ol-dim', text: now.real_width_m === null ?
            'CSJ says ' + row.width_m.toFixed(1) + ' m. Left out until you give one.' : 'CSJ says ' + row.width_m.toFixed(1) + ' m.' })
        ]) : null,
        options.movable.indexOf(now.mismatch) >= 0 ? el('div', {}, [
          el('label', {}, ['shift ', el('input', {
            type: 'number', step: '0.1', id: 'ol-shift', value: now.shift_m, disabled: !canEdit(),
            onchange: function (event) { setShift(row.id, Number(event.target.value) || 0); }
          }), ' m']),
          el('span', { cls: 'ol-dim', text: row.handle ? ' or drag the round handle on the map' : '' })
        ]) : null,
        noteBox(row.id, now.note, store)
      ];
    });
  }

  function junctionCard(junction) {
    var now = view.editor.junction(junction.id);
    function store(fields) {
      changed(view.editor.setJunction(junction.id, fields));
    }
    var names = junction.id.replace(/#\d+$/, '').split('+').map(function (id) {
      var row = itemOf(id);
      return row && row.name || id;
    });
    var title = names.filter(function (name, i) { return names.indexOf(name) === i; }).join(' / ');
    return itemCard(junction, title, junction.counted ? 'intersection' : 'intersection; counted in the neighbouring window',
      el('div', { cls: 'ol-map' + (now.map_error ? ' ol-off' : '') }, [el('label', {}, [el('input', {
        type: 'checkbox', id: 'ol-error-' + junction.id, checked: now.map_error, disabled: !canEdit(),
        onchange: function (event) { store({ map_error: event.target.checked }); }
      }), ' circle is wrong (leave out)'])]),
      function () {
        return [el('div', { cls: 'ol-bar' }, [unsureBox(now.unsure, store)]), noteBox(junction.id, now.note, store)];
      });
  }

  function savingText() {
    if (view.saving === 'failed') {
      return el('div', { cls: 'ol-error', role: 'alert' }, [
        'Not saved: ' + view.error + ' ', el('button', { text: 'Retry', onclick: view.queue.retry })
      ]);
    }
    return el('p', { cls: 'ol-dim', id: 'ol-saving', text: view.saving === 'saving' ? 'Saving…' :
      view.win.version ? 'All changes saved.' : 'Nothing recorded for this window yet.' });
  }

  function labelingPanel() {
    var win = view.win;
    var editor = view.editor;
    var done = editor.isDone();
    var ready = win.imagery === 'ready';
    var rows = win.rows.slice().sort(function (a, b) { return Number(b.counted) - Number(a.counted); });
    var next = overview && overview.next[0];
    var downloading = overview && overview.download.running;
    return [
      el('div', { cls: 'ol-bar' }, [
        el('button', { id: 'ol-back', text: '← Map', onclick: backToMap }),
        el('button', { id: 'ol-next', cls: done ? 'ol-main' : '', text: 'Next window', disabled: !next, onclick: openNext })
      ]),
      el('div', { cls: 'ol-vintage', text: win.vintage }),
      el('div', { cls: 'ol-dim', text: 'Window ID ' + win.block.join('-') }),
      el('div', { text: 'This window: ' + (done ? '✓ done' : win.version ? 'started, not finished' : 'not started') }),
      overview ? progressLines([win.vintage]) : null,
      overview ? groupTable(win.vintage) : null,
      win.repeat ? el('div', { cls: 'ol-warn', text: 'A second look at a window you finished earlier, to check consistency. ' +
        'Label it afresh; your first answer stays as it is.' }) : null,
      win.changed.length ? el('div', { cls: 'ol-warn' }, [
        'Changed since you labeled it: ' + win.changed.join('; ') + '. ',
        ready ? el('button', { id: 'ol-refresh', text: 'Update and check again', onclick: refreshWindow }) : null
      ]) : null,
      win.imagery === 'missing' ? el('div', { cls: 'ol-warn',
        text: 'The server has no usable imagery here for ' + win.vintage + ', so this window is skipped.' }) : null,
      win.imagery === 'not downloaded' ? el('div', { cls: 'ol-warn' }, [
        "This window's imagery is not downloaded yet. ",
        downloading ? 'A download is running…' : el('button', {
          id: 'ol-download-one', text: 'Download it (about ' + Math.max(1, Math.round(win.download_mb)) + ' MB)',
          onclick: function () { startDownload([{ vintage: win.vintage, block: win.block }]); }
        })
      ]) : null,
      el('div', { cls: 'ol-bar' }, [
        el('button', { id: 'ol-draw', cls: view.drawing ? 'ol-on' : '', disabled: !canEdit(), text: 'Draw (D)',
                       onclick: function () { if (view.drawing) { stopDrawing(); } else { startDrawing(); } } }),
        el('button', { id: 'ol-delete', disabled: !canEdit() || view.polygon === null, text: 'Delete polygon', onclick: deletePolygon }),
        el('button', { id: 'ol-undo', disabled: !editor.canUndo(), text: 'Undo', onclick: function () { history('undo'); } }),
        el('button', { id: 'ol-redo', disabled: !editor.canRedo(), text: 'Redo', onclick: function () { history('redo'); } }),
        el('button', { id: 'ol-roads', cls: view.roads ? 'ol-on' : '', text: 'Roads (R)', onclick: function () { flip('roads'); } }),
        el('button', { id: 'ol-imagery', cls: view.imagery ? 'ol-on' : '', disabled: !ready, text: win.vintage + ' imagery (I)',
                       onclick: function () { flip('imagery'); } })
      ]),
      view.imagery ? null : el('div', { cls: 'ol-warn', text: 'Showing the 2025 basemap, not the vintage being labeled.' }),
      view.drawing ? el('p', { text: 'Click around whatever covers a road; Enter or a double click closes the polygon.' }) :
        view.polygon !== null && canEdit() ? el('p', { text: 'Drag the polygon or its corners; drag a small dot to add a corner; ' +
          'Shift+click a corner to remove it.' }) : null,
      savingText(),
      done ? el('div', { cls: 'ol-bar' }, [el('b', { text: '✓ Window done' }),
        el('button', { id: 'ol-reopen', disabled: !ready, text: 'Reopen to change it', onclick: reopenWindow })]) :
        el('div', { cls: 'ol-bar' }, [el('button', { id: 'ol-done', cls: 'ol-main', disabled: !canEdit(), text: 'Window done (W)',
          onclick: finishWindow })]),
      el('h2', { text: 'Roads' }),
      el('p', { cls: 'ol-dim', text: 'If the yellow outline does not match the real road, set its map outline first. ' +
        'Roads marked "leave out" do not affect the rates.' })
    ].concat(
      rows.length ? rows.map(rowCard) : [el('p', { cls: 'ol-dim', text: 'No roads in this window.' })],
      win.junctions.length ? [el('h2', { text: 'Intersections' })].concat(win.junctions.map(junctionCard)) : [],
      [el('h2', { text: 'Keys' }), el('div', { cls: 'ol-keys' }, KEYS.concat([['Ctrl+Z', 'undo; Ctrl+Shift+Z redoes']])
        .reduce(function (nodes, entry) { return nodes.concat([el('kbd', { text: entry[0] }), el('span', { text: entry[1] })]); }, []))]
    );
  }

  /* ---- start ---- */

  render();
  map.invalidateSize();
  loadOverview().then(function () {
    if (overview.next.length && overview.next[0].vintage !== filter.vintage) {
      filter.vintage = overview.next[0].vintage;
      drawWindows();
      render();
    }
    return request('/api/streets');
  }).then(function (streets) {
    var style = Object.assign(svg('ol-streets'), { interactive: false, style: { color: colors.road, weight: 1.5, fill: false } });
    streetLayers = { centerlines: L.geoJSON(streets.centerlines, style), junctions: L.geoJSON(streets.junctions, style) };
    applyStreets();
  }).catch(fail);
}
