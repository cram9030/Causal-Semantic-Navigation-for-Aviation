/*
 * Adds hand-labeled road occlusion to the feature map when the summary stage has written it:
 * `occlusion_layer.js` beside the page calls csnavOcclusionLayer(data). Without that file nothing happens.
 */
function csnavLoadOcclusionLayer(map, file) {
  window.csnavOcclusionLayer = function (data) {
    var overlays = {};
    Object.keys(data.vintages).sort().forEach(function (vintage) {
      var layers = data.vintages[vintage];
      function layer(features, fillOpacity) {
        return L.geoJSON({ type: 'FeatureCollection', features: features }, {
          style: function (feature) {
            var p = feature.properties;
            return { color: p.color, weight: 2, fill: p.fill !== false, fillOpacity: fillOpacity };
          },
          onEachFeature: function (feature, shape) {
            if (feature.properties.fill !== false) {
              shape.bindTooltip(feature.properties.info, { sticky: true }); // escaped where it was written
            }
          }
        });
      }
      overlays[vintage + ' occlusion states (' + layers.windows + ' windows)'] = layer(layers.outlines, 0.35);
      overlays[vintage + ' occlusion polygons (' + layers.polygons.length + ')'] = layer(layers.polygons, 0.2);
    });
    if (!Object.keys(overlays).length) {
      return;
    }
    L.control.layers(null, overlays, { collapsed: false, position: 'bottomright' }).addTo(map);
    var legend = L.control({ position: 'bottomright' });
    legend.onAdd = function () {
      var box = L.DomUtil.create('div', 'csnav-occlusion-legend');
      box.style.cssText = 'background:#fff;padding:4px 8px;border:1px solid #999;font:12px sans-serif;color:#222';
      box.textContent = 'Hand-labeled occlusion: ';
      Object.keys(data.colors).concat(['left out']).forEach(function (name) {
        var mark = L.DomUtil.create('span', '', box);
        mark.style.cssText = 'display:inline-block;width:10px;height:10px;margin:0 4px 0 8px;background:' +
          (data.colors[name] || data.left_out);
        box.appendChild(document.createTextNode(name));
      });
      return box;
    };
    legend.addTo(map);
  };
  var script = document.createElement('script');
  script.src = file;
  document.head.appendChild(script);
}
