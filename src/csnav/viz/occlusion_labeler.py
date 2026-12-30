"""The occlusion labeling page: the project's basemap with a side panel, driven by ``static/occlusion_labeler.js``.

The page holds no labels or window imagery; it asks the local server
(`csnav.occlusion_labels.server`) for one window at a time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from branca.element import MacroElement, Template

from csnav.viz.occlusion_layer import (
    OCCLUSION_POLYGON_COLOR,
    OCCLUSION_ROAD_COLOR,
    OCCLUSION_SELECTED_COLOR,
    OCCLUSION_STATE_COLORS,
    WINDOW_STATUS_COLORS,
)
from csnav.viz.window_imagery import deep_zoom_map
from csnav.viz.window_selector import _js_string as js_literal

_STATIC = Path(__file__).parent / "static"


class _Labeler(MacroElement):
    """The page's script, started once the map and its basemaps are declared."""

    _template = Template(
        """
        {% macro header(this, kwargs) %}<style>{{ this.css }}</style>{% endmacro %}
        {% macro script(this, kwargs) %}
            {{ this.script }}
            csnavOcclusionLabeler({{ this._parent.get_name() }}, {{ this.options }});
        {% endmacro %}
        """
    )

    def __init__(self, options: dict[str, Any]) -> None:
        super().__init__()
        self._name = "OcclusionLabeler"
        self.options = js_literal(options)
        self.css = (_STATIC / "occlusion_labeler.css").read_text(encoding="utf-8")
        self.script = (_STATIC / "occlusion_labeler.js").read_text(encoding="utf-8")


def labeler_page(aoi: tuple[float, float, float, float], options: dict[str, Any]) -> str:
    """The page's HTML. ``aoi`` is WGS84 degrees ``(min_lon, min_lat, max_lon, max_lat)``; ``options`` is JSON-like."""
    import folium

    xmin, ymin, xmax, ymax = aoi
    fmap = deep_zoom_map(((ymin + ymax) / 2, (xmin + xmax) / 2), zoom=14)
    folium.LayerControl(collapsed=True, position="topright").add_to(fmap)
    fmap.fit_bounds([[ymin, xmin], [ymax, xmax]])
    colors = {"road": OCCLUSION_ROAD_COLOR, "selected": OCCLUSION_SELECTED_COLOR, "polygon": OCCLUSION_POLYGON_COLOR,
              "states": OCCLUSION_STATE_COLORS, "statuses": WINDOW_STATUS_COLORS}  # fmt: skip
    root = fmap.get_root()
    root.header.add_child(folium.Element("<title>Occlusion labeling</title>"))
    root.html.add_child(folium.Element('<div id="ol-panel"></div>'))
    fmap.add_child(_Labeler({**options, "colors": colors}))
    return root.render()
