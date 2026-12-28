"""The occlusion labeling page: the project's basemap with a side panel, driven by ``static/occlusion_labeler.js``.

The page holds no labels or window imagery; it asks the local server
(`csnav.occlusion_labels.server`) for one window at a time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from branca.element import MacroElement, Template

from csnav.viz.style import LANDMARK_COLOR
from csnav.viz.window_imagery import deep_zoom_map
from csnav.viz.window_selector import _js_string as js_literal

# These colors live here, not in `csnav.viz.style`: segmentation training depends on that file, and an
# edit there makes DVC want to train again.
#: Outline of a CSJ road, the road being looked at, a drawn polygon.
OCCLUSION_ROAD_COLOR = LANDMARK_COLOR
OCCLUSION_SELECTED_COLOR = "#00E5FF"
OCCLUSION_POLYGON_COLOR = "#E040FB"

#: How much of a road is covered. Always shown with the word, never as color alone.
OCCLUSION_STATE_COLORS = {"clear": "#009E73", "partial": "#E69F00", "hidden": "#D55E00"}

#: A labeling window's status. Always shown with a symbol or the word as well.
WINDOW_STATUS_COLORS = {"to do": "#FFFFFF", "started": "#E69F00", "done": "#009E73", "skipped": "#999999"}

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
