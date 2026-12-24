# Real San José test window

One 10 x 10 block of level-21 tiles (about 150 m) in downtown San José, used by
`tests/integration/` and `tests/live/`. Rebuild with
`uv run python tests/fixtures/make_san_jose_imagery.py`.

| File | Source |
|---|---|
| `v2025/`, `v2026/` | City of San José `DPW_ImageryCached2025` / `2026`, re-encoded as JPEG quality 90 on the original WGS84 pixel grid |
| `streets.geojson` | City of San José `Streets` layer |
| `dem.tif` | USGS 3DEP elevation, NAVD88 meters (public domain) |

The City of San José provides its GIS data with this notice:

> Please be advised that the City of San José does not warrant the accuracy of the GIS (Geographic Information Systems)
> data. This data is provided to you as is, and you agree to use it at your own risk. The City makes no guarantees,
> representations or warranties of any kind, express or implied, arising by law or otherwise, including but not limited
> to, content, quality, accuracy, completeness, effectiveness, reliability, fitness for a particular purpose,
> usefulness, use or results to be obtained from this data, or that the data will be uninterrupted or error-free. By
> downloading this data, you agree that any use of, and reliance upon, the data will be at your sole discretion and
> risk, and you agree to take full responsibility therefor.
