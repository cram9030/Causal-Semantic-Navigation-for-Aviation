#!/usr/bin/env python3
"""Download imagery for the next windows to label, after showing how much that is.

Design: ``docs/occlusion_labeling.md`` §2. Takes the next ``--windows`` windows
the unfinished groups need in each hold-out vintage, prints the estimated
size and stops; ``--yes`` downloads them. Tiles already on disk are reused, and
the run can be interrupted and repeated.

Example::

    uv run python scripts/fetch_occlusion_imagery.py --params params.yaml --windows 20
    uv run python scripts/fetch_occlusion_imagery.py --params params.yaml --windows 20 --yes
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.data.arcgis.catalog import ArcGISCatalog  # noqa: E402
from csnav.data.arcgis.client import ArcGISTileClient  # noqa: E402
from csnav.data.arcgis.models import ServiceRef  # noqa: E402
from csnav.data.arcgis.streets import segments_from_geojson  # noqa: E402
from csnav.data.street_topology import StreetRules  # noqa: E402
from csnav.occlusion_labels.config import OcclusionLabelConfig  # noqa: E402
from csnav.occlusion_labels.rows import StreetIndex  # noqa: E402
from csnav.occlusion_labels.sampler import Sampler, plan_windows  # noqa: E402
from csnav.occlusion_labels.storage import LabelStore  # noqa: E402
from csnav.occlusion_labels.tiles import LabelImagery  # noqa: E402
from csnav.segmentation.config import load_params  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--windows", type=int, required=True, help="windows to have ready, per hold-out vintage")
    parser.add_argument("--yes", action="store_true", help="download; without it only the estimate is printed")
    args = parser.parse_args(argv)

    raw = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    root = args.params.resolve().parent
    seg = load_params(args.params)
    cfg = OcclusionLabelConfig.from_params(raw["occlusion_labels"])
    streets = root / cfg.streets
    if not streets.exists():
        raise SystemExit(f"{streets} not found: run scripts/count_occlusion_groups.py --fetch-streets first")
    if cfg.width_class_edges_m is None:
        raise SystemExit("set occlusion_labels.width_class_edges_m in params.yaml first")
    index = StreetIndex(segments_from_geojson(json.loads(streets.read_text(encoding="utf-8"))))
    windows = plan_windows(cfg, seg.split, index, StreetRules.from_params(raw["ground_truth"]))
    store = LabelStore(root / cfg.labels_dir)

    batches = []
    for vintage in seg.plan.holdout:
        existing = root / seg.vintages[vintage].imagery_dir
        imagery = LabelImagery(existing, root / cfg.imagery_dir / existing.name, seg.split.canonical_level)
        blocked = {w.site.block for w in windows if imagery.window(w.site).usable(cfg.min_window_coverage) is False}
        sampler = Sampler(cfg, windows, [vintage], store.load)
        needed = sampler.needed(sampler.progress({vintage: blocked}), {vintage: blocked}, args.windows)
        todo = [(w.site, len(imagery.window(w.site).unfetched)) for _, w in needed]
        tiles = sum(n for _, n in todo)
        print(f"{vintage}: next {len(todo)} windows, {tiles} tiles to download, "
              f"about {tiles * cfg.tile_estimate_kb / 1000:.0f} MB on disk; {len(blocked)} windows have no usable imagery")  # fmt: skip
        batches.append((existing.name, imagery, [site for site, n in todo if n]))
    if not args.yes:
        print("nothing downloaded: add --yes to fetch these")
        return 0
    for name, imagery, sites in batches:
        client = ArcGISTileClient(ArcGISCatalog(raw["imagery"]["base_url"]).service_rest_url(
            ServiceRef("Imagery", name, "MapServer")))  # fmt: skip
        written = sum(imagery.fetch(client, site) for site in tqdm(sites, desc=name, unit="window"))
        unusable = sum(imagery.window(site).usable(cfg.min_window_coverage) is False for site in sites)
        print(f"{name}: wrote {written / 1e6:.0f} MB; {unusable} of {len(sites)} windows have no usable imagery")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
