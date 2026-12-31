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
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.occlusion_labels.project import LabelingProject, NotReadyError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--windows", type=int, required=True, help="windows to have ready, per hold-out vintage")
    parser.add_argument("--yes", action="store_true", help="download; without it only the estimate is printed")
    args = parser.parse_args(argv)

    try:
        project = LabelingProject.load(args.params)
    except NotReadyError as exc:
        raise SystemExit(str(exc)) from exc
    sampler, blocked, cfg = project.sampler(), project.unavailable(), project.config
    progress = sampler.progress(blocked)

    batches = []
    for vintage, imagery in project.imagery.items():
        needed = sampler.needed([g for g in progress if g.vintage == vintage], blocked, args.windows)
        todo = [(w.site, len(imagery.window(w.site).unfetched)) for _, w in needed]
        tiles = sum(n for _, n in todo)
        print(f"{vintage}: next {len(todo)} windows, {tiles} tiles to download, about "
              f"{tiles * cfg.tile_estimate_kb / 1000:.0f} MB on disk; {len(blocked[vintage])} windows have no usable imagery")  # fmt: skip
        batches.append((vintage, imagery, [site for site, n in todo if n]))
    if not args.yes:
        print("nothing downloaded: add --yes to fetch these")
        return 0
    for vintage, imagery, sites in batches:
        client = project.client(vintage)
        written = sum(imagery.fetch(client, site) for site in tqdm(sites, desc=vintage, unit="window"))
        unusable = imagery.unavailable(sites, cfg.min_window_coverage)
        print(f"{vintage}: wrote {written / 1e6:.0f} MB; {len(unusable)} of {len(sites)} windows have no usable imagery")
    project.store.record_unavailable(project.unavailable())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
