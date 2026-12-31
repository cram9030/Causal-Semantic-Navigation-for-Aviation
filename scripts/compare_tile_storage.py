#!/usr/bin/env python3
"""Compare GeoTIFF imagery, per-vintage labels and splits with native tiles, shared label sets and new splits.

For the one-time move to natively stored imagery (`csnav.data.imagery`) and
shared label sets (``ground_truth.label_sets``). It answers one question: does
the pipeline read exactly the same training and evaluation data as before? If
so, results made from the old data still hold and nothing has to be retrained.
It only reads; nothing is changed or deleted.

Three parts, each over **every** tile, one tile at a time:

* ``imagery`` - RGB pixels, shape and WGS84 transform of each old GeoTIFF
  against the native tile, both through `csnav.data.imagery.read_tile`. Also
  finds tiles that exist on one side only.
* ``labels`` - semantic and instance arrays, transform, tile address, bounds
  and segments of each vintage's old labels against the set it now names.
* ``splits`` - the records of the two split manifests by tile, ignoring order.
  New records noted ``no_imagery`` are counted apart: labels now cover the
  whole AOI, and such a tile is in no split.

A vintage in neither ``segmentation.train_vintages`` nor ``holdout_vintages``
(2011) is compared and reported, but does not decide the result: no model or
score depends on it.

Exits 0 if everything that counts matches, 1 if not. Example::

    uv run python scripts/compare_tile_storage.py \\
        --old-imagery-dir data/raw/dpw_imagery --old-labels-dir data/ground_truth_old \\
        --old-manifest data/segmentation/splits_old.jsonl \\
        --new-manifest data/segmentation/splits_new.jsonl \\
        --workers 8 --report out/tile_storage_comparison.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import partial
from itertools import groupby, islice, zip_longest
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.data.ground_truth.labels import PanopticLabel  # noqa: E402
from csnav.data.imagery import TILE_SUFFIXES, find_tile, read_tile  # noqa: E402
from csnav.segmentation.config import SegmentationParams, load_params  # noqa: E402

logger = logging.getLogger("compare_tile_storage")

PARTS = ("imagery", "labels", "splits")
CHUNK = 64  # tiles per task
EXAMPLES = 20  # tiles named per kind of difference
#: Outcomes that are not differences.
SAME = frozenset({"same", "new_without_imagery"})


def _stems(directory: Path, suffixes: tuple[str, ...]) -> Iterator[str]:
    """Tile stems in a directory, streamed; other files (``.part``, ``.missing``) are left out."""
    with os.scandir(directory) as entries:
        for entry in entries:
            stem, suffix = os.path.splitext(entry.name)
            if suffix in suffixes:
                yield stem


# ----------------------------------------------------------------------------- one tile


def compare_imagery(old_dir: Path, new_dir: Path, stem: str) -> tuple[str, dict[str, float]]:
    """``(outcome, measurements)`` of one old GeoTIFF; read times in seconds, differences in grey levels."""
    path = find_tile(new_dir, stem)
    if path is None:
        return "missing_in_new", {}
    start = time.perf_counter()
    old, old_transform = read_tile(old_dir / f"{stem}.tif")
    middle = time.perf_counter()
    new, new_transform = read_tile(path)
    seen = {"tiles_read": 1, "old_read_s": middle - start, "new_read_s": time.perf_counter() - middle}
    if old.shape != new.shape:
        return "shape_differs", seen
    if old_transform != new_transform:
        return "transform_differs", seen
    if not np.array_equal(old, new):
        diff = np.abs(old.astype(np.int16) - new)
        return "pixels_differ", {**seen, "max_difference": float(diff.max()), "max_changed_share": float((diff > 0).mean())}
    return "same", seen


def only_in_new(old_dir: Path, stem: str) -> tuple[str, dict[str, float]]:
    """Whether a native tile has an old GeoTIFF: one without would be new training data."""
    return ("same" if (old_dir / f"{stem}.tif").exists() else "missing_in_old"), {}


def compare_label(old_dir: Path, new_dir: Path, stem: str) -> tuple[str, dict[str, float]]:
    """``(outcome, {})`` of one old label. ``imagery_source`` and ``streets_source`` are not compared: they are paths."""
    new_raster, new_sidecar = new_dir / f"{stem}.tif", new_dir / f"{stem}.json"
    if not new_raster.exists() or not new_sidecar.exists():
        return "missing_in_new", {}
    old, new = PanopticLabel.load(old_dir / f"{stem}.tif"), PanopticLabel.load(new_raster)
    if old.semantic.shape != new.semantic.shape:
        return "shape_differs", {}
    if old.transform != new.transform or old.crs != new.crs:
        return "transform_differs", {}
    if not np.array_equal(old.semantic, new.semantic):
        return "semantic_differs", {}
    if not np.array_equal(old.instance, new.instance):
        return "instance_differs", {}
    if old.segments != new.segments:
        return "segments_differ", {}
    return ("same" if old.tile == new.tile else "bounds_differ"), {}


# ----------------------------------------------------------------------------- all tiles


class Tally:
    """Outcome counts, a few example tiles per difference, and the measurements of one comparison."""

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.examples: dict[str, list[str]] = {}
        self.measured: dict[str, float] = {}

    def add(self, stem: str, outcome: str, measured: dict[str, float] | None = None) -> None:
        self.counts[outcome] += 1
        if outcome not in SAME and len(self.examples.setdefault(outcome, [])) < EXAMPLES:
            self.examples[outcome].append(stem)
        for key, value in (measured or {}).items():
            merge = max if key.startswith("max_") else float.__add__
            self.measured[key] = merge(self.measured.get(key, 0.0), float(value))

    @property
    def matches(self) -> bool:
        """At least one tile compared, and none different."""
        return self.counts["same"] > 0 and not self.counts.keys() - SAME

    def to_dict(self) -> dict:
        """For the report; read times become a mean per tile (milliseconds)."""
        measured = dict(self.measured)
        if tiles := measured.pop("tiles_read", 0):
            for key in ("old_read_s", "new_read_s"):
                measured[key.replace("_s", "_ms_per_tile")] = 1000 * measured.pop(key) / tiles
        return {"matches": self.matches, "counts": dict(self.counts), "examples": self.examples, **measured}


def _run_chunk(compare: Callable, stems: list[str]) -> list[tuple[str, str, dict[str, float]]]:
    out = []
    for stem in stems:
        try:
            out.append((stem, *compare(stem)))
        except Exception as exc:  # noqa: BLE001 - an unreadable tile is a finding, not the end of the run
            out.append((stem, "unreadable", {}))
            logger.warning("%s: %s", stem, exc)
    return out


def _compare_all(compare: Callable, stems: Iterable[str], tally: Tally, workers: int, title: str) -> None:
    """Run ``compare(stem)`` over a stream of tiles, taking them only as fast as they are compared."""
    stems = iter(stems)
    chunks = iter(lambda: list(islice(stems, CHUNK)), [])
    with tqdm(desc=title, unit="tile", leave=False) as progress:

        def take(results) -> None:
            for result in results:
                tally.add(*result)
            progress.update(len(results))

        if workers <= 1:
            for chunk in chunks:
                take(_run_chunk(compare, chunk))
            return
        with ProcessPoolExecutor(workers) as pool:
            pending = {pool.submit(_run_chunk, compare, c) for c in islice(chunks, 4 * workers)}
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                pending |= {pool.submit(_run_chunk, compare, c) for c in islice(chunks, len(done))}
                for future in done:
                    take(future.result())


def _by_vintage(manifest: Path) -> Iterator[tuple[str, dict[str, tuple[bytes, str]]]]:
    """``(vintage, {stem: (digest of the record, note)})``, one vintage in memory at a time."""

    def records() -> Iterator[dict]:
        with manifest.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)

    for vintage, group in groupby(records(), key=lambda r: r["vintage"]):
        yield vintage, {
            r["stem"]: (hashlib.sha256(json.dumps(r, sort_keys=True).encode()).digest()[:16], r.get("note", "")) for r in group
        }


def compare_splits(old_manifest: Path, new_manifest: Path) -> dict[str, Tally]:
    """Per vintage, the records of two split manifests compared by tile, in any order."""
    out: dict[str, Tally] = {}
    nothing = (None, {})
    for (old_vintage, old), (new_vintage, new) in zip_longest(
        _by_vintage(old_manifest), _by_vintage(new_manifest), fillvalue=nothing
    ):
        if old_vintage != new_vintage or old_vintage in out:
            raise SystemExit(f"the manifests list vintages in different orders ({old_vintage!r} against {new_vintage!r}): "
                             "write both with make_splits and the same params.yaml")  # fmt: skip
        tally = out[old_vintage] = Tally()
        for stem, (digest, _) in old.items():
            tally.add(stem, "missing_in_new" if stem not in new else "same" if new[stem][0] == digest else "record_differs")
        for stem, (_, note) in new.items():
            if stem not in old:
                tally.add(stem, "new_without_imagery" if note == "no_imagery" else "missing_in_old")
    return out


def _sha256(path: Path) -> str:
    with path.open("rb") as fh:
        digest = hashlib.sha256()
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compare(params: SegmentationParams, args: argparse.Namespace) -> dict:
    """The whole report; see the module docstring."""
    report: dict = {part: {} for part in args.parts}
    for key in args.vintages or params.vintages:
        spec = params.vintages[key]
        if "imagery" in args.parts:
            tally, old = Tally(), args.old_imagery_dir / spec.imagery_dir.name
            if old.is_dir() and spec.imagery_dir.is_dir():
                _compare_all(partial(compare_imagery, old, spec.imagery_dir), _stems(old, (".tif",)), tally, args.workers,
                             f"imagery {key}")  # fmt: skip
                extra = Tally()
                _compare_all(partial(only_in_new, old), _stems(spec.imagery_dir, TILE_SUFFIXES), extra, 1, f"new tiles {key}")
                del extra.counts["same"]
                tally.counts += extra.counts
                tally.examples |= extra.examples
            report["imagery"][key] = tally.to_dict()
        if "labels" in args.parts:
            tally, old = Tally(), args.old_labels_dir / key
            if old.is_dir() and spec.labels_dir.is_dir():
                _compare_all(partial(compare_label, old, spec.labels_dir), _stems(old, (".tif",)), tally, args.workers,
                             f"labels {key}")  # fmt: skip
            report["labels"][key] = tally.to_dict()
    if "splits" in args.parts:
        found = compare_splits(args.old_manifest, args.new_manifest)
        report["splits"] = {key: found.get(key, Tally()).to_dict() for key in args.vintages or params.vintages}
        report["split_manifest_bytes_identical"] = _sha256(args.old_manifest) == _sha256(args.new_manifest)
    counted = {*params.plan.train, *params.plan.holdout}
    report["counted_vintages"] = [k for k in args.vintages or params.vintages if k in counted]
    report["matches"] = bool(report["counted_vintages"]) and all(
        report[part][key]["matches"] for part in args.parts for key in report["counted_vintages"]
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--params", type=Path, default=Path("params.yaml"), help="names the vintages, native imagery and label sets")
    parser.add_argument("--old-imagery-dir", type=Path, default=Path("data/raw/dpw_imagery"), help="GeoTIFFs, one folder per service")
    parser.add_argument("--old-labels-dir", type=Path, default=Path("data/ground_truth_old"), help="labels, one folder per vintage")
    parser.add_argument("--old-manifest", type=Path, default=Path("data/segmentation/splits_old.jsonl"))
    parser.add_argument("--new-manifest", type=Path, default=Path("data/segmentation/splits_new.jsonl"))
    parser.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--vintages", nargs="+", default=None, help="keys of ground_truth.vintages (default: all)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes (default: one per CPU)")
    parser.add_argument("--report", type=Path, default=None, help="write the full report here as JSON")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    report = compare(load_params(args.params), args)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for part in args.parts:
        for key, result in report[part].items():
            verdict = "same" if result["matches"] else "DIFFERS" if result["counts"] else "NOTHING TO COMPARE"
            note = "" if key in report["counted_vintages"] else "  (not used by training or scoring)"
            print(f"{part:8} {key:8} {verdict:18} {result['counts']}{note}")
    if "splits" in args.parts:
        print("split manifest: " + ("byte-identical" if report["split_manifest_bytes_identical"] else "not byte-identical"))
    print("RESULT: " + ("everything that counts matches" if report["matches"] else "NOT the same: do not record it with dvc commit"))
    return 0 if report["matches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
