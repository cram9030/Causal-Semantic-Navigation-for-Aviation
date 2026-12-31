#!/usr/bin/env python3
"""Summarize the hand-made occlusion labels, and write the layer the V5 feature map shows them in.

    uv run dvc repro summarize_occlusion

Writes ``occlusion_summary.json`` (`csnav.occlusion_labels.summary`) and
``occlusion_layer.js`` next to ``feature_map.html``. Only finished windows are
used. Before any window is labeled both are written empty.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.occlusion_labels.config import OcclusionLabelConfig  # noqa: E402
from csnav.occlusion_labels.project import LabelingProject, NotReadyError  # noqa: E402
from csnav.occlusion_labels.storage import LabelStore  # noqa: E402
from csnav.occlusion_labels.summary import empty_summary, summarize  # noqa: E402
from csnav.viz.occlusion_layer import LAYER_FILE, occlusion_layer_script  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    raw = yaml.safe_load(args.params.read_text(encoding="utf-8"))
    config = OcclusionLabelConfig.from_params(raw["occlusion_labels"])
    if not LabelStore(args.params.resolve().parent / config.labels_dir).is_empty():
        try:
            project = LabelingProject.load(args.params)
        except NotReadyError as exc:
            raise SystemExit(str(exc)) from exc
        summary = summarize(project)
        labels = (label for vintage in project.vintages for label in project.store.iter(vintage))
    else:
        print("no occlusion labels yet: writing an empty summary")
        summary, labels = empty_summary(config), iter(())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / LAYER_FILE).write_text(occlusion_layer_script(labels, config), encoding="utf-8")
    (args.out_dir / "occlusion_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for vintage, windows in summary["windows"].items():
        print(f"{vintage}: {windows['done']} windows done, {windows['started']} started, {windows['no_imagery']} without imagery")
        if windows["streets_changed_since"]:
            print(f"  warning: the streets of {windows['streets_changed_since']} of them have changed since; open them in the page")
        for name, group in summary["groups"][vintage].items():
            if group["rates"]:
                rates = ", ".join(f"{s} {r['mean']:.0%} ({r['low']:.0%}-{r['high']:.0%})" for s, r in group["rates"].items())
                print(f"  {name}: {rates}; +-{100 * group['half_width']:.0f} points from {sum(group['rows'].values())} rows"
                      + ("; target reached" if group.get("target_reached") else ""))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
