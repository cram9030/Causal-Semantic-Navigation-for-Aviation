Hand-made road occlusion labels, written by `scripts/label_occlusion.py`: one JSON file per window under
its vintage, second looks under `repeats/`, and `unavailable.json` (windows skipped for lack of imagery).

They cannot be regenerated, so commit them. They are evaluation data and never reach training. The format and
the rules are in `docs/occlusion_labeling.md`. This file also keeps the directory in git, which the DVC
stage `summarize_occlusion` depends on.
