#!/usr/bin/env python3
"""Start the occlusion labeling tool on this machine and print its address.

    uv run python scripts/label_occlusion.py --params params.yaml

Open the address in a browser; in the dev container, forward the port. Every
change is saved under ``occlusion_labels.labels_dir`` as it is made. Stop with
Ctrl+C. See docs/occlusion_labeling.md.
"""

from __future__ import annotations

import argparse
import sys
import threading
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from csnav.occlusion_labels.project import LabelingProject, NotReadyError  # noqa: E402
from csnav.occlusion_labels.server import LabelingApp, make_server, page_options  # noqa: E402
from csnav.viz.occlusion_labeler import labeler_page  # noqa: E402
from csnav.viz.window_imagery import encode_jpeg  # noqa: E402

HOST = "127.0.0.1"  # this machine only: the tool has no accounts and writes files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    parser.add_argument("--port", type=int, default=8765, help="0 picks a free port")
    args = parser.parse_args(argv)

    try:
        project = LabelingProject.load(args.params)
    except NotReadyError as exc:
        raise SystemExit(str(exc)) from exc
    print("reading the street rows of every window ...", flush=True)
    if not project.windows:
        raise SystemExit("no labeling windows: check occlusion_labels.aoi in params.yaml")
    app = LabelingApp(project, partial(encode_jpeg, quality=90))
    try:
        server = make_server(app, labeler_page(project.config.aoi, page_options(app)), HOST, args.port)
    except OSError as exc:
        raise SystemExit(f"cannot use port {args.port} ({exc.strerror}): pass another with --port") from exc
    threading.Thread(target=app.check_saved_labels, daemon=True).start()
    print(f"{len(project.windows)} windows in {', '.join(project.vintages)}; labels in {project.store.root}")
    print(f"open http://{HOST}:{server.server_address[1]}/   (Ctrl+C stops)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
