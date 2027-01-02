"""A page that draws the causal graph files of ``configs/slice_graphs/`` and how one differs from another.

Nodes and edges are those `GraphSpec.load` gives the solver, not a copy of them.
What a node is, and its group, is read from the comments of the file that lists
the nodes, so a definition is written once. Kinds of node are drawn, not a
slice's copies of them.

No coordinates or units, except standard deviations of the map (meters).
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from csnav.causal_model.scm.model import GraphSpec

_STATIC = Path(__file__).resolve().parent / "static"
_LISTED = re.compile(r"^  - (\w+)\s*(?:#\s*(.*))?$")
_HEADING = re.compile(r"^  # (.+)$")


def _plain(comment: str) -> str:
    """The code's words for a landmark in the user's: a row is a CSJ ID."""
    return re.sub(r"\brow(s?)\b", r"CSJ ID\1", comment)


def describe(path: str | Path) -> str:
    """The comment at the top of a graph file, in one line."""
    lines = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(line.lstrip("# ").rstrip())
    return _plain(" ".join(lines))


def definitions(path: str | Path) -> dict[str, dict[str, str]]:
    """Per kind of node, ``about`` (its comment) and ``group`` (the comment line above its block), from the file that lists the nodes."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if "extends" in (raw := yaml.safe_load(text)):
        return definitions(path.with_name(f"{raw['extends']}.yaml"))
    out, group, inside = {}, "", False
    for line in text.splitlines():
        if re.match(r"^\w+:", line):
            inside = line.startswith("nodes:")
        elif inside and (heading := _HEADING.match(line)):
            group = heading[1]
        elif inside and (node := _LISTED.match(line)):
            out[node[1]] = {"about": _plain(node[2] or ""), "group": group}
    return out


def graph_data(path: str | Path, refused: str | None = None) -> dict[str, Any]:
    """One graph file as the page needs it. ``refused``: why the solver does not accept it, if so."""
    spec, known = GraphSpec.load(path), definitions(path)
    return {
        "name": spec.name, "about": describe(path), "refused": refused, "one_street": spec.one_street, "map_sigma_m": dict(spec.map_sigma_m),
        "nodes": {n: known.get(n, {"about": "", "group": ""}) for n in sorted(spec.nodes)}, "edges": sorted(spec.edges),
    }  # fmt: skip


def build_page(paths: Sequence[str | Path], refused: Mapping[str, str] | None = None) -> str:
    """The page as HTML. The first graph is the one the others are compared with at first. ``refused``: reasons by graph name."""
    if not paths:
        raise ValueError("no graph files to show")
    graphs = [graph_data(p, (refused or {}).get(Path(p).stem)) for p in paths]
    parts = {
        "STYLE": "".join((_STATIC / f).read_text(encoding="utf-8") for f in ("slice_inspector.css", "graph_preview.css")),
        "SCRIPT": (_STATIC / "graph_preview.js").read_text(encoding="utf-8"),
        "FOLDER": html.escape(Path(paths[0]).parent.name),
        "DATA": json.dumps(graphs, separators=(",", ":"), allow_nan=False).replace("</", "<\\/"),
    }
    page = (_STATIC / "graph_preview.html").read_text(encoding="utf-8")
    for key, value in parts.items():  # DATA last
        page = page.replace(f"{{{{{key}}}}}", value)
    return page
