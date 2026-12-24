"""Generate the Phase 3 DAG figures for docs/phase3_feature_extraction_plan.md.

Static documentation figures, laid out by hand (fixed coordinates, orthogonal
edges) because auto-layout produced unreadable crossings. Not part of the
csnav package: the interactive V1/V2 DAG views are built separately in
csnav.viz. Rerun after editing:

    python docs/figures/make_phase3_dag_figures.py

Writes phase3_slice_dag.svg and phase3_chain_dag.svg next to this file.
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

STYLES = {
    "det": ("#dbeafe", "#1d4ed8", ""),
    "fit": ("#fde68a", "#b45309", ""),
    "ext": ("#f1f5f9", "#64748b", ""),
    "out": ("#dcfce7", "#15803d", ""),
    "latent": ("#ffffff", "#64748b", 'stroke-dasharray="6 4"'),
    "focus": ("#dbeafe", "#1d4ed8", ""),
}


def rich(text: str) -> str:
    """Escape XML and turn ``_{...}`` into a subscript tspan."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(
        r"_\{([^}]*)\}",
        r'<tspan baseline-shift="sub" font-size="72%">\1</tspan>',
        text,
    )


class Svg:
    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.parts: list[str] = []

    def box(self, x, y, w, h, kind, title, lines=(), tag=None):
        fill, stroke, extra = STYLES[kind]
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{3 if kind == "focus" else 1.6}" {extra}/>'
        )
        rows = [("title", title)] + [("line", l) for l in lines] + ([("tag", tag)] if tag else [])
        step = 19
        top = y + h / 2 - (len(rows) - 1) * step / 2 + 5
        for i, (role, text) in enumerate(rows):
            weight = 'font-weight="700"' if role == "title" else ""
            style = 'font-style="italic" fill="#475569"' if role == "tag" else 'fill="#0f172a"'
            size = 15 if role == "title" else 13.5
            self.parts.append(
                f'<text x="{x + w / 2}" y="{top + i * step}" text-anchor="middle" '
                f'font-size="{size}" {weight} {style}>{rich(text)}</text>'
            )

    def path(self, d, dashed=False, arrow=True):
        dash = 'stroke-dasharray="6 4"' if dashed else ""
        end = 'marker-end="url(#arrow)"' if arrow else ""
        self.parts.append(f'<path d="{d}" fill="none" stroke="#334155" stroke-width="1.6" {dash} {end}/>')

    def dot(self, x, y):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="#334155"/>')

    def label(self, x, y, text, anchor="middle"):
        self.parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="13" fill="#334155" '
            f'paint-order="stroke" stroke="#ffffff" stroke-width="4">{rich(text)}</text>'
        )

    def frame(self, x, y, w, h, title):
        self.parts.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="#fefce8" '
            f'stroke="#ca8a04" stroke-width="1.4" stroke-dasharray="8 5"/>'
        )
        self.parts.append(f'<text x="{x + 14}" y="{y + 22}" font-size="15" font-weight="700" fill="#854d0e">{rich(title)}</text>')

    def write(self, path: Path) -> None:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" font-family="Helvetica, Arial, sans-serif">'
            '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" '
            'markerHeight="8" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#334155"/>'
            '</marker></defs>'
            f'<rect width="{self.width}" height="{self.height}" fill="#ffffff"/>'
        )
        path.write_text(head + "".join(self.parts) + "</svg>\n", encoding="utf-8")


def legend(s: Svg, x: int, y: int) -> None:
    items = [
        ("det", "deterministic node (not fitted)"),
        ("fit", "fitted node (DoWhy-GCM mechanisms)"),
        ("ext", "root / exogenous input"),
        ("out", "slice output"),
        ("latent", "latent (known only in simulation)"),
    ]
    for i, (kind, text) in enumerate(items):
        fill, stroke, extra = STYLES[kind]
        xi = x + i * 300
        s.parts.append(f'<rect x="{xi}" y="{y}" width="26" height="18" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.6" {extra}/>')
        s.parts.append(f'<text x="{xi + 34}" y="{y + 14}" font-size="13.5" fill="#0f172a">{text}</text>')


def slice_dag() -> None:
    s = Svg(2110, 860)
    s.frame(240, 60, 1640, 720, "Slice t: slice-local SCM")

    # Inputs from outside the slice, and roots inside it.
    s.box(20, 295, 190, 70, "ext", "From slice t-1", ["x_{t-1}, P_{t-1}, I_{t-1}"])
    s.box(410, 110, 190, 65, "ext", "Δt, attitude a_{t}", ["(AHRS, known)"])
    s.box(620, 110, 190, 65, "ext", "Pinned manifest M_{w}", ["roads, FOCWIDTH, junctions"])
    s.box(960, 110, 220, 65, "ext", "Phase 2 noise priors", ["P_{D}, λ_{FP}, class swap"])
    s.box(730, 685, 220, 70, "latent", "True state x_{t}", ["(known only in simulation)"])
    s.box(1000, 690, 180, 60, "ext", "Camera image 𝓘_{t}")

    # The five slice nodes.
    s.box(310, 285, 240, 90, "det", "N1 Predict", ["x̂_{t}, Σ̂_{t}, arc length s_{t}"], "deterministic")
    s.box(620, 285, 240, 90, "det", "N2 Possible roads", ["C_{t} = M_{w} ∩ FOV⁺(x̂_{t})"], "deterministic lookup")
    s.box(940, 285, 260, 90, "fit", "N4 Match / identity", ["π_{d,k};  K-best θ with P(θ | f)"], "fitted GCM mechanisms")
    s.box(1280, 280, 280, 100, "det", "N5 Localization reconstruction",
          ["= Posterior x(t)", "per-hypothesis solve x̃_{θ}, weights w_{θ}"], "deterministic")
    s.box(940, 530, 300, 90, "det", "N3 Features", ["Mask2Former + extraction → f_{t}, u_{d}"], "px → m uses ĥ_{t}")

    # Outputs.
    s.box(1630, 245, 220, 70, "out", "State output", ["x_{t}, P_{t}  (WGS84)"])
    s.box(1630, 345, 220, 70, "out", "Integrity output", ["I_{t} ∈ {0, 1};  P_{CA}, PL_{t}"])
    s.box(1920, 300, 170, 60, "ext", "To slice t+1", ["(into N1)"])

    # Main spine.
    s.path("M210,330 L310,330")
    s.path("M500,175 L500,285")
    s.path("M710,175 L710,285")
    s.path("M1070,175 L1070,285")
    s.path("M550,330 L620,330")
    s.label(585, 320, "x̂, Σ̂")
    s.path("M860,330 L940,330")
    s.label(900, 320, "C_{t}")
    s.path("M1200,330 L1280,330")
    s.label(1240, 320, "θ, P(θ|f)")

    # N2 -> N5: known geometry of the candidates, routed over the top.
    s.path("M845,285 L845,88 L1330,88 L1330,280")
    s.label(1090, 82, "known geometry of C_{t}  (centerlines, junction points)")

    # Prediction bus under the row: N1 -> N3, N4, N5.  Hop where N3 -> N4 crosses it.
    s.path("M430,375 L430,445 L1052,445 A8,8 0 0 1 1068,445 L1360,445 L1360,380")
    s.path("M1180,445 L1180,375")
    s.path("M970,445 L970,530")
    s.dot(1180, 445)
    s.dot(970, 445)
    s.label(700, 437, "prediction bus: x̂_{t}, Σ̂_{t}, a_{t}")
    s.label(975, 492, "ĥ, x̂, a", anchor="start")

    # N3 -> N4 (features) and N3 -> N5 (pixel observations).
    s.path("M1060,530 L1060,375")
    s.label(1066, 500, "features f_{d}", anchor="start")
    s.path("M1240,575 L1470,575 L1470,380")
    s.label(1360, 567, "pixel obs u_{d}")

    # Image chain.
    s.path("M950,720 L1000,720", dashed=True)
    s.path("M1090,690 L1090,620")

    # Outputs.
    s.path("M1560,330 L1595,330 L1595,280 L1630,280")
    s.path("M1595,330 L1595,380 L1630,380")
    s.dot(1595, 330)
    s.path("M1850,280 L1885,280 L1885,330 L1920,330")
    s.path("M1850,380 L1885,380 L1885,330")

    legend(s, 240, 815)
    s.write(HERE / "phase3_slice_dag.svg")


def chain_dag() -> None:
    s = Svg(1900, 340)
    y, h = 60, 90
    nodes = [
        (20, 160, "ext", "x_{t-2}, P, I", []),
        (230, 190, "ext", "Slice t-1", ["N1 → N5"]),
        (470, 210, "fit", "x_{t-1}, P_{t-1}, I_{t-1}", ["Markov blanket"]),
        (730, 190, "focus", "Slice t", ["N1 → N5"]),
        (970, 210, "fit", "x_{t}, P_{t}, I_{t}", ["Markov blanket"]),
        (1230, 190, "ext", "Slice t+1", ["N1 → N5"]),
        (1470, 180, "ext", "x_{t+1}, P, I", []),
        (1700, 120, "ext", "…", []),
    ]
    for x, w, kind, title, lines in nodes:
        s.box(x, y, w, h, kind, title, lines)
    for (x, w, *_), (nx, *_) in zip(nodes, nodes[1:]):
        s.path(f"M{x + w},{y + h / 2} L{nx},{y + h / 2}")

    for cx, image, manifest, kind in (
        (325, "image 𝓘_{t-1}", "manifest M_{w}", "ext"),
        (825, "image 𝓘_{t}", "manifest M_{w}", "ext"),
        (1325, "image 𝓘_{t+1}", "manifest M_{w+1}", "ext"),
    ):
        s.box(cx - 165, 215, 150, 55, kind, image)
        s.box(cx + 15, 215, 160, 55, kind, manifest)
        s.path(f"M{cx - 90},215 L{cx - 90},190 L{cx - 30},190 L{cx - 30},{y + h}")
        s.path(f"M{cx + 95},215 L{cx + 95},190 L{cx + 30},190 L{cx + 30},{y + h}")
    s.label(1425, 295, "window switch: next pinned manifest")
    s.label(
        825, 320,
        "Given x_{t-1} and x_{t}, the inside of slice t is d-separated from every other slice.",
    )
    s.write(HERE / "phase3_chain_dag.svg")


if __name__ == "__main__":
    slice_dag()
    chain_dag()
