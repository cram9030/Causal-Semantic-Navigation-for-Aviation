"""The slice's causal diagram, defined once (`docs/phase3_n4_design.md` §2).

`SLICE_DAG` holds the nodes and edges. Everything that shows or uses the
diagram takes it from here: the Mermaid blocks in the README and the design
note (`to_mermaid`; a test fails if they differ), the slice trace
(`csnav.causal_model.trace` files each value under its node) and the slice
inspector (`csnav.viz.slice_inspector`).

A node stands for one copy per slice, per street ``g``, per CSJ row ``k`` or per
intersection ``j`` (its ``plate``). Rows reach each other through the street
they are part of, the intersections where they meet and the position they share.

Symbols are written with ``_{...}`` for a subscript. In it, ``t`` is the slice,
``g`` the street, ``k`` the row and ``j`` the intersection; the inspector puts the actual ones in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import networkx as nx

#: What a node is. ``world``: exists whether or not we look. ``hidden``: part of the world we solve for.
#: ``noise``: a random cause. ``computed``: worked out by the software. ``state``: the position estimate.
KINDS = ("world", "hidden", "noise", "computed", "state")
#: What a node has one copy of, and how the drawings call it.
PLATES = {"slice": "", "street": "for each street g", "row": "for each CSJ row k", "junction": "for each intersection j"}


@dataclass(frozen=True)
class NodeSpec:
    """One node: its ``symbol`` and ``label``, ``kind`` (`KINDS`), ``plate`` (`PLATES`) and the ``mechanism`` that sets it."""

    id: str
    symbol: str
    label: str
    kind: str
    plate: str
    mechanism: str


#: The estimates measured on the mask, and the nodes that are causes of each of them.
HUBS = (
    (("Label", "presence", "pred"), ("loc_hat", "FoC_hat", "bearing_hat")),
    (("Label", "presence_j", "pred"), ("center_hat", "legs_hat", "radius_hat")),
)

_NODES = (
    NodeSpec("prev", "x̂_{t-1|t-1}", "Updated State", "state", "slice", "The previous slice's answer."),
    NodeSpec("pred", "x̂_{t|t-1}", "Predicted State", "state", "slice",
             "N1. The previous state moved by the planned velocity times the time between slices. Its uncertainty is the tube."),
    NodeSpec("noise_x", "w_{t}", "Motion Noise", "noise", "slice", "Wind and piloting: why the aircraft is not where N1 says."),
    NodeSpec("xprev", "x_{t-1}", "True State", "world", "slice", "The true position in the previous slice."),
    NodeSpec("x", "x_{t}", "True State", "hidden", "slice", "The true position. Hidden: this is what the update estimates."),
    NodeSpec("attitude", "a_{t}", "Attitude, ground", "world", "slice", "Known inputs: roll, pitch, yaw and the terrain height."),
    NodeSpec("FoV", "F_{t}", "FoV", "world", "slice", "The ground the camera really sees, from the true state and the attitude."),
    NodeSpec("Image", "", "Image", "world", "slice", "The camera frame."),
    NodeSpec("noise_L", "ε_{L,t}", "Label Noise", "noise", "slice", "Segmentation errors: what is missed, seen in part, or false."),
    NodeSpec("Label", "D_{t}", "Label", "computed", "slice", "The segmenter's masks: the detections."),
    NodeSpec("hat_FoV", "F̂_{t}", "FoV Estimate", "computed", "slice",
             "N2. The footprint seen from the predicted state, widened by the tube."),
    NodeSpec("street", "g", "Street", "world", "street", "A named street. Its CSJ rows are its blocks."),
    NodeSpec("street_state", "V_{g}", "Street Condition", "hidden", "street",
             "What the street's rows have in common: mostly clear, partly covered or hidden, or not there as mapped. Solved for."),
    NodeSpec("street_hat_prev", "V̂_{g,t-1}", "Street State", "computed", "street", "What the previous slice knew of the street."),
    NodeSpec("street_hat", "V̂_{g,t}", "Street State", "computed", "street",
             "P(each condition), from every row of the street in view. A row seen here raises the confidence in the street's other rows."),
    NodeSpec("segment", "k", "CSJ Row", "world", "row", "One row of the pinned manifest: the landmark."),
    NodeSpec("occ_prev", "O_{k,t-1}", "Row Occlusion", "world", "row", "How much of the row was hidden in the previous slice."),
    NodeSpec("noise_O", "c_{k,t}", "Occlusion Change", "noise", "row",
             "Whether the row's occlusion changed since the previous slice. If it did, it is drawn afresh, given its street and its width."),
    NodeSpec("occ", "O_{k,t}", "Row Occlusion", "hidden", "row", "The row is clear, partly covered or hidden, or not there as mapped. Often the same as its street. Solved for."),
    NodeSpec("occ_hat_prev", "Ô_{k,t-1}", "Row State", "computed", "row", "What the previous slice found of the row's occlusion."),
    NodeSpec("occ_hat", "Ô_{k,t}", "Row State", "computed", "row", "P(clear), P(partial), P(hidden), P(not there) of a row in view, given everything measured."),
    NodeSpec("presence", "κ_{k,t}", "Object Presence", "computed", "row",
             "N4. Which detections show this row, whole or in pieces: the landmark's identity."),
    NodeSpec("loc", "C_{k}", "Centerline", "world", "row", "The row's recorded centerline."),
    NodeSpec("FoC", "W_{k}", "Face of Curb Distance", "world", "row", "The row's recorded FOCWIDTH."),
    NodeSpec("bearing", "β_{k}", "Bearing", "world", "row", "The recorded centerline's direction (0-180 degrees)."),
    NodeSpec("noise_loc", "ε_{o,k}", "Localization Noise", "noise", "row", "Error of a measured centerline across the road."),
    NodeSpec("noise_FoC", "ε_{W,k}", "FoC Noise", "noise", "row", "Relative error of a measured width."),
    NodeSpec("noise_bearing", "ε_{β,k}", "Bearing Noise", "noise", "row", "Error of a measured direction."),
    NodeSpec("loc_hat", "Ĉ_{k,t}", "Centerline Estimate", "computed", "row", "The detection's centerline, projected through the predicted state."),
    NodeSpec("FoC_hat", "Ŵ_{k,t}", "FoC Estimate", "computed", "row", "The detection's width in meters."),
    NodeSpec("bearing_hat", "β̂_{k,t}", "Bearing Estimate", "computed", "row", "The detection's direction. Informs identity, not position."),
    NodeSpec("inter", "j", "Intersection", "world", "junction", "Where CSJ rows meet, from the manifest. This connects rows of different streets."),
    NodeSpec("occ_j", "O_{j,t}", "Intersection Occlusion", "hidden", "junction",
             "How much of the disc is hidden. It is covered like one of its rows or clear, and at least as much as other discs overlap it on the map."),
    NodeSpec("occ_j_hat", "Ô_{j,t}", "Intersection State", "computed", "junction",
             "P(clear), P(partial), P(hidden) of an intersection in view, given everything measured."),
    NodeSpec("presence_j", "κ_{j,t}", "Intersection Presence", "computed", "junction", "N4. Which junction detection shows it, and whether whole or in part."),
    NodeSpec("center", "q_{j}", "Center", "world", "junction", "Where the centerlines meet."),
    NodeSpec("legs", "L_{j}", "Number of Legs", "world", "junction", "Ways out of the intersection."),
    NodeSpec("radius", "r_{j}", "Radius", "world", "junction", "Half the widest road's width; adds nothing beyond width."),
    NodeSpec("noise_center", "ε_{q,j}", "Center Noise", "noise", "junction", "Error of a measured center: small if the disc was seen whole, large if in part."),
    NodeSpec("noise_legs", "ε_{L,j}", "Legs Noise", "noise", "junction", "How often the leg count is read wrong."),
    NodeSpec("noise_radius", "ε_{r,j}", "Radius Noise", "noise", "junction", "Error of a measured disc radius. Not modelled: radius is not used as evidence."),
    NodeSpec("center_hat", "q̂_{j,t}", "Center Estimate", "computed", "junction", "The detected disc's center in meters."),
    NodeSpec("legs_hat", "L̂_{j,t}", "Legs Estimate", "computed", "junction", "Legs counted on the mask. Informs identity, not position."),
    NodeSpec("radius_hat", "r̂_{j,t}", "Radius Estimate", "computed", "junction", "The detected disc's radius. Shown, not used as evidence."),
    NodeSpec("upd", "x̂_{t|t}", "Updated State", "state", "slice",
             "N5. The predicted state corrected with the matched rows and intersections. Today a Kalman update of one slice; "
             "a factor graph over the chain is planned."),
)  # fmt: skip

_EDGES = (
    ("prev", "pred"), ("xprev", "x"), ("noise_x", "x"),
    ("x", "FoV"), ("attitude", "FoV"), ("FoV", "Image"), ("segment", "Image"), ("inter", "Image"),
    ("street", "segment"), ("street", "street_state"), ("street_state", "occ"),
    ("street_hat_prev", "street_hat"), ("street", "street_hat"), ("street_hat", "occ_hat"),
    ("occ_prev", "occ"), ("noise_O", "occ"), ("segment", "occ"), ("occ", "Image"),
    ("segment", "inter"), ("occ", "occ_j"), ("inter", "occ_j"), ("occ_j", "Image"),
    ("Image", "Label"), ("noise_L", "Label"),
    ("pred", "hat_FoV"), ("attitude", "hat_FoV"),
    ("occ_hat_prev", "occ_hat"), ("segment", "occ_hat"), ("hat_FoV", "occ_hat"),
    ("occ_hat", "occ_j_hat"), ("inter", "occ_j_hat"), ("hat_FoV", "occ_j_hat"),
    ("hat_FoV", "presence"), ("segment", "presence"), ("Label", "presence"), ("occ_hat", "presence"),
    ("hat_FoV", "presence_j"), ("inter", "presence_j"), ("Label", "presence_j"), ("occ_j_hat", "presence_j"),
    ("presence_j", "presence"),
    ("segment", "loc"), ("segment", "FoC"), ("segment", "bearing"),
    ("FoC", "radius"), ("inter", "radius"), ("inter", "legs"), ("inter", "center"),
    *((name, f"{name}_hat") for name in ("loc", "FoC", "bearing", "center", "radius", "legs")),
    *((f"noise_{name}", f"{name}_hat") for name in ("loc", "FoC", "bearing", "center", "radius", "legs")),
    *((cause, estimate) for causes, estimates in HUBS for cause in causes for estimate in estimates),
    ("loc_hat", "upd"), ("center_hat", "upd"), ("FoC_hat", "upd"), ("presence", "upd"), ("presence_j", "upd"), ("pred", "upd"),
)  # fmt: skip

_SHAPE = {"world": ("(", ")"), "hidden": ("(", ")"), "noise": ("[", "]"), "computed": ("([", "])"), "state": ("([", "])")}
_STYLE = {"noise": "fill:#eeeeee,stroke:#777777,color:#000", "state": "fill:#dff0d8,stroke:#3c763d,color:#000",
          "hidden": "fill:#fff3cd,stroke:#997404,color:#000"}  # fmt: skip


class SliceDAGSpec:
    """The slice's nodes and edges. Raises ``ValueError`` if they are not a directed acyclic graph."""

    def __init__(self, nodes: tuple[NodeSpec, ...] = _NODES, edges: tuple[tuple[str, str], ...] = _EDGES) -> None:
        self.nodes = {n.id: n for n in nodes}
        self.edges = edges
        unknown = {n for edge in edges for n in edge} - set(self.nodes)
        if unknown or len(self.nodes) != len(nodes) or any(n.kind not in KINDS or n.plate not in PLATES for n in nodes):
            raise ValueError(f"unknown, repeated or badly typed nodes: {sorted(unknown)}")
        if not nx.is_directed_acyclic_graph(self.to_networkx()):
            raise ValueError("the slice diagram has a cycle")

    def to_networkx(self) -> nx.DiGraph:
        """The diagram as a ``DiGraph``; node attributes are `NodeSpec`'s fields."""
        graph = nx.DiGraph()
        for n in self.nodes.values():
            graph.add_node(n.id, symbol=n.symbol, label=n.label, kind=n.kind, plate=n.plate, mechanism=n.mechanism)
        graph.add_edges_from(self.edges)
        return graph

    def to_mermaid(self) -> str:
        """Mermaid source. The edges of each of `HUBS` go through one hexagon, to keep it readable."""
        lines = ["flowchart TD"]
        for plate, title in PLATES.items():
            nodes = [n for n in self.nodes.values() if n.plate == plate]
            if title and nodes:
                lines.append(f'  subgraph plate_{plate}["{title}"]')
            for n in nodes:
                left, right = _SHAPE[n.kind]
                symbol = re.sub(r"_\{(.*?)\}", r"<sub>\1</sub>", n.symbol)
                lines.append(f'  {n.id}{left}"{symbol + "<br>" if symbol else ""}{n.label}"{right}')
            if title and nodes:
                lines.append("  end")
        through = {(c, e) for causes, estimates in HUBS for c in causes for e in estimates}
        lines += [f"  {a} --> {b}" for a, b in self.edges if (a, b) not in through]
        for i, (causes, estimates) in enumerate(HUBS):
            names = ", ".join(self.nodes[c].label for c in causes if c in self.nodes)
            lines.append(f'  meas{i}{{{{"for each estimate: {names}"}}}}')
            lines += [f"  {' & '.join(causes)} --> meas{i}", f"  meas{i} --> {' & '.join(estimates)}"]
        for kind, style in _STYLE.items():
            lines += [f"  classDef {kind} {style}", f"  class {','.join(n.id for n in self.nodes.values() if n.kind == kind)} {kind}"]
        return "\n".join(lines) + "\n"


SLICE_DAG = SliceDAGSpec()


if __name__ == "__main__":
    print(SLICE_DAG.to_mermaid(), end="")
