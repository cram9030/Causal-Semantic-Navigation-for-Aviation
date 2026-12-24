"""The slice's causal diagram, defined once (`docs/phase3_n4_design.md` §2).

`SLICE_DAG` holds the nodes and edges. Everything that shows or uses the
diagram takes it from here: the Mermaid blocks in the README and the design
note (`to_mermaid`; a test fails if they differ), the slice trace
(`csnav.causal_model.trace` files each value under its node) and the slice
inspector (`csnav.viz.slice_inspector`).

A node marked ``per_row`` stands for one copy per CSJ row in the slice.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

#: What a node is. ``world``: exists whether or not we look. ``hidden``: part of the world we solve for.
#: ``noise``: a random cause. ``computed``: worked out by the software. ``state``: the position estimate.
KINDS = ("world", "hidden", "noise", "computed", "state")


@dataclass(frozen=True)
class NodeSpec:
    """One node: its ``kind`` (`KINDS`), whether it has one copy per CSJ row, and the ``mechanism`` that sets it."""

    id: str
    label: str
    kind: str
    per_row: bool
    mechanism: str


#: The estimates measured on the mask. All three `HUB` nodes are causes of each of them.
ESTIMATES = ("loc_hat", "FoC_hat", "bearing_hat", "center_hat", "radius_hat", "legs_hat")
HUB = ("Label", "presence", "pred")

_NODES = (
    NodeSpec("prev", "Updated State, slice t-1", "state", False, "The previous slice's answer."),
    NodeSpec("pred", "Predicted State", "state", False,
             "N1. A constant-speed step along the trajectory; its uncertainty is the tube."),
    NodeSpec("noise_x", "Motion Noise", "noise", False, "Wind and piloting: why the aircraft is not where N1 says."),
    NodeSpec("xprev", "x_t-1", "world", False, "The true position in the previous slice."),
    NodeSpec("x", "x_t", "hidden", False, "The true position. Hidden: this is what the update estimates."),
    NodeSpec("attitude", "Attitude, ground height", "world", False, "Known inputs: roll, pitch, yaw and the terrain."),
    NodeSpec("FoV", "FoV_t", "world", False, "The ground the camera really sees, from x_t and the attitude."),
    NodeSpec("segment", "CSJ Row", "world", True, "One row of the pinned manifest: the landmark."),
    NodeSpec("cause", "Trees, paint, lean", "noise", True, "What hides road surface from above."),
    NodeSpec("occ", "Occlusion of the row", "hidden", True, "How much of the row is hidden. Solved for, not treated as noise."),
    NodeSpec("Image", "Image", "world", False, "The camera frame."),
    NodeSpec("noise_L", "Label Noise", "noise", False, "Segmentation errors: missed roads and false detections."),
    NodeSpec("Label", "Label", "computed", False, "The segmenter's masks: the detections."),
    NodeSpec("hat_FoV", "FoV Estimate", "computed", False, "N2. The footprint seen from the predicted state, widened by the tube."),
    NodeSpec("occ_hat", "Occlusion State", "computed", True, "P(clear), P(partial), P(hidden) for a row in view."),
    NodeSpec("presence", "Object Presence", "computed", True, "N4. Which detections show this row: the landmark's identity."),
    NodeSpec("loc", "Centerline", "world", True, "The row's recorded centerline."),
    NodeSpec("FoC", "Face of Curb Distance", "world", True, "The row's recorded FOCWIDTH."),
    NodeSpec("bearing", "Bearing", "world", True, "The recorded centerline's direction (0-180 degrees)."),
    NodeSpec("inter", "Intersection", "world", True, "The junctions this row reaches, from the manifest."),
    NodeSpec("radius", "Intersection Radius", "world", True, "Half the widest road's width; adds nothing beyond width."),
    NodeSpec("legs", "Number of Legs", "world", True, "Ways out of the junction."),
    NodeSpec("center", "Intersection Center", "world", True, "Where the centerlines meet."),
    NodeSpec("noise_loc", "Localization Noise", "noise", True, "Error of a measured centerline across the road."),
    NodeSpec("noise_FoC", "FoC Noise", "noise", True, "Relative error of a measured width."),
    NodeSpec("noise_bearing", "Bearing Noise", "noise", True, "Error of a measured direction."),
    NodeSpec("noise_center", "Center Noise", "noise", True, "Error of a measured junction center."),
    NodeSpec("noise_radius", "Radius Noise", "noise", True, "Error of a measured disc radius."),
    NodeSpec("noise_legs", "Legs Noise", "noise", True, "How often the leg count is read wrong."),
    NodeSpec("loc_hat", "Centerline Estimate", "computed", True, "The detection's centerline, projected through the predicted state."),
    NodeSpec("FoC_hat", "FoC Estimate", "computed", True, "The detection's width in meters."),
    NodeSpec("bearing_hat", "Bearing Estimate", "computed", True, "The detection's direction. Informs identity, not position."),
    NodeSpec("center_hat", "Center Estimate", "computed", True, "The detected junction's center in meters."),
    NodeSpec("radius_hat", "Radius Estimate", "computed", True, "The detected disc's radius. Shown, not used as evidence."),
    NodeSpec("legs_hat", "Number of Legs Estimate", "computed", True, "Legs counted on the mask. Informs identity, not position."),
    NodeSpec("upd", "Updated State, slice t", "state", False,
             "N5. The Kalman update of the predicted state with the matched rows and junctions."),
)  # fmt: skip

_EDGES = (
    ("prev", "pred"), ("xprev", "x"), ("noise_x", "x"),
    ("x", "FoV"), ("attitude", "FoV"), ("FoV", "Image"), ("segment", "Image"), ("cause", "occ"), ("occ", "Image"),
    ("Image", "Label"), ("noise_L", "Label"),
    ("pred", "hat_FoV"), ("attitude", "hat_FoV"),
    ("hat_FoV", "presence"), ("segment", "presence"), ("Label", "presence"),
    ("segment", "occ_hat"), ("hat_FoV", "occ_hat"), ("occ_hat", "presence"),
    ("segment", "loc"), ("segment", "FoC"), ("segment", "bearing"), ("segment", "inter"),
    ("FoC", "radius"), ("inter", "radius"), ("inter", "legs"), ("inter", "center"),
    *((name, f"{name}_hat") for name in ("loc", "FoC", "bearing", "center", "radius", "legs")),
    *((f"noise_{name}", f"{name}_hat") for name in ("loc", "FoC", "bearing", "center", "radius", "legs")),
    *((cause, estimate) for cause in HUB for estimate in ESTIMATES),
    ("loc_hat", "upd"), ("center_hat", "upd"), ("FoC_hat", "upd"), ("presence", "upd"), ("pred", "upd"),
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
        if unknown or len(self.nodes) != len(nodes) or any(n.kind not in KINDS for n in nodes):
            raise ValueError(f"unknown, repeated or badly typed nodes: {sorted(unknown)}")
        if not nx.is_directed_acyclic_graph(self.to_networkx()):
            raise ValueError("the slice diagram has a cycle")

    def to_networkx(self) -> nx.DiGraph:
        """The diagram as a ``DiGraph``; node attributes are `NodeSpec`'s fields."""
        graph = nx.DiGraph()
        for n in self.nodes.values():
            graph.add_node(n.id, label=n.label, kind=n.kind, per_row=n.per_row, mechanism=n.mechanism)
        graph.add_edges_from(self.edges)
        return graph

    def to_mermaid(self) -> str:
        """Mermaid source. The edges from `HUB` to every estimate go through one hexagon, to keep it readable."""
        lines = ["flowchart TD"]
        for n in self.nodes.values():
            left, right = _SHAPE[n.kind]
            lines.append(f"  {n.id}{left}{n.label}{right}")
        lines.append('  meas{{"for every estimate: Label, Object Presence, Predicted State"}}')
        lines += [f"  {a} --> {b}" for a, b in self.edges if not (a in HUB and b in ESTIMATES)]
        lines += [f"  {cause} --> meas" for cause in HUB]
        lines.append(f"  meas --> {' & '.join(ESTIMATES)}")
        for kind, style in _STYLE.items():
            lines += [f"  classDef {kind} {style}", f"  class {','.join(n.id for n in self.nodes.values() if n.kind == kind)} {kind}"]
        return "\n".join(lines) + "\n"


SLICE_DAG = SliceDAGSpec()


if __name__ == "__main__":
    print(SLICE_DAG.to_mermaid(), end="")
