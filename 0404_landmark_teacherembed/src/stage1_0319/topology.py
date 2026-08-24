from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Iterable


@dataclass(frozen=True)
class MouthTopology:
    num_points: int = 40
    outer_adj: ClassVar[dict[int, tuple[int, ...]]] = {
        0: (4, 22),
        3: (12, 30),
        4: (0, 5),
        5: (4, 6),
        6: (5, 20),
        7: (20, 17),
        12: (19, 3),
        15: (17, 19),
        17: (7, 15),
        19: (15, 12),
        20: (6, 7),
        22: (23, 0),
        23: (24, 22),
        24: (38, 23),
        25: (35, 38),
        30: (3, 37),
        33: (37, 35),
        35: (33, 25),
        37: (30, 33),
        38: (25, 24),
    }
    inner_adj: ClassVar[dict[int, tuple[int, ...]]] = {
        1: (11, 29),
        2: (13, 31),
        8: (21, 16),
        9: (10, 21),
        10: (11, 9),
        11: (1, 10),
        13: (18, 2),
        14: (16, 18),
        16: (8, 14),
        18: (14, 13),
        21: (9, 8),
        26: (34, 39),
        27: (39, 28),
        28: (27, 29),
        29: (28, 1),
        31: (2, 36),
        32: (36, 34),
        34: (32, 26),
        36: (31, 32),
        39: (26, 27),
    }
    cross_adj: ClassVar[dict[int, tuple[int, ...]]] = {
        7: (8,),
        8: (7,),
        25: (26,),
        26: (25,),
    }

    @staticmethod
    def _edges_from_adjacency(adj: dict[int, tuple[int, ...]]) -> list[tuple[int, int]]:
        edges: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for src, neighbors in adj.items():
            for dst in neighbors:
                edge = tuple(sorted((src, dst)))
                if edge not in seen:
                    seen.add(edge)
                    edges.append((src, dst))
        return edges

    @staticmethod
    def _nodes_from_edges(edges: Iterable[tuple[int, int]]) -> tuple[int, ...]:
        return tuple(sorted({node for edge in edges for node in edge}))

    @property
    def outer_loop(self) -> list[tuple[int, int]]:
        return self._edges_from_adjacency(self.outer_adj)

    @property
    def inner_loop(self) -> list[tuple[int, int]]:
        return self._edges_from_adjacency(self.inner_adj)

    @property
    def outer_nodes(self) -> tuple[int, ...]:
        return self._nodes_from_edges(self.outer_loop)

    @property
    def inner_nodes(self) -> tuple[int, ...]:
        return self._nodes_from_edges(self.inner_loop)

    @property
    def adjacency(self) -> dict[int, tuple[int, ...]]:
        merged: dict[int, set[int]] = {}
        for adj in (self.outer_adj, self.inner_adj, self.cross_adj):
            for src, neighbors in adj.items():
                merged.setdefault(src, set()).update(neighbors)
        return {node: tuple(sorted(neighbors)) for node, neighbors in sorted(merged.items())}

    @property
    def contour_adjacency(self) -> dict[int, tuple[int, ...]]:
        merged: dict[int, set[int]] = {}
        for adj in (self.outer_adj, self.inner_adj):
            for src, neighbors in adj.items():
                merged.setdefault(src, set()).update(neighbors)
        return {node: tuple(sorted(neighbors)) for node, neighbors in sorted(merged.items())}

    @property
    def symmetry_pairs(self) -> list[tuple[int, int]]:
        return [
            (0, 1),
            (3, 2),
            (4, 22),
            (5, 23),
            (6, 24),
            (7, 25),
            (8, 26),
            (9, 27),
            (10, 28),
            (11, 29),
            (12, 30),
            (13, 31),
            (14, 32),
            (15, 33),
            (16, 34),
            (17, 35),
            (18, 36),
            (19, 37),
            (20, 38),
            (21, 39),
        ]

    @property
    def cross_edges(self) -> list[tuple[int, int]]:
        return self._edges_from_adjacency(self.cross_adj)

    @property
    def contour_edges(self) -> list[tuple[int, int]]:
        return self.outer_loop + self.inner_loop

    @property
    def all_edges(self) -> list[tuple[int, int]]:
        return self.contour_edges + self.cross_edges

    @property
    def inner_upper_nodes(self) -> tuple[int, ...]:
        return (1, 11, 10, 9, 21, 8, 26, 39, 27, 28, 29)

    @property
    def inner_lower_nodes(self) -> tuple[int, ...]:
        return (13, 18, 14, 16, 34, 32, 36, 31, 2)

    @property
    def outer_upper_nodes(self) -> tuple[int, ...]:
        return (0, 4, 5, 6, 20, 7, 25, 38, 24, 23, 22)

    @property
    def outer_lower_nodes(self) -> tuple[int, ...]:
        return (12, 19, 15, 17, 35, 33, 37, 30, 3)

    @property
    def upper_containment_pairs(self) -> tuple[tuple[int, int], ...]:
        return tuple(zip(self.inner_upper_nodes, self.outer_upper_nodes))

    @property
    def lower_containment_pairs(self) -> tuple[tuple[int, int], ...]:
        return tuple(zip(self.inner_lower_nodes, self.outer_lower_nodes))
