"""Leakage-aware geographic validation split + class-aware labeled/unlabeled split.

Grouping rule: two training tiles of the same country belong to the same group if
they lie in the same coarse quadkey block (zoom ``block_zoom``) OR are 8-neighbours
at zoom 17 (transitively, via union-find). Validation is chosen at group level, so no
validation tile touches (or shares a coarse block with) any remaining training tile.

Class-aware selection uses per-tile *palette-index* pixel counts computed from the
original TRAINING partition only (the test partition is never read), so it does not
depend on the unverified colour -> class-name mapping.
"""
from __future__ import annotations

import random
from collections import defaultdict

import numpy as np


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def spatial_groups(xy: list[tuple[int, int]], zoom: int, block_zoom: int) -> list[int]:
    """Group ids for tiles at ``zoom`` (same coarse block or 8-adjacent -> same group)."""
    shift = zoom - block_zoom
    if shift < 0:
        raise ValueError("block_zoom must be <= tile zoom")
    uf = UnionFind(len(xy))
    index = {p: i for i, p in enumerate(xy)}
    by_block = {}
    for i, (x, y) in enumerate(xy):
        key = (x >> shift, y >> shift)
        if key in by_block:
            uf.union(by_block[key], i)
        else:
            by_block[key] = i
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                j = index.get((x + dx, y + dy))
                if j is not None and j != i:
                    uf.union(i, j)
    roots = {}
    return [roots.setdefault(uf.find(i), len(roots)) for i in range(len(xy))]


def _coverage_cost(sel_presence: np.ndarray, all_presence: np.ndarray, frac: float,
                   n_sel: int, n_target: float, under_w: float, over_w: float,
                   missing_penalty: float, missing_min_avail: int) -> float:
    """Lower is better. Per class: weighted relative shortfall / excess of selected tiles
    vs. ``frac`` of the available tiles; a penalty if an available class is missing; plus a
    size term. Asymmetric weights let validation avoid hoarding rare-class tiles while the
    labeled subset is pushed to over- rather than under-represent them."""
    avail = all_presence.sum(0)
    got = sel_presence.sum(0)
    cost = 0.0
    for c in range(all_presence.shape[1]):
        if avail[c] == 0:
            continue
        want = frac * avail[c]
        norm = max(want, 1.0)
        cost += under_w * max(0.0, want - got[c]) / norm + over_w * max(0.0, got[c] - want) / norm
        if got[c] == 0 and avail[c] >= missing_min_avail:
            cost += missing_penalty
    return cost + 2.0 * abs(n_sel - n_target) / max(n_target, 1.0)


# Validation: avoid taking more than its share of rare classes, require presence of common ones.
VAL_COST = dict(under_w=1.0, over_w=2.0, missing_penalty=2.0, missing_min_avail=4)
# Labeled: never miss an available class, over-representation is cheap.
LABELED_COST = dict(under_w=2.0, over_w=0.25, missing_penalty=5.0, missing_min_avail=1)


def select_groups(groups: list[int], presence: np.ndarray, frac: float, trials: int,
                  rng: random.Random) -> set[int]:
    """Pick whole groups so that ~``frac`` of tiles (and of each class) are selected."""
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    gids = sorted(members)
    n_target = frac * len(groups)
    best, best_cost = set(), float("inf")
    for _ in range(trials):
        rng.shuffle(gids)
        chosen, n = [], 0
        for g in gids:
            if n >= n_target:
                break
            if n + len(members[g]) > n_target * 1.25 and n > 0:
                continue
            chosen.append(g)
            n += len(members[g])
        idx = [i for g in chosen for i in members[g]]
        cost = _coverage_cost(presence[idx], presence, frac, len(idx), n_target, **VAL_COST)
        if cost < best_cost:
            best, best_cost = set(chosen), cost
    return best


def select_tiles(presence: np.ndarray, frac: float, trials: int, rng: random.Random) -> list[int]:
    """Tile-level class-aware subset of size round(frac * n) (labeled subset)."""
    n = len(presence)
    k = max(1, int(round(frac * n)))
    best, best_cost = list(range(k)), float("inf")
    for _ in range(trials):
        idx = rng.sample(range(n), k)
        cost = _coverage_cost(presence[idx], presence, frac, k, k, **LABELED_COST)
        if cost < best_cost:
            best, best_cost = idx, cost
    return sorted(best)


def count_adjacent(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> int:
    """Number of tiles in ``a`` that equal or 8-touch a tile in ``b``."""
    sb = set(b)
    return sum(any((x + dx, y + dy) in sb for dx in (-1, 0, 1) for dy in (-1, 0, 1)) for x, y in a)
