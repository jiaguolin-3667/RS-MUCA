import random

import numpy as np

from rsmuca.splits import count_adjacent, select_groups, select_tiles, spatial_groups


def test_adjacent_tiles_share_group():
    xy = [(100, 100), (101, 101), (300, 300), (302, 300)]
    g = spatial_groups(xy, 17, 17)       # block = single tile: only adjacency merges
    assert g[0] == g[1] and g[2] != g[3] and g[0] != g[2]


def test_block_grouping():
    xy = [(16, 16), (31, 31), (32, 16)]
    g = spatial_groups(xy, 17, 13)       # 16x16 blocks
    assert g[0] == g[1] != g[2]


def test_group_selection_has_no_leakage():
    rng = np.random.default_rng(0)
    xy = list({(int(a), int(b)) for a, b in rng.integers(0, 400, (300, 2))})
    groups = spatial_groups(xy, 17, 13)
    pres = (rng.random((len(xy), 4)) < 0.3).astype(int)
    pres[:, 0] = 1
    chosen = select_groups(groups, pres, 0.15, 200, random.Random(0))
    v = [p for p, g in zip(xy, groups) if g in chosen]
    t = [p for p, g in zip(xy, groups) if g not in chosen]
    assert 0.05 < len(v) / len(xy) < 0.3
    assert count_adjacent(v, t) == 0


def test_tile_selection_covers_rare_class():
    pres = np.zeros((100, 3), int)
    pres[:, 0] = 1
    pres[[3, 50, 77], 2] = 1             # rare class in 3 tiles
    idx = select_tiles(pres, 0.2, 500, random.Random(1))
    assert len(idx) == 20 and pres[idx, 2].sum() >= 1
