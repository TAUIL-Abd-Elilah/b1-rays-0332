"""Offline test of b1_native_prefetch on synthetic PatchSamplingAtlas objects (run with cwd = spiral-fitting)."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
os.environ['B1_PREFETCH_CHECK_EVERY'] = '1'          # compare every served result with a direct call
from vc_spiral.spiral_sampling import PatchSamplingAtlas   # noqa: E402
import b1_native_prefetch as bp                        # noqa: E402
from b1_native_prefetch import AheadCache              # noqa: E402

rng = np.random.default_rng(7)


def make_atlas(n_patches, max_side):
    masks = []
    for _ in range(n_patches):
        h, w = rng.integers(2, max_side, size=2)
        m = rng.random((h, w)) > rng.uniform(0.05, 0.6)
        m[rng.integers(h), rng.integers(w)] = True       # at least one valid quad
        masks.append(np.ascontiguousarray(m, dtype=bool))
    return PatchSamplingAtlas(masks)


def ahead_ranges(atlas, lo, hi, n):                    # same rule as the fit_spiral.py patch
    total = int(atlas.total_valid_cells())
    step = hi - lo
    keys = []
    while len(keys) < n and step > 0 and hi < total:
        lo, hi = hi, min(total, hi + step)
        keys.append((atlas, lo, hi))
    return keys


def same(a, b):
    return bp._same(a, b)


def run_case(atlas, cs, slot_chunk):
    total = int(atlas.total_valid_cells())
    node_ijs_ahead = AheadCache(lambda at, lo, hi: at.node_ijs(np.arange(lo, hi, dtype=np.int64)), depth=8)
    tree_ahead = AheadCache(lambda at, lo, hi: at.tree_chunk(lo, hi), depth=8)
    neighbor_ahead = AheadCache(lambda at, c, s: at.neighbor_chunk(c, s), depth=5)
    bad = 0
    # node centres pass, then two tree passes (as ThetaCrossingMap._refresh), then the neighbour pass
    for lo in range(0, total, cs):
        hi = min(total, lo + cs)
        got = node_ijs_ahead.get((atlas, lo, hi), ahead_ranges(atlas, lo, hi, 8))
        bad += not same(got, atlas.node_ijs(np.arange(lo, hi, dtype=np.int64)))
    for _ in range(2):
        for lo in range(0, total, cs):
            hi = min(total, lo + cs)
            got = tree_ahead.get((atlas, lo, hi), ahead_ranges(atlas, lo, hi, 8))
            bad += not same(got, atlas.tree_chunk(lo, hi))
    end, cursor = total * 4, 0
    while cursor < end:
        up = [(atlas, c, slot_chunk) for c in range(cursor + slot_chunk, end, slot_chunk)[:5]]
        got = neighbor_ahead.get((atlas, cursor, slot_chunk), up)
        bad += not same(got, atlas.neighbor_chunk(cursor, slot_chunk))
        nxt = int(got['next_cursor'])
        assert cursor < nxt <= end
        cursor = nxt
    return bad


total_bad = 0
for case in range(40):
    atlas = make_atlas(int(rng.integers(1, 400)), int(rng.integers(3, 60)))
    total = int(atlas.total_valid_cells())
    cs = int(rng.integers(1, max(2, total // 3 + 2)))
    total_bad += run_case(atlas, cs, int(rng.integers(1, max(2, total * 4 // 3 + 2))))
# atlas swap: same keys on a new atlas object must not reuse the old atlas's results
a1, a2 = make_atlas(50, 30), make_atlas(50, 30)
c1 = AheadCache(lambda at, lo, hi: at.tree_chunk(lo, hi), depth=8)
t1 = int(a1.total_valid_cells()); t2 = int(a2.total_valid_cells())
cs = max(1, min(t1, t2) // 4)
c1.get((a1, 0, cs), ahead_ranges(a1, 0, cs, 8))
got = c1.get((a2, cs, min(t2, 2 * cs)), ahead_ranges(a2, cs, min(t2, 2 * cs), 8))
total_bad += not same(got, a2.tree_chunk(cs, min(t2, 2 * cs)))
print('correctness: differences', total_bad, '| stats', bp.STATS)

# speed on a larger atlas, no checking
bp._CHECK_EVERY = 10 ** 9
big = make_atlas(1500, 400)
total = int(big.total_valid_cells())
slot_chunk = 8 * 1_048_576 // 8
t0 = time.time()
cursor = 0
while cursor < total * 4:
    cursor = int(big.neighbor_chunk(cursor, slot_chunk)['next_cursor'])
serial = time.time() - t0
ahead = AheadCache(lambda at, c, s: at.neighbor_chunk(c, s), depth=5)
t0 = time.time()
cursor = 0
while cursor < total * 4:
    up = [(big, c, slot_chunk) for c in range(cursor + slot_chunk, total * 4, slot_chunk)[:5]]
    cursor = int(ahead.get((big, cursor, slot_chunk), up)['next_cursor'])
fast = time.time() - t0
print(f'speed: {total:,} quads, neighbour pass serial {serial:.2f} s, ahead {fast:.2f} s ({serial / fast:.1f}x, '
      f'{bp._WORKERS} threads)')
