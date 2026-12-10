"""Offline exactness test of B1 speed patch 2 against the team's original code (run with cwd = spiral-fitting; CPU).

1. PatchAtlas.register_theta_topology closures (tree_chunk, neighbor_chunk): patched vs fit_spiral.py before any B1
   patch, on random PatchSamplingAtlas objects; every chunk compared (values, int64 dtype, shape).
2. narrow_int32 edge cases, and the closures with narrowing disabled (the int64 fallback path).
3. FitContext._make_theta_crossing_map: patched vs original on random strips, junctions and cross-patch chains;
   compares the raw edge rows, the finalized edge table and keys, node counts and the node ids written back.
4. Timing of step 3 at the fit's size (181,461 strips).
"""
import copy
import importlib.machinery
import importlib.util
import os
import sys
import time
import types

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
os.environ['B1_PREFETCH_CHECK_EVERY'] = '1'
from vc_spiral.spiral_sampling import PatchSamplingAtlas   # noqa: E402
import b1_native_prefetch as bp                        # noqa: E402


def load(name, path):
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


orig = load('fs_orig', 'C:/WindInf/b1/backup/fit_spiral.py.before_prefetch_1207')
new = load('fs_new', os.path.join(os.getcwd(), 'fit_spiral.py'))
rng = np.random.default_rng(11)


def make_atlas(n_patches, max_side):
    masks = []
    for _ in range(n_patches):
        h, w = rng.integers(2, max_side, size=2)
        m = rng.random((h, w)) > rng.uniform(0.05, 0.6)
        m[rng.integers(h), rng.integers(w)] = True
        masks.append(np.ascontiguousarray(m, dtype=bool))
    return PatchSamplingAtlas(masks)


def closures(mod, atlas):
    captured = {}
    counts = atlas.valid_counts() if callable(atlas.valid_counts) else atlas.valid_counts
    fake_self = types.SimpleNamespace(sampling_atlas=atlas, _quad_counts=np.asarray(counts, dtype=np.int64),
                                      lookup=lambda idx, ijs: (idx, ijs))
    fake_map = types.SimpleNamespace(
        device=torch.device('cpu'), register_nodes=lambda count, fn: 0,
        register_potential_source=lambda s, c, t, n: captured.update(tree=t, nb=n))
    mod.PatchAtlas.register_theta_topology(fake_self, fake_map)
    return captured


def as_np(x):
    return x.numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def same_int64(a, b):
    a, b = as_np(a), as_np(b)
    return a.dtype == np.int64 and b.dtype == np.int64 and a.shape == b.shape and np.array_equal(a, b)


def compare_closures(n_cases, expect_tensors):
    bad = tensors = arrays = chunks = 0
    for _ in range(n_cases):
        atlas = make_atlas(int(rng.integers(1, 300)), int(rng.integers(3, 50)))
        total = int(atlas.total_valid_cells())
        co, cn = closures(orig, atlas), closures(new, atlas)
        cs = int(rng.integers(1, max(2, total // 3 + 2)))
        for _ in range(2):                                   # _refresh walks the trees twice
            for lo in range(0, total, cs):
                hi = min(total, lo + cs)
                a, b = co['tree'](lo, hi), cn['tree'](lo, hi)
                chunks += 1
                bad += not all(same_int64(x, y) for x, y in zip(a, b))
                tensors += isinstance(b[0], torch.Tensor)
                arrays += not isinstance(b[0], torch.Tensor)
        slot = int(rng.integers(1, max(2, total * 4 // 3 + 2)))
        cursor = 0
        while cursor < total * 4:
            ca, pa = co['nb'](cursor, slot)
            cb, pb = cn['nb'](cursor, slot)
            chunks += 1
            bad += (ca != cb) or not same_int64(pa, pb)
            if as_np(pb).size:
                tensors += isinstance(pb, torch.Tensor)
                arrays += not isinstance(pb, torch.Tensor)
            cursor = ca
    print(f'  closures: {chunks} chunks compared, differences {bad}; device-tensor results {tensors}, '
          f'numpy results {arrays} (expected {"tensors" if expect_tensors else "numpy"})')
    return bad + (arrays if expect_tensors else tensors)


failures = 0
print('1. closures, patched vs original')
failures += compare_closures(40, expect_tensors=True)

print('2. narrow_int32 edge cases and the int64 fallback')
cases = [(np.array([0, 2 ** 31], dtype=np.int64), np.int64), (np.array([-2 ** 31 - 1, 5], dtype=np.int64), np.int64),
         (np.array([-2 ** 31, 2 ** 31 - 1], dtype=np.int64), np.int32), (np.zeros(0, dtype=np.int64), np.int64),
         (np.arange(10, dtype=np.uint64), np.int32), (np.arange(6, dtype=np.int64).reshape(3, 2), np.int32)]
for values, want in cases:
    got = bp.narrow_int32({'k': values, 'other': 1}, 'k')
    ok = got['k'].dtype == want and np.array_equal(got['k'].astype(np.int64), values.astype(np.int64)) \
        and got['k'].shape == values.shape and got['other'] == 1
    failures += not ok
    print(f'  {values.dtype}{list(values.shape)} -> {got["k"].dtype}: {"ok" if ok else "WRONG"}')
real_narrow = bp.narrow_int32
bp.narrow_int32 = lambda chunk, key: dict(chunk)                # never narrow: closures must fall back to numpy
failures += compare_closures(10, expect_tensors=False)
bp.narrow_int32 = real_narrow


def fake_flat(strips, device):
    lengths = [len(s['zyxs']) for s in strips]
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return {'total': int(starts[-1]), 'zyxs': torch.zeros((int(starts[-1]), 3)),
            'starts_cpu': torch.from_numpy(starts)}


orig.get_or_build_unattached_pcl_flat = fake_flat
new.get_or_build_unattached_pcl_flat = fake_flat


class FakePatchAtlas:
    def __init__(self, n):
        self.n = n

    def register_theta_topology(self, crossing_map):
        return crossing_map.register_nodes(self.n, lambda lo, hi: torch.zeros((hi - lo, 3)))


class Chain:
    def __init__(self, points):
        self.points = points

    def iter_chain(self):
        return iter(self.points)


def make_inputs(n_strips, max_len, n_components, n_pcls):
    strips = [{'zyxs': np.zeros((int(rng.integers(0, max_len + 1)), 3), dtype=np.float32)}
              for _ in range(n_strips)]
    nonempty = [i for i, s in enumerate(strips) if len(s['zyxs'])]
    components = []
    for _ in range(n_components if nonempty else 0):
        edges = []
        for _ in range(int(rng.integers(0, 4))):
            a, b = rng.choice(nonempty), rng.choice(nonempty)
            edges.append((int(a), int(rng.integers(len(strips[a]['zyxs']))),
                          int(b), int(rng.integers(len(strips[b]['zyxs'])))))
        components.append(edges)
    pool = [{'zyx': rng.random(3)} for _ in range(max(1, n_pcls * 3))]
    pcls = []
    for _ in range(n_pcls):
        chosen = [pool[i] for i in rng.choice(len(pool), size=min(len(pool), int(rng.integers(1, 6))), replace=False)]
        pcls.append({'points': {f'p{j}': p for j, p in enumerate(chosen)}, 'chain': Chain(list(chosen))})
    return strips, components, pcls


def run_make(mod, strips, components, pcls, n_patch_nodes):
    fake_self = types.SimpleNamespace(
        config={'theta_crossing_map_update_interval': 100}, device=torch.device('cpu'),
        patch_atlas=FakePatchAtlas(n_patch_nodes), unattached_pcl_strips=strips,
        unattached_component_edges=components, cross_patch_pcls=pcls)
    t0 = time.perf_counter()
    cmap = mod.FitContext._make_theta_crossing_map(fake_self)
    seconds = time.perf_counter() - t0
    rows = torch.cat(cmap._edge_chunks) if cmap._edge_chunks else torch.empty((0, 2), dtype=torch.int64)
    cmap._finalize_topology()
    return cmap, rows, seconds


def compare_make(n_strips, max_len, n_components, n_pcls):
    strips, components, pcls = make_inputs(n_strips, max_len, n_components, n_pcls)
    so, sn = copy.deepcopy((strips, pcls)), copy.deepcopy((strips, pcls))
    n_patch = int(rng.integers(0, 400))
    mo, ro, to = run_make(orig, so[0], components, so[1], n_patch)
    mn, rn, tn = run_make(new, sn[0], components, sn[1], n_patch)
    ok = (mo.num_nodes == mn.num_nodes and torch.equal(ro, rn) and torch.equal(mo.edge_nodes, mn.edge_nodes)
          and torch.equal(mo._edge_keys, mn._edge_keys)
          and all(np.array_equal(a['_theta_node_ids'], b['_theta_node_ids']) for a, b in zip(so[0], sn[0]))
          and all(a.get('_theta_node_id') == b.get('_theta_node_id')
                  for pa, pb in zip(so[1], sn[1]) for a, b in zip(pa['points'].values(), pb['points'].values())))
    return ok, len(ro), to, tn


print('3. _make_theta_crossing_map, patched vs original')
bad = 0
total_rows = 0
for case in range(60):
    max_len = [0, 1, 2, 5, 40][case % 5]                    # includes inputs with no strip edges at all
    ok, rows, _, _ = compare_make(int(rng.integers(0, 300)), max_len, int(rng.integers(0, 20)),
                                  int(rng.integers(0, 15)))
    bad += not ok
    total_rows += rows
print(f'  60 random inputs, {total_rows} edge rows: differences {bad}')
failures += bad

print('4. timing at the fit size (181,461 strips, lengths 0-60)')
ok, rows, to, tn = compare_make(181_461, 60, 2000, 200)
print(f'  identical: {ok}; {rows:,} edge rows; original {to:.2f} s, patched {tn:.2f} s')
failures += not ok
print('prefetch stats', bp.STATS)
print('RESULT:', 'PASS' if failures == 0 else f'FAIL ({failures})')
