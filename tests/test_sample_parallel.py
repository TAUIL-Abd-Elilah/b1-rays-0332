"""Offline exactness test of B1 speed patch 3 (run with cwd = spiral-fitting; CPU only).

parallel_sample_patch_points vs one direct PatchSamplingAtlas.sample_patch_points call on random atlases: random
patch index lists (repeats, n from 0 to 6000), caps below and above the patches' valid counts, seeds over the whole
range the caller draws (0 .. 2**63-2) plus seeds next to 2**64 (uint64 wrap inside a chunk and between chunks).
Every result is compared bitwise; the internal sampled check runs on every call (B1_PREFETCH_CHECK_EVERY=1).
Then losses._sample_patch_points (patched) vs the original losses.py on the same RandomState stream, and timing.
"""
import importlib.machinery
import importlib.util
import os
import sys
import time
import types

import numpy as np

sys.path.insert(0, os.getcwd())
os.environ['B1_PREFETCH_CHECK_EVERY'] = '1'
from vc_spiral.spiral_sampling import PatchSamplingAtlas   # noqa: E402
import b1_native_prefetch as bp                        # noqa: E402

rng = np.random.default_rng(23)


def make_atlas(n_patches, max_side):
    masks = []
    for _ in range(n_patches):
        h, w = rng.integers(2, max_side, size=2)
        m = rng.random((h, w)) > rng.uniform(0.05, 0.6)
        m[rng.integers(h), rng.integers(w)] = True
        masks.append(np.ascontiguousarray(m, dtype=bool))
    return PatchSamplingAtlas(masks)


def bitwise_same(a, b):
    if a.keys() != b.keys():
        return False
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
            return False
    return True


bad = calls = 0
for case in range(120):
    atlas = make_atlas(int(rng.integers(1, 200)), int(rng.integers(3, 40)))
    n_patches = len(atlas.valid_counts())
    for _ in range(6):
        n = int(rng.choice([0, 1, 15, 16, 31, 32, 33, 100, 127, 128, 129, int(rng.integers(0, 6000))]))
        idx = np.ascontiguousarray(rng.integers(0, n_patches, size=n), dtype=np.int64)
        cap = int(rng.choice([1, 2, 7, 64, 300, int(rng.integers(1, 400))]))
        seeds = [0, 1, 2 ** 63 - 2, (1 << 64) - 1, (1 << 64) - 5, (1 << 64) - n // 2 - 1,
                 int(rng.integers(0, np.iinfo(np.int64).max))]        # a Python list: no float64 rounding
        seed = seeds[int(rng.integers(len(seeds)))]
        got = bp.parallel_sample_patch_points(atlas, idx, cap, seed)
        want = atlas.sample_patch_points(idx, cap, seed)
        calls += 1
        bad += not bitwise_same(dict(got), dict(want))
print(f'1. parallel vs direct: {calls} calls, differences {bad}')


def load(name, path):
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


from prefetch import _GeneratorShim                  # noqa: E402
orig = load('losses_orig', 'C:/WindInf/b1/backup/losses.py.before_sample_1207')
new = load('losses_new', os.path.join(os.getcwd(), 'losses.py'))
bad2 = 0
for case in range(30):
    atlas = make_atlas(int(rng.integers(1, 200)), int(rng.integers(3, 40)))
    holder = types.SimpleNamespace(sampling_atlas=atlas)
    seed0 = int(rng.integers(0, 2 ** 31))
    r1, r2 = (_GeneratorShim(np.random.Generator(np.random.PCG64(seed0))),   # the fit's rng type
              _GeneratorShim(np.random.Generator(np.random.PCG64(seed0))))
    for _ in range(5):
        n = int(rng.integers(0, 3000))
        idx = rng.integers(0, len(atlas.valid_counts()), size=n)
        cap = int(rng.integers(1, 200))
        a = orig._sample_patch_points(idx, cap, r1, holder)
        b = new._sample_patch_points(idx, cap, r2, holder)
        bad2 += not all((x is None and y is None) or (x.dtype == y.dtype and x.shape == y.shape
                                                      and x.tobytes() == y.tobytes()) for x, y in zip(a, b))
    bad2 += r1.randint(0, 2 ** 31) != r2.randint(0, 2 ** 31)          # the Python RNG stream is untouched
print(f'2. losses._sample_patch_points patched vs original: 150 calls, differences {bad2}')

big = make_atlas(3000, 120)
idx = np.ascontiguousarray(rng.integers(0, 3000, size=8192), dtype=np.int64)
bp._CHECK_EVERY = 10 ** 9
t0 = time.perf_counter()
for _ in range(5):
    big.sample_patch_points(idx, 128, 12345)
serial = (time.perf_counter() - t0) / 5
t0 = time.perf_counter()
for _ in range(5):
    bp.parallel_sample_patch_points(big, idx, 128, 12345)
par = (time.perf_counter() - t0) / 5
print(f'3. timing (8192 samples x cap 128): direct {serial * 1000:.1f} ms, parallel {par * 1000:.1f} ms '
      f'({serial / par:.1f}x, {bp._SAMPLE_WORKERS} threads)')
print('RESULT:', 'PASS' if bad == 0 and bad2 == 0 else 'FAIL')
