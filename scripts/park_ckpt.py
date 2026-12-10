"""Park a checkpoint that B1 no longer reads on D: so C: keeps >= 25 GB free (written 8 Dec 06:25).

  park_ckpt.py Vb_NTW_s1_25k   a FINISHED stage-b checkpoint (done_<tag>.json exists and Hx_<tag> is scored)
  park_ckpt.py --pub           the team's published FR20 seed-1 checkpoint (read only by rescore-published, done 7 Dec)

Copy to D:/WindInf/b1_ckpt/<name>/, sha256 both copies, remove the C: copy only if the hashes match, and leave
checkpoint_fitted.ckpt.parked.txt (D: path, sha256, bytes) where it was. Nothing in run_b1.py reads these files
again: promote reads Hx_*/scores_trim.json, the repro gate uses fixed published numbers, a Vb checkpoint is never a
parent, and a rerun of a parked stage stops at "an unfinished run folder exists" (the safe failure). To undo, copy
the file back. Never parks a Va checkpoint (stage b resumes from it; run_b1 cleanup removes it after stage b).
"""
import glob
import hashlib
import os
import shutil
import sys
import time

OUT = 'C:/WindInf/b1/run'
ND = f'{OUT}/D'
PUB = 'C:/WindInf/b1/pub/fr20_s1'
DST = 'D:/WindInf/b1_ckpt'
LOG = f'{OUT}/logs/park_ckpt.log'


def run_dir(tag):
    # same exact-tag match as run_b1.run_dir (the held folder '..._Hx_<tag>' must not match '<tag>')
    c = sorted(p for p in glob.glob(f'{ND}/out/*-patch_{tag}')
               if os.path.basename(p).split('-patch_', 1)[-1] == tag)
    return c[-1] if c else None


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def free(d):
    return shutil.disk_usage(d).free / 1e9


def log(m):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + m
    print(line)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def park(src, name):
    if not os.path.exists(src):
        sys.exit(f'nothing to park: {src} does not exist')
    if free('D:/') < 30:
        sys.exit(f'refuse: D: has {free("D:/"):.1f} GB free (< 30)')
    os.makedirs(f'{DST}/{name}', exist_ok=True)
    dst = f'{DST}/{name}/checkpoint_fitted.ckpt'
    if os.path.exists(dst):
        sys.exit(f'refuse: {dst} already exists; look before overwriting')
    size = os.path.getsize(src)
    t0 = time.time()
    h0 = sha(src)
    shutil.copy2(src, dst)
    h1 = sha(dst)
    if h0 != h1 or os.path.getsize(dst) != size:
        os.remove(dst)
        sys.exit(f'hash or size mismatch for {src}; D: copy removed, C: copy kept')
    with open(dst + '.sha256', 'w', encoding='utf-8') as f:
        f.write(f'{h0}  checkpoint_fitted.ckpt\n')
    with open(src + '.parked.txt', 'w', encoding='utf-8') as f:
        f.write(f'parked {time.strftime("%Y-%m-%d %H:%M:%S")} by park_ckpt.py\nnow at {dst}\n'
                f'sha256 {h0}\nbytes {size}\nto undo: copy it back here\n')
    os.remove(src)
    log(f'parked {name}: {size / 1e9:.2f} GB -> {dst}; sha256 {h0[:16]} verified on both copies '
        f'({time.time() - t0:.0f} s); C: free {free("C:/"):.1f} GB, D: free {free("D:/"):.1f} GB')


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    a = sys.argv[1]
    if a == '--pub':
        park(f'{PUB}/checkpoint_fitted.ckpt', 'pub_fr20_s1')
        return
    if not a.startswith('Vb_'):
        sys.exit(f'refuse {a}: only finished stage-b (Vb_) checkpoints are parked')
    if not os.path.exists(f'{OUT}/done_{a}.json'):
        sys.exit(f'refuse {a}: no done_{a}.json (stage not finished)')
    hx = run_dir('Hx_' + a)
    if not hx or not os.path.exists(f'{hx}/scores_trim.json'):
        sys.exit(f'refuse {a}: its held pass is not scored')
    rd = run_dir(a)
    if not rd:
        sys.exit(f'refuse {a}: no run folder')
    park(f'{rd}/checkpoint_fitted.ckpt', a)


if __name__ == '__main__':
    main()
