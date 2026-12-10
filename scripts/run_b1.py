"""run_b1.py: probe B1 on this PC (Windows, RTX 3090): the team's PHerc0332 NTW fit (FR20 settings with
"input_use_tracks": false) as the control, and NTW + windcon's public ray store (store_core230, windcon's ray keys
from experiments/annotation_free/configs/rays_pair36.json) as the treatment. Pre-registered in D:/WindInf/NOTES.md.

It ports the `fit` and `score` modes of the team's fr20/scripts/run_main.sh (published with the PHerc0332 dataset):
the same relocation of the frozen scorer (five path constants replaced in the copied work/ scripts only), the same
stages (Va 10,000 steps from scratch, Vb resumed to 25,000), the same 0-step held-out pass, held_ids.py, the frozen
s1_score.py on CPU and verify_held.py. Differences, all forced by this PC and logged in NOTES.md:
  - villa main 20d3626e9 built with clang-cl (the team's 0bddf2757 does not compile on Windows);
  - the settings JSON goes to the fitter through FIT_SPIRAL_CONFIG_OVERRIDES_FILE (a two-line local patch in
    fit_spiral.py) because Windows caps an environment value at 32,767 characters and these are ~33,000;
  - one input store and one cache serve both arms (C: has no room for a second 21 GB copy). The store's
    automatic links depend only on the selected objects and the link settings, which both arms share.

  run_b1.py setup                      relocated scorer, inputs and settings of both arms, store check
  run_b1.py rescore-published          rescore the team's published FR20 seed-1 checkpoint and compare (scorer check)
  run_b1.py startup-test               start the NTW fit with 0 training steps (links, packs, startup RAM)
  run_b1.py stage ARM SEED STAGE       ARM ntw|ray, SEED 1|2, STAGE a|b: the fit, its held pass, score, verify
  run_b1.py promote [--seeds 1 2]      the team's promote.py: ray vs ntw
  run_b1.py status                     what has run
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time

ROOT = 'C:/WindInf/b1'
VILLA = f'{ROOT}/villa_main'
SPIRAL = f'{VILLA}/spiral-fitting'
PY = f'{ROOT}/venv/Scripts/python.exe'
SRC = f'{ROOT}/src'                                   # the extracted frozen source (scorer)
SD = f'{ROOT}/score_dl'
UMB = f'{SD}/umbilicus/umbilicus.json'
LINES = f'{SD}/slice_lines/PHerc0332_vcslices.volpkg.json'
GAUGE = f'{SD}/eval/frozen_s1_scorer/winding_gauge.json'
ANCH = f'{SD}/anchors'
SCR = f'{SD}/fr20/scripts'                            # held_ids.py, verify_held.py, holdout_uuids.json
PROMOTE = f'{SD}/eval/promote.py'
COMPARE = f'{SD}/repro/compare_scores.py'
FR20_IN = f'{ROOT}/dl/fr20/inputs'
LAS = f'{ROOT}/data/lasagna/PHerc0332-20251211183505-lasagna-20260724.lasagna.json'
RAYS = f'{ROOT}/data/rays/PHerc0332_whole_scroll_ray_store/store_core230'
STORE = f'{ROOT}/data/m1121seam22_wc21.vcobj'
STORE_SIZE = 21034389504
STORE_SHA = '930b26f1f2a6d95b20434eb67b3ff2c9055bdc04f19411ca3153fa69fec4d476'
PATCH_META = f'{ROOT}/data/patch_meta'
PUB = f'{ROOT}/pub/fr20_s1'

# Triton (installed in the vcr base env) looks for its bundled CUDA toolchain in the venv's own site-packages and
# misses it, and this PC has no CUDA toolkit (CUDA_PATH names a missing v12.5 folder): point CUDA_PATH at the bundle.
TRITON_CUDA = os.environ.get('B1_TRITON_CUDA', os.path.join(sys.base_prefix, 'Lib', 'site-packages', 'triton', 'backends', 'nvidia'))  # base env's triton bundle
# GPU memory cap, as in the team's runs (run_arm.sh: FIT_GPU_FRACTION=0.92 with their gpu_cap_sitecustomize.py on
# PYTHONPATH). Added 7 Dec 13:35 after the uncapped fit filled the 24 GB card and Windows put the rest in shared
# system memory (training fell from about 2 it/s to under 0.1 it/s). 0.6 of 24 GB = 14.7 GB, above the team's 11 GB.
# 7 Dec 14:17: 0.6 ran out at step 30 (torch held 14.17 GiB of live tensors and asked for 286 MiB more), so 0.8 =
# 19.2 GiB; with the CUDA context and the desktop (about 1.3 GiB) the card stays near 20.5 of 24 GiB, no spill.
# 7 Dec 18:00 correction: those 14+ GiB were a leak, not the fit's need: torch 2.13's Transform.inv kept a strong
# reference cycle, so every step's transform (with a 286 MiB flow-lattice copy) waited for the garbage collector.
# pycap_fit/sitecustomize.py restores the 2.12 weakref inverse; the fit then stays flat at 9.4 GiB peak. 0.8 is kept.
# B1_GPU_MEMLOG: our sitecustomize addition logs torch's GPU memory every 30 s (diagnostic only).
PYCAP = 'C:/WindInf/b1/pycap_fit'
GPU_FRACTION = '0.8'
QUEUE = 'D:/VesuviusCTCache/gpuq/queue.txt'
CHAIN = [('ntw', 1, 'a'), ('ntw', 1, 'b'), ('ray', 1, 'a'), ('ray', 1, 'b'),
         ('ntw', 2, 'a'), ('ntw', 2, 'b'), ('ray', 2, 'a'), ('ray', 2, 'b')]
# the team's published NTW (fr20/README.md, status 2026-12-05), seed 1 / seed 2, in points
PUBLISHED_NTW = {1: {'f025': 59.86, 'held_patches': 75.64}, 2: {'f025': 59.78, 'held_patches': 75.89}}
REPRO_TOL = {'f025': 0.4, 'held_patches': 0.8}        # registered 7 Dec 02:30

OUT = f'{ROOT}/run'
ND = f'{OUT}/D'
NW = f'{ND}/work'
CACHE = f'{OUT}/cache'
LOGS = f'{OUT}/logs'
OVR = f'{OUT}/overrides'
AUTHOR = 'b1-replay'

NTW_KEYS = {'input_use_tracks': False}
# windcon experiments/annotation_free/configs/rays_pair36.json, copied exactly (amendment 7 Dec 02:56)
RAY_KEYS = {'dense_spacing_mode': 'winding_model', 'input_use_winding_inference': True,
            'input_use_gradient_magnitude': False, 'loss_weight_dense_spacing': 36,
            'loss_weight_dense_spacing_density': 0, 'shell_min_confidence': 0}
ARMS = {'ntw': ('NTW', NTW_KEYS), 'ray': ('RAY', {**NTW_KEYS, **RAY_KEYS})}
STAGE_FILES = {'a': 'overrides_Va_FR20_s{s}_10k.json', 'b': 'overrides_Vb_FR20_s{s}_25k.json'}
STAGE_TAGS = {'a': 'Va_{p}_s{s}_10k', 'b': 'Vb_{p}_s{s}_25k'}
STAGE_STEPS = {'a': 10000, 'b': 25000}
SUBST = [  # run_main.sh, in its order
    ('/home/djosey/Documents/villa/spiral-fitting/.venv/bin/python', PY),
    ('/home/djosey/Documents/villa/spiral-fitting', f'{SRC}/spiral-fitting'),
    ('/media/djosey/nvme4/fibers/PHerc0332_vcslices.volpkg.json', LINES),
    ('/media/djosey/nvme4/spiral_0332/work', NW),
    ('/media/djosey/nvme4/spiral_0332', ND),
]


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def log(msg, path=f'{LOGS}/b1_chain.log'):
    os.makedirs(LOGS, exist_ok=True)
    line = f'{now()} {msg}'
    print(line, flush=True)
    with open(path, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def die(msg):
    log(f'FAILED: {msg}')
    sys.exit(1)


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


# ---------------------------------------------------------------- setup
def relocate_scorer():
    """run_main.sh: copy work/, the gauge and the anchor records; replace the five workstation constants in the
    copied .py/.sh files only; refuse if any workstation path remains in them."""
    if os.path.isdir(NW):
        shutil.rmtree(NW)
    os.makedirs(f'{ND}/dataset', exist_ok=True)
    os.makedirs(f'{ND}/out', exist_ok=True)
    shutil.copy2(UMB, f'{ND}/dataset/umbilicus.json')
    shutil.copytree(f'{SRC}/work', NW)
    shutil.copy2(GAUGE, f'{NW}/winding_gauge.json')
    os.makedirs(f'{NW}/s1_trim', exist_ok=True)
    for f in ('anchors_train_records.json', 'anchors_held_records.json'):
        shutil.copy2(f'{ANCH}/{f}', f'{NW}/s1_trim/{f}')
    code = [os.path.join(d, f) for d, _, fs in os.walk(NW) for f in fs if f.endswith(('.py', '.sh'))]
    left = []
    for p in code:
        t = open(p, encoding='utf-8', newline='').read()
        for old, new in SUBST:
            t = t.replace(old, new)
        if '/media/djosey' in t or '/home/djosey' in t:
            left.append(p)
        open(p, 'w', encoding='utf-8', newline='').write(t)
    if left:
        die(f'workstation paths remain after substitution in: {left}')
    log(f'scorer relocated to {NW} ({len(code)} code files)')


def write_inputs():
    d = json.load(open(f'{FR20_IN}/spiral-inputs.json'))
    d['umbilicus']['path'] = UMB
    d['lasagna']['manifest'] = LAS
    json.dump(d, open(f'{OUT}/spiral-inputs-ntw.json', 'w'), indent=2)
    d['winding_inference'] = RAYS
    json.dump(d, open(f'{OUT}/spiral-inputs-ray.json', 'w'), indent=2)


def write_overrides():
    os.makedirs(OVR, exist_ok=True)
    for arm, (prefix, keys) in ARMS.items():
        for s in (1, 2):
            for st in ('a', 'b'):
                base = json.load(open(f'{FR20_IN}/{STAGE_FILES[st].format(s=s)}'))
                clash = {k: base[k] for k in keys if k in base and base[k] != keys[k]}
                c = {**base, **keys}
                tag = STAGE_TAGS[st].format(p=prefix, s=s)
                json.dump(c, open(f'{OVR}/overrides_{tag}.json', 'w'), indent=1)
                h = dict(c)
                h['object_store_patch_exclude_uuids'] = []
                json.dump(h, open(f'{OVR}/overrides_Hx_{tag}.json', 'w'), indent=1)
                if clash:
                    log(f'{tag}: arm keys replace FR20 values {clash}')


def check_store():
    marker = f'{OUT}/store_verified.json'
    st = os.stat(STORE)
    if os.path.exists(marker):
        m = json.load(open(marker))
        if m.get('pristine_sha256') == STORE_SHA:
            return  # verified before the first start; the fits write links into it since
    if st.st_size != STORE_SIZE:
        die(f'store size {st.st_size} != {STORE_SIZE} (download not complete?)')
    got = sha256(STORE)
    if got != STORE_SHA:
        die(f'store sha256 {got} != published {STORE_SHA}')
    json.dump({'pristine_sha256': got, 'size': st.st_size, 'verified': now()}, open(marker, 'w'))
    log(f'store verified: sha256 {got[:16]}... size {st.st_size}')


def setup():
    os.makedirs(OUT, exist_ok=True)
    relocate_scorer()
    write_inputs()
    write_overrides()
    log('setup done (inputs + overrides written)')


# ---------------------------------------------------------------- running things
class Peak:
    """Samples the child's process tree: peak working set and peak private (commit) bytes, and machine RAM."""
    def __init__(self, pid):
        self.pid, self.ws, self.priv, self.sys_used, self.stop = pid, 0, 0, 0, False
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()

    def run(self):
        try:
            import psutil
        except ImportError:
            return
        while not self.stop:
            try:
                p = psutil.Process(self.pid)
                procs = [p] + p.children(recursive=True)
                ws = priv = 0
                for q in procs:
                    try:
                        mi = q.memory_info()
                        ws += mi.rss
                        priv += getattr(mi, 'private', mi.vms)
                    except psutil.Error:
                        pass
                self.ws, self.priv = max(self.ws, ws), max(self.priv, priv)
                self.sys_used = max(self.sys_used, psutil.virtual_memory().used)
            except Exception:
                pass
            time.sleep(2)

    def done(self):
        self.stop = True
        return f'peak working set {self.ws / 1e9:.1f} GB, peak private {self.priv / 1e9:.1f} GB, ' \
               f'machine RAM in use peak {self.sys_used / 1e9:.1f} GB'


def run_dir(tag):
    # The fit names its folder <date>_<scroll>_slice-<z0>-<z1>_<N>-patch_<tag>. Match the tag EXACTLY: the old
    # '*_<tag>' glob also matched the held pass folder '..._<N>-patch_Hx_<tag>', which sorts last when its N is
    # larger (183176 > 182380), so stage b looked for its parent checkpoint in the held folder (fixed 7 Dec 22:04).
    c = sorted(p for p in glob.glob(f'{ND}/out/*-patch_{tag}')
               if os.path.basename(p).split('-patch_', 1)[-1] == tag)
    return c[-1] if c else None


def fit(tag, overrides_file, inputs, parent_tag=None):
    if run_dir(tag) and os.path.exists(f'{run_dir(tag)}/checkpoint_fitted.ckpt'):
        log(f'{tag}: already finished at {run_dir(tag)}; not rerun')
        return run_dir(tag)
    if run_dir(tag):
        die(f'{tag}: an unfinished run folder exists ({run_dir(tag)}); each fit runs once - look before rerunning')
    env = {k: v for k, v in os.environ.items() if not k.startswith('FIT_SPIRAL_') and k != 'CUDA_HOME'}
    env.update(CUDA_PATH=TRITON_CUDA, FIT_SPIRAL_CONFIG_OVERRIDES_FILE=overrides_file, FIT_SPIRAL_OUT_DIR=f'{ND}/out',
               FIT_SPIRAL_RUN_TAG=tag, WANDB_MODE='disabled',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True', PYTHONUNBUFFERED='1',
               FIT_GPU_FRACTION=GPU_FRACTION, B1_GPU_MEMLOG=f'{LOGS}/gpumem_{tag}.log', B1_GC_GUARD_GIB='15',
               PYTHONPATH=PYCAP + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else ''))
    if parent_tag:
        pr = run_dir(parent_tag)
        ck = pr and f'{pr}/checkpoint_fitted.ckpt'
        if not ck or not os.path.exists(ck):
            die(f'no parent checkpoint for {tag} ({parent_tag})')
        env['FIT_SPIRAL_RESUME_PATH'] = ck
    cmd = [PY, 'fit_spiral.py', '--inputs', inputs, '--object-store', STORE,
           '--object-store-author', AUTHOR, '--cache', CACHE]
    log(f'=== {tag}' + (f' from {parent_tag}' if parent_tag else ''))
    t0 = time.time()
    with open(f'{LOGS}/fit_{tag}.log', 'w', encoding='utf-8') as lf:
        p = subprocess.Popen(cmd, cwd=SPIRAL, env=env, stdout=lf, stderr=subprocess.STDOUT)
        pk = Peak(p.pid)
        rc = p.wait()
    mem = pk.done()
    txt = open(f'{LOGS}/fit_{tag}.log', encoding='utf-8', errors='replace').read()
    log(f'{tag} exited {rc}; tracebacks {txt.count("Traceback")}; wall {(time.time() - t0) / 60:.0f} min; {mem}')
    if rc != 0:
        die(f'{tag} failed (see {LOGS}/fit_{tag}.log)')
    return run_dir(tag)


def score(rd):
    env = dict(os.environ, SPIRAL_ROOT=f'{SRC}/spiral-fitting', WORK_ROOT=NW, CUDA_VISIBLE_DEVICES='')
    cmd = [PY, f'{NW}/s1/s1_score.py', rd, '--out', f'{rd}/scores_trim.json',
           '--train-records', f'{NW}/s1_trim/anchors_train_records.json',
           '--held-records', f'{NW}/s1_trim/anchors_held_records.json']
    name = os.path.basename(rd)
    with open(f'{LOGS}/score_{name}.log', 'w', encoding='utf-8') as lf:
        rc = subprocess.call(cmd, cwd=f'{NW}/s1', env=env, stdout=lf, stderr=subprocess.STDOUT)
    if rc != 0:
        die(f'scoring of {name} failed (see {LOGS}/score_{name}.log)')


def stage(arm, seed, st):
    prefix, _ = ARMS[arm]
    tag = STAGE_TAGS[st].format(p=prefix, s=seed)
    parent = STAGE_TAGS['a'].format(p=prefix, s=seed) if st == 'b' else None
    inputs = f'{OUT}/spiral-inputs-{arm}.json'
    check_store()
    fit(tag, f'{OVR}/overrides_{tag}.json', inputs, parent)
    held = f'Hx_{tag}'
    fit(held, f'{OVR}/overrides_{held}.json', inputs, tag)
    hd = run_dir(held)
    r = subprocess.run([PY, f'{SCR}/held_ids.py', hd], capture_output=True, text=True)
    log(r.stdout.strip() or r.stderr.strip())
    if r.returncode:
        die(f'held_ids failed for {held}')
    score(hd)
    v = subprocess.run([PY, f'{SCR}/verify_held.py', f'{run_dir(tag)}/checkpoint_fitted.ckpt', hd,
                        str(STAGE_STEPS[st])], capture_output=True, text=True)
    log(f'TSCORE {tag} {v.stdout.strip()} {v.stderr.strip()[-300:]}')
    if v.returncode:
        die(f'verify_held failed for {tag}')
    s = json.load(open(f'{hd}/scores_trim.json'))
    pts = {'f025': s['slice']['windows']['all']['f025'] * 100, 'f05': s['slice']['windows']['all']['f05'] * 100,
           'held_patches': s['held_patches']['fraction'] * 100,
           'held_off': s['anchors_held']['equal_fiber_off_rate'] * 100}
    json.dump({'tag': tag, 'run': run_dir(tag), 'held_run': hd, 'tscore': v.stdout.strip(), 'points': pts,
               'when': now()}, open(f'{OUT}/done_{tag}.json', 'w'), indent=1)
    cleanup(tag, hd, parent)
    return pts


def free_gb():
    return shutil.disk_usage('C:/').free / 1e9


def cleanup(tag, held_dir, parent_tag):
    """Disk (C: keeps >= 25 GB free): the held pass's checkpoint is the parent model unchanged (verify_held checked
    the hash), so it goes; a Va checkpoint goes once its Vb stage is verified; periodic checkpoints beside a
    checkpoint_fitted.ckpt go. Scores, satisfied_fitted.json, logs and the final Vb checkpoints stay."""
    gone = []
    for p in glob.glob(f'{held_dir}/*.ckpt'):
        gone.append(p)
    rd = run_dir(tag)
    for p in glob.glob(f'{rd}/*.ckpt') + glob.glob(f'{rd}/**/*.ckpt', recursive=True):
        if os.path.basename(p) != 'checkpoint_fitted.ckpt' and p not in gone:
            gone.append(p)
    if parent_tag:
        gone += glob.glob(f'{run_dir(parent_tag)}/**/*.ckpt', recursive=True)
    size = 0
    for p in sorted(set(gone)):
        size += os.path.getsize(p)
        os.remove(p)
    log(f'cleanup after {tag}: removed {len(set(gone))} checkpoint files, {size / 1e9:.1f} GB; C: free {free_gb():.1f} GB')
    dedupe_manifests(f'{ND}/out')


def dedupe_manifests(out_root):
    """Disk (added 7 Dec 21:12, NOTES): every run writes object_store_inputs.json (~0.34 GB), the object-store input
    manifest. Checkpoints carry the same manifest and nothing on the CLI path reads the file back, so runs with the
    same inputs only repeat bytes: keep the OLDEST copy of each content and replace each later identical copy with a
    small .sha256 note naming the kept copy. Different contents are all kept."""
    kept, freed, removed = {}, 0, 0
    for p in sorted(glob.glob(f'{out_root}/*/object_store_inputs.json'), key=os.path.getmtime):
        h = sha256(p)
        if h not in kept:
            kept[h] = p
            continue
        size = os.path.getsize(p)
        with open(p + '.sha256', 'w', encoding='utf-8', newline='\n') as f:
            f.write(f'{h}  object_store_inputs.json (identical copy kept at {kept[h]})\n')
        os.remove(p)
        freed += size
        removed += 1
    log(f'manifest dedupe: {len(kept)} distinct manifests kept, {removed} identical copies removed '
        f'({freed / 1e9:.2f} GB); C: free {free_gb():.1f} GB')


def repro_gate(seed, pts):
    """Registered: our NTW control within 0.4 points f025 and 0.8 points held patches of the published NTW,
    else stop (the pipeline differs; rays are not judged)."""
    ref = PUBLISHED_NTW[seed]
    d = {k: pts[k] - ref[k] for k in REPRO_TOL}
    ok = all(abs(d[k]) <= REPRO_TOL[k] for k in REPRO_TOL)
    log(f'REPRO seed {seed}: f025 {pts["f025"]:.2f} vs {ref["f025"]} ({d["f025"]:+.2f}), held patches '
        f'{pts["held_patches"]:.2f} vs {ref["held_patches"]} ({d["held_patches"]:+.2f}) -> '
        + ('within tolerance' if ok else 'OUTSIDE tolerance: B1 STOPS (registered repro check failed)'))
    return ok


def queue_next(arm, seed, st):
    i = CHAIN.index((arm, seed, st))
    if i + 1 >= len(CHAIN):
        line = f'"{PY}" -I "{os.path.abspath(__file__)}" promote'.replace(os.sep, '/')
    else:
        a, s2, t2 = CHAIN[i + 1]
        line = f'"{PY}" -I "{os.path.abspath(__file__)}" stage {a} {s2} {t2} --chain'.replace(os.sep, '/')
    with open(QUEUE, 'a', encoding='utf-8', newline='\n') as f:   # LF only; appended at the tail, so other jobs
        f.write(line + '\n')                                      # queued meanwhile run first
    log(f'queued next: {line}')


def gpu_smoke():
    """30 s check through the queue: CUDA in torch, and a Triton kernel compiled and run with the bundled toolchain."""
    os.environ['CUDA_PATH'] = TRITON_CUDA
    os.environ.pop('CUDA_HOME', None)
    import torch
    import triton
    import triton.language as tl
    assert torch.cuda.is_available(), 'CUDA not available to torch'
    free, total = torch.cuda.mem_get_info()

    @triton.jit
    def add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(o_ptr + i, tl.load(x_ptr + i, mask=m) + tl.load(y_ptr + i, mask=m), mask=m)

    x = torch.rand(100000, device='cuda')
    y = torch.rand(100000, device='cuda')
    o = torch.empty_like(x)
    add[(triton.cdiv(x.numel(), 1024),)](x, y, o, x.numel(), BLOCK=1024)
    torch.cuda.synchronize()
    err = (o - (x + y)).abs().max().item()
    assert err == 0, f'triton kernel wrong: max err {err}'
    sys.path.insert(0, SPIRAL)
    import gap_triton, flow_triton, flow_grad_smoothing  # noqa: F401  (import only)
    log(f'gpu-smoke ok: {torch.cuda.get_device_name(0)}, {free / 1e9:.1f} of {total / 1e9:.1f} GB free, '
        f'torch {torch.__version__}, triton {triton.__version__}, kernel exact')


def startup_test():
    """The NTW seed-1 Va settings with 0 training steps: the first start (links into the store, Lasagna packs into
    the cache) and its RAM peak. Not one of the registered fits; its run folder is deleted afterwards."""
    check_store()
    c = json.load(open(f'{OVR}/overrides_Va_NTW_s1_10k.json'))
    c['optimizer_num_training_steps'] = 0
    p = f'{OVR}/overrides_startup_test.json'
    json.dump(c, open(p, 'w'), indent=1)
    tag = f'startup_test_{time.strftime("%m%d_%H%M")}'
    rd = fit(tag, p, f'{OUT}/spiral-inputs-ntw.json')
    if rd and os.path.isdir(rd):
        shutil.rmtree(rd)
        log(f'{tag}: run folder deleted (test only)')


def rescore_published():
    rd = f'{OUT}/published/s1'
    os.makedirs(rd, exist_ok=True)
    for f in ('checkpoint_fitted.ckpt', 'satisfied_fitted.json'):
        if not os.path.exists(f'{rd}/{f}'):
            shutil.copy2(f'{PUB}/{f}', f'{rd}/{f}')
    score(rd)
    r = subprocess.run([PY, COMPARE, f'{PUB}/scores_trim.json', f'{rd}/scores_trim.json'],
                       capture_output=True, text=True)
    open(f'{rd}/compare.txt', 'w').write(r.stdout + r.stderr)
    log(f'rescore-published: compare exit {r.returncode}; ' + (r.stdout.strip().splitlines() or [''])[-1])


def promote(seeds):
    """promote.py with its two workstation constants pointed here (copied, not edited in place)."""
    t = open(PROMOTE, encoding='utf-8').read()
    for old, new in SUBST[2:]:
        t = t.replace(old, new)
    if '/media/djosey' in t:
        die('workstation path left in promote.py copy')
    p = f'{OUT}/promote_local.py'
    open(p, 'w', encoding='utf-8').write(t)
    cand = [f'{run_dir("Hx_" + STAGE_TAGS["b"].format(p="RAY", s=s))}/scores_trim.json' for s in seeds]
    ref = [f'{run_dir("Hx_" + STAGE_TAGS["b"].format(p="NTW", s=s))}/scores_trim.json' for s in seeds]
    out = f'{OUT}/promote_RAY_vs_NTW.json'
    r = subprocess.run([PY, p, '--cand', *cand, '--ref', *ref, '--mode', 'promote', '--patch-meta-dir', PATCH_META,
                        '--out', out], capture_output=True, text=True, cwd=NW)
    open(f'{OUT}/promote_RAY_vs_NTW.txt', 'w').write(r.stdout + r.stderr)
    log(f'promote exit {r.returncode}: ' + ' | '.join(r.stdout.strip().splitlines()[-3:]))


def status():
    for f in sorted(glob.glob(f'{OUT}/done_*.json')):
        d = json.load(open(f))
        print(d['tag'], d['when'], d['tscore'])
    if os.path.exists(f'{LOGS}/b1_chain.log'):
        print(''.join(open(f'{LOGS}/b1_chain.log', encoding='utf-8').readlines()[-8:]))


if __name__ == '__main__':
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a[0] == 'setup':
        setup()
    elif a[0] == 'rescore-published':
        rescore_published()
    elif a[0] == 'startup-test':
        startup_test()
    elif a[0] == 'verify-store':
        check_store()
    elif a[0] == 'gpu-smoke':
        gpu_smoke()
    elif a[0] == 'stage' and len(a) in (4, 5) and a[1] in ARMS and a[2] in ('1', '2') and a[3] in ('a', 'b'):
        if os.path.exists(f'{OUT}/STOP'):
            die(f'{OUT}/STOP exists: stage {" ".join(a[1:4])} not started')
        pts = stage(a[1], int(a[2]), a[3])
        if a[1] == 'ntw' and a[3] == 'b' and not repro_gate(int(a[2]), pts):
            open(f'{OUT}/STOP', 'w').write(f'repro check failed {now()}\n')
            sys.exit(2)
        if len(a) == 5 and a[4] == '--chain':
            queue_next(a[1], int(a[2]), a[3])
    elif a[0] == 'promote':
        promote([int(x) for x in a[2:]] if len(a) > 2 and a[1] == '--seeds' else [1, 2])
    elif a[0] == 'status':
        status()
    else:
        sys.exit(__doc__)
