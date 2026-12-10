"""results_table.py: B1 results as a markdown table, read from the held passes' scores_trim.json (frozen scorer).

Prints one row per arm/seed/stage in the registered order (TBD where a stage has not finished), the repro gate
lines from the chain log and the promote verdict if it exists. Read-only.
    python -I D:/WindInf/b1_scripts/results_table.py
"""
import glob
import json
import os
import re

ND = 'C:/WindInf/b1/run/D'
LOG = 'C:/WindInf/b1/run/logs/b1_chain.log'
PROMOTE_TXT = 'C:/WindInf/b1/run/promote_RAY_vs_NTW.txt'
ORDER = [('NTW', 1), ('RAY', 1), ('NTW', 2), ('RAY', 2)]
STAGES = [('a', '10k', 'Va_{p}_s{s}_10k'), ('b', '25k', 'Vb_{p}_s{s}_25k')]


def held_scores(tag):
    want = f'Hx_{tag}'
    c = sorted(p for p in glob.glob(f'{ND}/out/*-patch_{want}')
               if os.path.basename(p).split('-patch_', 1)[-1] == want)
    f = f'{c[-1]}/scores_trim.json' if c else None
    return json.load(open(f)) if f and os.path.isfile(f) else None


print('| arm | seed | stage | f025 | f05 | held patches | held fibre off | jumps / 1k |')
print('|-----|------|-------|------|-----|--------------|----------------|------------|')
for arm, seed in ORDER:
    for st, steps, pat in STAGES:
        s = held_scores(pat.format(p=arm, s=seed))
        if s is None:
            print(f'| {arm} | {seed} | {st} ({steps}) | TBD | | | | |')
            continue
        w = s['slice']['windows']['all']
        print(f"| {arm} | {seed} | {st} ({steps}) | {w['f025'] * 100:.2f} | {w['f05'] * 100:.2f} | "
              f"{s['held_patches']['fraction'] * 100:.2f} | {s['anchors_held']['equal_fiber_off_rate'] * 100:.2f} | "
              f"{w['jumps_per_1k']:.2f} |")
print()
if os.path.isfile(LOG):
    for line in open(LOG, encoding='utf-8', errors='replace'):
        if re.search(r'REPRO seed|promote exit', line):
            print('-', line.strip())
if os.path.isfile(PROMOTE_TXT):
    v = [l for l in open(PROMOTE_TXT, encoding='utf-8', errors='replace') if l.startswith('VERDICT')]
    print('- promote.py:', v[-1].strip() if v else 'no VERDICT line')
