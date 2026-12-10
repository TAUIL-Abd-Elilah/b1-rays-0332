"""mem_guard.py FIT_PID [--dry]: protects the PC while a B1 fit runs. Every 5 s it reads the system commit charge and
limit (GetPerformanceInfo) and the free space of C: and of each page-file drive. It stops OUR fit (the given pid and
its children only) when:
  - the commit charge comes within 6 GB of the CEILING: physical memory plus every page file's MAXIMUM size (the
    PagingFiles registry value; here d:\\pagefile.sys 40960 65536 MB, so ~103 GB). Windows grows the page file on
    demand, so the current limit (77-79 GB on 7 Dec) is not the wall; the first version compared against the current
    limit and stopped a finished 10k fit 31 s into its final evaluation with ~20 GB of real headroom left.
    If a page file has no fixed maximum (system-managed), the old rule applies: within 2 GB of the current limit.
  - a page-file drive drops below 12 GB free (the growing page file needs room), or C: below 20 GB free.
Prints the ceiling at start, one line on each new peak band (every 5 GB of fit private memory) and one line each time
the commit limit grows; exits when the fit ends or after stopping it. --dry prints the computed numbers and exits.
Version 2, 7 Dec 2026 (version 1 backed up at C:/WindInf/b1/backup/mem_guard.py.before_ceiling_1207)."""
import ctypes
import os
import shutil
import sys
import time
import winreg
from ctypes import wintypes

import psutil

MARGIN_GB = 6.0
PAGEFILE_DRIVE_FLOOR_GB = 12.0
C_FLOOR_GB = 20.0
POLL_S = 5


class PERF(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('CommitTotal', ctypes.c_size_t), ('CommitLimit', ctypes.c_size_t),
                ('CommitPeak', ctypes.c_size_t), ('PhysicalTotal', ctypes.c_size_t),
                ('PhysicalAvailable', ctypes.c_size_t), ('SystemCache', ctypes.c_size_t),
                ('KernelTotal', ctypes.c_size_t), ('KernelPaged', ctypes.c_size_t),
                ('KernelNonpaged', ctypes.c_size_t), ('PageSize', ctypes.c_size_t),
                ('HandleCount', wintypes.DWORD), ('ProcessCount', wintypes.DWORD), ('ThreadCount', wintypes.DWORD)]


def perf():
    p = PERF()
    p.cb = ctypes.sizeof(p)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), p.cb)
    g = p.PageSize / 1e9
    return p.CommitTotal * g, p.CommitLimit * g, p.PhysicalAvailable * g, p.PhysicalTotal * g


def pagefile_max():
    """(sum of the page files' maximum sizes in GB, their drive roots), or (None, roots) if any page file has no
    fixed maximum."""
    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r'SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management')
        lines, _ = winreg.QueryValueEx(key, 'PagingFiles')
    except OSError:
        return None, []
    total, roots = 0.0, []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0].startswith('?') or len(parts) < 3 or not parts[2].isdigit() or int(parts[2]) <= 0:
            return None, sorted(set(roots))
        total += int(parts[2]) * 2 ** 20 / 1e9
        roots.append(parts[0][:2].upper() + '/')
    return (total if roots else None), sorted(set(roots))


def free_gb(root):
    return shutil.disk_usage(root).free / 1e9


pid = int(sys.argv[1])
pf_max, pf_roots = pagefile_max()
commit, limit, avail, phys = perf()
ceiling = phys + pf_max if pf_max else None
if os.environ.get('B1_GUARD_TEST_CEILING'):  # test hook only: forces a low ceiling to exercise the stop path
    ceiling = float(os.environ['B1_GUARD_TEST_CEILING'])
rule = (f'stop at commit > {ceiling - MARGIN_GB:.1f} GB (ceiling {ceiling:.1f} = RAM {phys:.1f} + page file max '
        f'{pf_max:.1f}) or page-file drive {",".join(pf_roots)} < {PAGEFILE_DRIVE_FLOOR_GB:.0f} GB free'
        if ceiling else 'page file has no fixed maximum: stop within 2 GB of the current commit limit')
print(f'{time.strftime("%H:%M")} guard v2 for pid {pid}: {rule}; or C: < {C_FLOOR_GB:.0f} GB free. Now commit '
      f'{commit:.1f}/{limit:.1f} GB, RAM available {avail:.1f} GB, ' +
      ', '.join(f'{r} free {free_gb(r):.1f} GB' for r in sorted(set(pf_roots + ['C:/']))), flush=True)
if '--dry' in sys.argv:
    sys.exit(0)
band = 0
last_limit = limit
while True:
    try:
        fit = psutil.Process(pid)
        # the whole tree: a venv python.exe is a ~1 MB launcher whose child is the real interpreter
        priv = 0.0
        for q in [fit] + fit.children(recursive=True):
            try:
                priv += q.memory_info().private / 1e9
            except psutil.Error:
                pass
    except psutil.Error:
        print(time.strftime('%H:%M'), 'fit process ended; guard exits', flush=True)
        break
    commit, limit, avail, _ = perf()
    cfree = free_gb('C:/')
    pfree = {r: free_gb(r) for r in pf_roots}
    if int(priv // 5) > band or limit > last_limit + 0.5:
        band = max(band, int(priv // 5))
        grew = f' (commit limit grew from {last_limit:.1f})' if limit > last_limit + 0.5 else ''
        last_limit = max(last_limit, limit)
        print(f'{time.strftime("%H:%M:%S")} fit private {priv:.1f} GB; commit {commit:.1f}/{limit:.1f} GB{grew}; '
              f'RAM available {avail:.1f} GB; C: free {cfree:.1f} GB' +
              ''.join(f'; {r} free {f:.1f} GB' for r, f in pfree.items() if r != 'C:/'), flush=True)
    why = None
    if ceiling and commit > ceiling - MARGIN_GB:
        why = f'commit {commit:.1f} GB, within {MARGIN_GB:.0f} GB of the {ceiling:.1f} GB ceiling'
    elif not ceiling and commit > limit - 2:
        why = f'commit {commit:.1f} of {limit:.1f} GB'
    elif any(f < PAGEFILE_DRIVE_FLOOR_GB for f in pfree.values()):
        why = 'page-file drive ' + ', '.join(f'{r} {f:.1f} GB' for r, f in pfree.items()) + ' free'
    elif cfree < C_FLOOR_GB:
        why = f'C: free {cfree:.1f} GB'
    if why:
        for q in fit.children(recursive=True) + [fit]:
            try:
                q.kill()
            except psutil.Error:
                pass
        print(f'{time.strftime("%H:%M:%S")} STOPPED OUR FIT (pid {pid}): {why}; fit private was {priv:.1f} GB',
              flush=True)
        break
    time.sleep(POLL_S)
