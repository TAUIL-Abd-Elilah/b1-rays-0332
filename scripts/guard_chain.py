"""guard_chain.py: attaches mem_guard.py to every B1 fit_spiral.py process until the chain is over.

Every 10 s it looks for the topmost python.exe whose command line runs fit_spiral.py (the venv launcher; its child is
the interpreter) and runs mem_guard.py on it, appending to C:/WindInf/b1/run/logs/mem_guard.log. Exits when
C:/WindInf/b1/run/STOP or C:/WindInf/b1/run/promote_RAY_vs_NTW.txt exists, or after 72 h. Started detached
(7 Dec 2026) so a session restart cannot leave a fit unguarded. Only processes whose command line runs fit_spiral.py
are ever handed to the guard."""
import os
import subprocess
import time

import psutil

PY = 'C:/WindInf/b1/venv/Scripts/python.exe'
GUARD = 'D:/WindInf/b1_scripts/mem_guard.py'
LOG = 'C:/WindInf/b1/run/logs/mem_guard.log'
STOP = 'C:/WindInf/b1/run/STOP'
DONE = 'C:/WindInf/b1/run/promote_RAY_vs_NTW.txt'


def runs_fit(p):
    try:
        return (p.name().lower() == 'python.exe'
                and any(a.replace('\\', '/').endswith('fit_spiral.py') for a in (p.cmdline() or [])))
    except psutil.Error:
        return False


def find_fit():
    for p in psutil.process_iter():
        if runs_fit(p):
            try:
                parent = p.parent()
            except psutil.Error:
                parent = None
            if parent is not None and runs_fit(parent):
                continue   # the interpreter under a launcher: guard the launcher (the guard sums the tree)
            return p.pid
    return None


def note(msg):
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} guard_chain: {msg}\n')


note(f'started (pid {os.getpid()})')
t_end = time.time() + 72 * 3600
guarded = set()
while time.time() < t_end:
    if os.path.exists(STOP) or os.path.exists(DONE):
        note('STOP or promote output present; exiting')
        break
    pid = find_fit()
    if pid is not None and pid not in guarded:
        guarded.add(pid)
        try:
            cmd = ' '.join(psutil.Process(pid).cmdline()[1:])[:300]
        except psutil.Error:
            cmd = '?'
        note(f'guarding fit pid {pid}: {cmd}')
        with open(LOG, 'a', encoding='utf-8') as f:
            subprocess.call([PY, '-I', GUARD, str(pid)], stdout=f, stderr=subprocess.STDOUT)
        note(f'guard for pid {pid} returned')
        continue
    time.sleep(10)
else:
    note('72 h limit reached; exiting')
