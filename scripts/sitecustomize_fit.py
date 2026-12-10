"""Loaded at interpreter start when this folder is on PYTHONPATH. With FIT_GPU_FRACTION set, and only when the process is
fit_spiral.py, caps its torch CUDA memory at that fraction of the card, so a fit cannot take the desktop's share: past the cap
torch raises its ordinary out-of-memory error. Other Python tools started by the chain are left alone and print nothing.
The fitter's code is untouched."""
import os, sys
_f = os.environ.get('FIT_GPU_FRACTION')
if _f and any(a.endswith('fit_spiral.py') for a in getattr(sys, 'orig_argv', [])):
    import torch
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(_f))
        print(f'GPU memory cap: {float(_f):.2f} of the card for this process', flush=True)
        # ======================================================================================================
        # B1 additions, 7 Dec (not in the team's file; their file verbatim: C:/WindInf/b1/backup/sitecustomize.py.team_verbatim)
        # ======================================================================================================
        import atexit, threading, time, weakref, gc as _b1_gc

        # 1. torch 2.13 inverse-transform fix (17:35). torch 2.13.0 changed Transform.inv and ComposeTransform.inv to
        #    keep a STRONG reference to the inverse, while the inverse keeps one to the transform: a reference cycle.
        #    The fitter builds a new flow transform every step and calls .inv on it, so each step's transform (with its
        #    cached integrator and a 286 MiB copy of the flow lattice) waited for Python's cycle collector; B1 starts #4
        #    and #5 ran out of GPU memory by step 30-48. torch 2.11.0 (the team's, spiral-fitting/uv.lock) and 2.12.0
        #    keep a weak reference. These two properties are the v2.12.0 code verbatim (the only functional change in
        #    torch/distributions/transforms.py between 2.12.0 and 2.13.0); math and results are unchanged.
        import torch.distributions.transforms as _b1_tdt

        def _b1_transform_inv(self):
            inv = None
            if self._inv is not None:
                inv = self._inv() if isinstance(self._inv, weakref.ReferenceType) else self._inv
            if inv is None:
                inv = _b1_tdt._InverseTransform(self)
                self._inv = weakref.ref(inv)
            return inv

        def _b1_compose_inv(self):
            inv = None
            if self._inv is not None:
                inv = self._inv() if isinstance(self._inv, weakref.ReferenceType) else self._inv
            if inv is None:
                inv = _b1_tdt.ComposeTransform([p.inv for p in reversed(self.parts)])
                self._inv = weakref.ref(inv)
                inv._inv = weakref.ref(self)
            return inv

        _b1_tdt.Transform.inv = property(_b1_transform_inv, doc=_b1_tdt.Transform.inv.__doc__)
        _b1_tdt.ComposeTransform.inv = property(_b1_compose_inv)
        print('B1: torch Transform.inv / ComposeTransform.inv use weak references (torch 2.12 behaviour)', flush=True)

        _b1_log = os.environ.get('B1_GPU_MEMLOG')

        def _b1_mem_line():
            g = float(2 ** 30)
            return (f'{time.strftime("%H:%M:%S")} allocated {torch.cuda.memory_allocated() / g:.2f} '
                    f'peak {torch.cuda.max_memory_allocated() / g:.2f} '
                    f'reserved {torch.cuda.memory_reserved() / g:.2f} '
                    f'peak_reserved {torch.cuda.max_memory_reserved() / g:.2f} GiB')

        def _b1_note(msg):
            if not _b1_log:
                return
            try:
                with open(_b1_log, 'a') as fh:
                    fh.write(f'{time.strftime("%H:%M:%S")} {msg}\n')
            except Exception:
                pass

        def _b1_gc_once(tag):
            g = float(2 ** 30)
            a = torch.cuda.memory_allocated() / g
            t0 = time.time()
            n = _b1_gc.collect()
            dt = time.time() - t0
            b = torch.cuda.memory_allocated() / g
            _b1_note(f'{tag}: gc.collect found {n} unreachable in {dt:.1f} s; allocated {a:.2f} -> {b:.2f} GiB')
            return a, b

        # 2. Memory log (14:17): every 30 s append torch's GPU memory to B1_GPU_MEMLOG; print it at exit. Reads only.
        if _b1_log:
            def _b1_mem_loop():
                while True:
                    time.sleep(30)
                    _b1_note(_b1_mem_line()[9:])

            def _b1_mem_exit():
                try:
                    print('B1 GPU memory at exit: ' + _b1_mem_line(), flush=True)
                except Exception:
                    pass

            threading.Thread(target=_b1_mem_loop, name='b1-gpu-memlog', daemon=True).start()
            atexit.register(_b1_mem_exit)

        # 3. Safety net (17:35): with B1_GC_GUARD_GIB set, run gc.collect() when torch holds more than that many GiB
        #    (checked every 2 s). gc only frees unreachable objects, so results do not change. If a collection frees
        #    under 0.5 GiB the threshold moves 2 GiB above the current level, so real memory use never causes
        #    repeated futile collections.
        _b1_guard = os.environ.get('B1_GC_GUARD_GIB')
        if _b1_guard:
            def _b1_guard_loop():
                g = float(2 ** 30)
                limit = float(_b1_guard)
                while True:
                    time.sleep(2)
                    try:
                        if torch.cuda.memory_allocated() / g > limit:
                            a, b = _b1_gc_once(f'GC GUARD (limit {limit:.1f})')
                            if a - b < 0.5:
                                limit = a + 2.0
                    except Exception as exc:
                        _b1_note(f'GC GUARD error {exc!r}')
                        time.sleep(30)

            threading.Thread(target=_b1_guard_loop, name='b1-gc-guard', daemon=True).start()

        # 4. Leak diagnostic (16:43), used once for start #6: only with B1_GPU_MEMSNAP set AND the flag file
        #    C:/WindInf/b1/run/SNAP_ON present. Records allocation stacks above B1_SNAP_START GiB, writes the allocator
        #    snapshot above B1_SNAP_DUMP GiB, then logs what gc.collect() frees and collects again at each crossing.
        _b1_snap = os.environ.get('B1_GPU_MEMSNAP')
        if _b1_snap and os.path.exists('C:/WindInf/b1/run/SNAP_ON'):
            _snap_start = float(os.environ.get('B1_SNAP_START', '9.0'))
            _snap_dump = float(os.environ.get('B1_SNAP_DUMP', '13.0'))

            def _b1_snap_loop():
                g = float(2 ** 30)
                phase = 0
                while True:
                    time.sleep(2)
                    try:
                        a = torch.cuda.memory_allocated() / g
                        if phase == 0 and a > _snap_start:
                            torch.cuda.memory._record_memory_history(
                                enabled='all', context='alloc', stacks='python', max_entries=200000)
                            phase = 1
                            _b1_note(f'SNAP recording allocation stacks from {a:.2f} GiB')
                        elif phase == 1 and a > _snap_dump:
                            torch.cuda.memory._dump_snapshot(_b1_snap + '.pickle')
                            torch.cuda.memory._record_memory_history(enabled=None)
                            _b1_note(f'SNAP snapshot written at {a:.2f} GiB to {_b1_snap}.pickle')
                            _b1_gc_once('SNAP first')
                            phase = 2
                        elif phase == 2 and a > _snap_dump:
                            _b1_gc_once('SNAP again')
                    except Exception as exc:
                        _b1_note(f'SNAP error {exc!r}')
                        time.sleep(30)

            threading.Thread(target=_b1_snap_loop, name='b1-gpu-memsnap', daemon=True).start()
