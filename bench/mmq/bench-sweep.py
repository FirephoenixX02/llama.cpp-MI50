#!/usr/bin/env python3
"""Timing sweep of the MMQ tile config rows in ggml-cuda/mmq-config-gcn.cuh.

Patches every CASE row with J <= 64 to one (nthreads, occupancy, I) cell at a
time, rebuilds libggml-hip.so, then runs the isolated MUL_MAT bench over all
instantiable MMQ types and appends the timings to bench-sweep.csv. Rows with
J > 64 (Q8_0 J=80..128) stay untouched. The table is restored at the end.

Parallel run: SWEEP_ROOT is a git worktree with its own build dir and its own
(patched) mmq-config-gcn.cuh; SWEEP_ID/SWEEP_N split the cell list; results go
to SWEEP_OUT and bench runs hold a lock so timings never overlap on the GPU.
Cells mirror the earlier sweep; only the K_vram 256 cells are repeated (the
K_vram > 256 cells skip K work and are invalid, see RESULTS.md)."""

import csv
import fcntl
import os
import re
import subprocess
import time

ROOT = os.environ.get('SWEEP_ROOT', '/home/otis/Dokumente/Build/llama.cpp-MI50')
MAIN = '/home/otis/Dokumente/Build/llama.cpp-MI50'
CSV  = os.environ['SWEEP_OUT']
WORKER = int(os.environ.get('SWEEP_ID', '0'))
NWORK  = int(os.environ.get('SWEEP_N', '1'))
CFG   = ROOT + '/ggml/src/ggml-cuda/mmq-config-gcn.cuh'
BIN   = MAIN + '/bench/mmq/a.out'
LOCK  = MAIN + '/bench/mmq/bench-gpu.lock'
BUILD = ['make', '-C', ROOT + '/build', '-j', os.environ.get('SWEEP_JOBS', '16'), 'ggml']
KEYS  = ['cell', 'nthreads', 'occ', 'I', 'k_vram', 'type', 'k', 'm', 'n', 'us', 'tflops', 'ck']

# cells = the K_vram 256 cells of the earlier sweep, as recorded in the CSV
CELLS = []
seen = set()
with open(MAIN + '/bench/mmq/bench-sweep.csv') as f:
    for row in csv.DictReader(f):
        if row['k_vram'] != '256':
            continue
        if row['cell'] in seen:
            continue
        seen.add(row['cell'])
        CELLS.append(dict(cell=row['cell'], nthreads=int(row['nthreads']),
                          occ=int(row['occ']), I=int(row['I']), k_vram=256))
CELLS = [c for i, c in enumerate(CELLS) if i % NWORK == WORKER]

CASE_RE = re.compile(
    r"CASE\((GGML_TYPE_\w+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*"
    r"(GGML_CUDA_MMQ_SRAM_LAYOUT_\w+),\s*(\w+),\s*(true|false),\s*(true|false)\);")

def patch(cell):
    src = open(CFG).read()
    n = 0
    def rep(m):
        nonlocal n
        typ, nt, oc, ii, j, layout, kv, sk, fb = m.groups()
        if int(j) > 64:
            return m.group(0)
        n += 1
        return 'CASE(%-19s %3d, %d, %3d, %3d, %s, %-8s, %5s, %s);' % (
            typ + ',', cell['nthreads'], cell['occ'], cell['I'], int(j),
            layout, 'MMQ_ITER_K', sk, fb)
    open(CFG, 'w').write(CASE_RE.sub(rep, src))
    return n

def bench(tag, mode=''):
    with open(LOCK, 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        env = dict(os.environ)
        env['LD_LIBRARY_PATH'] = ROOT + '/build/bin'
        env['GGML_CUDA_DISABLE_GRAPHS'] = '1'  # capture aborts the repack pool alloc
        rows, aborted = [], []
        # one type per process: J_best aborts (LDS over 64 KiB) kill only that type
        for typ in ('q1_0', 'q2_0', 'q2_K', 'q4_0', 'q4_1', 'iq1_s', 'iq2_xxs', 'iq2_xs',
                    'iq2_s', 'iq3_xxs', 'iq3_s', 'iq4_nl', 'iq4_xs', 'mxfp4',
                    'q5_0', 'q5_1', 'q8_0', 'q6_K', 'q4_K', 'q5_K', 'q3_K'):
            r = subprocess.run([BIN, '8', typ], capture_output=True, text=True,
                               cwd=MAIN, env=env)
            if r.returncode != 0:
                aborted.append(typ)
                continue
            for m in re.finditer(r'^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+ck (\S+)', r.stdout, re.M):
                us, tflops, ck = m.group(5), m.group(6), m.group(7)
                rows.append(dict(type=m.group(1), k=m.group(2), m=m.group(3), n=m.group(4),
                                 us=us, tflops=tflops, ck=ck))
    return rows, aborted

def main():
    orig = open(CFG).read()
    try:
        for wci, cell in enumerate(CELLS):
            ci = WORKER + wci * NWORK
            tag = cell['cell']
            # skip cells already measured (main CSV + our own CSV)
            done = False
            for path in (MAIN + '/bench/mmq/bench-sweep.csv', CSV):
                if not os.path.exists(path):
                    continue
                with open(path) as f:
                    for row in csv.DictReader(f):
                        if row['cell'] == tag and row['type'] in ('q1_0', 'iq1_s'):
                            done = True
                            break
                if done:
                    break
            if done:
                print('[%2d/%2d] %-20s done, skip' % (ci + 1, 27, tag), flush=True)
                continue
            n = patch(cell)
            if n == 0:
                raise SystemExit('patch matched nothing')
            ts = time.time()
            r = subprocess.run(BUILD, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stderr[-6000:], flush=True)
                raise SystemExit('build failed')
            bt = time.time() - ts
            rows, aborted = bench(tag)
            header = not os.path.exists(CSV) or os.path.getsize(CSV) == 0
            with open(CSV, 'a') as f:
                w = csv.DictWriter(f, KEYS)
                if header:
                    f.write(','.join(KEYS) + '\n')
                for row in rows:
                    w.writerow({**cell, **row})
            nan_us = [r['type'] for r in rows if 'nan' in r['us'].lower()]
            nan_ck = [r['type'] for r in rows if 'nan' in r['ck'].lower()]
            print('[%2d/%2d] %-20s +%4.0fs, rows %d nan-us %s nan-ck %s abort %s' % (
                ci + 1, 27, tag, bt, len(rows), nan_us or '-', nan_ck or '-', aborted or '-'), flush=True)
    finally:
        open(CFG, 'w').write(orig)
        subprocess.run(BUILD, capture_output=True, text=True)
    print('done', flush=True)

if __name__ == '__main__':
    main()
