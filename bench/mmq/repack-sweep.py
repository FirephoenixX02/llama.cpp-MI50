#!/usr/bin/env python3
"""Timing sweep of the repacked-MMQ kernels in ggml-cuda/repack-gcn.cu.

Patches the MMQ_RP_* tile defines (TM, TN, BK) and the dense-kernel occupancy
per cell, rebuilds libggml-hip.so, and benches MUL_MAT with weights in the
CUDA repack buft ('a.out 8 "" rp'), one shape per repack type. The table is
restored at the end. Same worktree/parallel scheme as bench-sweep.py."""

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
SRC    = ROOT + '/ggml/src/ggml-cuda/repack-gcn.cu'
BIN    = MAIN + '/bench/mmq/a.out'
LOCK   = MAIN + '/bench/mmq/bench-gpu.lock'
BUILD  = ['make', '-C', ROOT + '/build', '-j', os.environ.get('SWEEP_JOBS', '16'), 'ggml']
KEYS   = ['cell', 'tm', 'tn', 'bk', 'occ', 'type', 'k', 'm', 'n', 'us', 'tflops', 'ck']

# TM 8 with a BK 8 x tile also blows LDS for several kernels; those cells fail
# to compile and get recorded as such
CELLS = [dict(tag='tm%d_tn%d_bk%d_occ%d' % (t, n, b, o), tm=t, tn=n, bk=b, occ=o)
         for t in (4, 8) for n in (4, 8) for b in (4, 8) for o in (2, 3)]
CELLS = [c for i, c in enumerate(CELLS) if i % NWORK == WORKER]

def patch(cell):
    src = open(SRC).read()
    def def1(define, val):
        nonlocal src
        src, n = re.subn(r'(#define %s )\d+' % define, r'\g<1>%d' % val, src, count=1)
        if n != 1:
            raise SystemExit('define %s not found' % define)
    def1('MMQ_RP_TM', cell['tm'])
    def1('MMQ_RP_TN', cell['tn'])
    def1('MMQ_RP_BK', cell['bk'])
    # dense-kernel occupancy where it is hardcoded:
    # q4k/q5k/q5_1 carry `HAS_IDS ? MMQ_RP_OCC_ID : 2`, nib/q6k/q3k a plain (256, 2),
    # q8_0 hardcodes both arms; the mmv/decode kernels are not swept here
    def bound(kernel, occ):
        nonlocal src
        for pat, rep in (
            ('__launch_bounds__(256, 2) ' + kernel, '__launch_bounds__(256, %d) %s' % (occ, kernel)),
            ('__launch_bounds__(256, HAS_IDS ? 2 : 3) ' + kernel,
             '__launch_bounds__(256, HAS_IDS ? 2 : %d) %s' % (occ, kernel)),
            ('__launch_bounds__(256, HAS_IDS ? MMQ_RP_OCC_ID : 2) ' + kernel,
             '__launch_bounds__(256, HAS_IDS ? MMQ_RP_OCC_ID : %d) %s' % (occ, kernel)),
        ):
            if pat in src:
                src = src.replace(pat, rep)
    bound('mmq_gemm_q3k_repacked', cell['occ'])
    bound('mmq_gemm_q6k_repacked', cell['occ'])
    bound('mmq_gemm_q8_0_repacked', cell['occ'])
    bound('mmq_gemm_nib_repacked', cell['occ'])
    bound('mmq_gemm_q4k_repacked', cell['occ'])
    bound('mmq_gemm_q5k_repacked', cell['occ'])
    bound('mmq_gemm_q5_1_repacked', cell['occ'])
    open(SRC, 'w').write(src)
    return cell

def bench(mode='rp'):
    with open(LOCK, 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        env = dict(os.environ)
        env['LD_LIBRARY_PATH'] = ROOT + '/build/bin'
        env['GGML_CUDA_DISABLE_GRAPHS'] = '1'  # capture aborts the repack pool alloc
        r = subprocess.run([BIN, '8', '', 'rp'] if mode == 'rp' else [BIN, '8'],
                           capture_output=True, text=True, cwd=MAIN, env=env)
        rows = []
        for m in re.finditer(r'^(\S+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+ck (\S+)',
                             r.stdout, re.M):
            rows.append(dict(type=m.group(1), k=m.group(2), m=m.group(3), n=m.group(4),
                             us=m.group(5), tflops=m.group(6), ck=m.group(7)))
    return rows

def main():
    orig = open(SRC).read()
    try:
        for ci, cell in enumerate(CELLS):
            n = patch(cell)
            ts = time.time()
            r = subprocess.run(BUILD, capture_output=True, text=True)
            if r.returncode != 0:
                err = (r.stderr or '').strip().splitlines()
                print('[%2d/%2d] %-20s COMPILE FAIL: %s' % (
                    ci + 1, 16, cell['tag'], err[-1] if err else '?'), flush=True)
                open(SRC, 'w').write(orig)
                continue
            bt = time.time() - ts
            rows = bench()
            header = not os.path.exists(CSV) or os.path.getsize(CSV) == 0
            with open(CSV, 'a') as f:
                w = csv.writer(f)
                if header:
                    f.write(','.join(KEYS) + '\n')
                for row in rows:
                    w.writerow([cell['tag'], cell['tm'], cell['tn'], cell['bk'],
                                cell['occ']] + [row[k2] for k2 in
                                                ('type', 'k', 'm', 'n', 'us', 'tflops', 'ck')])
            nan_ck = [r2['type'] for r2 in rows if 'nan' in r2['ck'].lower()]
            print('[%2d/%2d] %-20s +%4.0fs rows %d bad-ck %s' % (
                ci + 1, 16, cell['tag'], bt, len(rows), nan_ck or '-'), flush=True)
    finally:
        open(SRC, 'w').write(orig)
        subprocess.run(BUILD, capture_output=True, text=True)
    print('done', flush=True)

if __name__ == '__main__':
    main()
