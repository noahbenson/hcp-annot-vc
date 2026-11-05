"""Bootstrap confidence intervals for the ACE model.

Twin pairs are resampled with replacement (make_bootstraps in ace_model.py),
and the ACE model is refit on each sample. Progress (done / total, elapsed
time, time remaining) is printed and written to OUTPUT_CSV + '.log'.

Usage (from the work/ directory):
    python run_ace_bootstraps.py INPUT_CSV PAIRS_CSV OUTPUT_CSV \
        [--n 1000] [--nproc 20] [--seed 0] [--sum-hemis]

INPUT_CSV  : model input; columns rater, sid, hemisphere, <ROI>_percent ...
PAIRS_CSV  : twin pairs to resample; columns twin_type, sid1, sid2
             (twin_type is 'monozygotic_twins' or 'dizygotic_twins').
OUTPUT_CSV : one row per bootstrap and ROI.
"""
import argparse, os, sys, time
# Set these before torch is imported: one thread per worker, and no CPU
# pinning. Without them, Intel OpenMP pins every worker to the same CPU, so
# all workers share about 2 cores.
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['KMP_AFFINITY'] = 'disabled'
import numpy as np
import pandas as pd
import torch
import multiprocessing

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ace_model import ROISizesACEModel, make_bootstraps, sum_hemispheres

DF = None
MINVAR = 2.5e-6


def init_worker(df):
    global DF
    DF = df
    # Each worker uses one thread; the parallelism comes from the pool.
    torch.set_num_threads(1)


def fit_one(job):
    (b, mz_b, dz_b) = job
    try:
        mdl = ROISizesACEModel(
            DF, mz_b, dz_b,
            dtype=torch.float64,
            minvar=MINVAR,
            max_iter=2000)
        res = mdl.ace_dataframe()
        res['loss'] = mdl.min_nnl
        res['max_grad'] = mdl.max_grad
        res['n_iter'] = mdl.n_iter
        res['error'] = ''
    except Exception as e:
        res = pd.DataFrame({'error': [repr(e)]})
    res.insert(0, 'bootstrap', b)
    return res


def log(msg, logfile):
    print(msg, flush=True)
    with open(logfile, 'a') as f:
        f.write(msg + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_csv')
    parser.add_argument('pairs_csv')
    parser.add_argument('output_csv')
    parser.add_argument('--n', type=int, default=1000)
    parser.add_argument('--nproc', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--sum-hemis', action='store_true')
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if args.sum_hemis:
        # Sum once here, so each bootstrap fit does not have to.
        df = sum_hemispheres(df, suffix='_percent')
    pairs = pd.read_csv(args.pairs_csv)
    mz = pairs.query('twin_type == "monozygotic_twins"')[['sid1', 'sid2']].values
    dz = pairs.query('twin_type == "dizygotic_twins"')[['sid1', 'sid2']].values
    boots = make_bootstraps(mz, dz, n=args.n, seed=args.seed)
    jobs = [(b, mz_b, dz_b) for (b, (mz_b, dz_b)) in enumerate(boots)]

    logfile = args.output_csv + '.log'
    if os.path.exists(logfile):
        os.remove(logfile)
    log(f'{args.input_csv}: {len(mz)} MZ and {len(dz)} DZ pairs, '
        f'{args.n} bootstraps, {args.nproc} processes', logfile)
    t0 = time.time()
    step = max(1, args.n // 100)
    results = []
    # 'spawn' starts each worker as a fresh Python process. Forked workers
    # (the default on Linux) crash or hang in torch's OpenMP code.
    ctx = multiprocessing.get_context('spawn')
    with ctx.Pool(args.nproc, initializer=init_worker, initargs=(df,)) as pool:
        for (k, res) in enumerate(pool.imap_unordered(fit_one, jobs), start=1):
            results.append(res)
            if k % step == 0 or k == args.n:
                elapsed = time.time() - t0
                remaining = elapsed / k * (args.n - k)
                log(f'{k}/{args.n} ({100*k/args.n:.0f}%)  '
                    f'elapsed {elapsed/60:.1f} min  '
                    f'remaining {remaining/60:.1f} min', logfile)
    out = pd.concat(results, ignore_index=True).sort_values(['bootstrap'])
    out.to_csv(args.output_csv, index=False)
    nfail = (out['error'].fillna('') != '').sum()
    log(f'saved {args.output_csv}; failed fits: {nfail}', logfile)


if __name__ == '__main__':
    main()
