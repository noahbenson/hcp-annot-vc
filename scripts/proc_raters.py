#! /usr/bin/env python
################################################################################

import os, sys
from pathlib import Path

import pandas as pd

import hcpannot
import hcpannot.cmd as hcpa_cmd
from hcpannot.mp import (makejobs, mprun)
from hcpannot.proc import allproc

hcpa_conf = hcpa_cmd.ConfigInOut(
    prog='proc_raters.py',
    description='Processes the individual raters one at a time..')
hcpannot.interface.default_load_path = hcpa_conf.opts['cache_path']

raters = hcpa_conf.raters
if raters is None:
    raters = hcpa_cmd.default_raters[region]
sids = hcpa_conf.sids
hemis = hcpa_conf.hemis
opts = hcpa_conf.opts
data_path = Path(hcpa_conf.opts['data_path'])
overwrite = hcpa_conf.opts['overwrite']
if overwrite is False:
    overwrite = None
nproc = hcpa_conf.opts['nproc']
region = hcpa_conf.region
if region not in ('ventral', 'dorsal'):
    raise ValueError(f"region must be ventral or dorsal; got {region}")

# Running the Jobs #############################################################

# Make the job list.
opts = dict(data_path=data_path, overwrite=overwrite)
# If this is dorsal, we need to exclude some subjects by hend:
if region == 'dorsal':
    opts['flip_V3ab'] = (
        ('R7', 429040, 'lh'),
        ('R7', 833249, 'lh'), 
        ('R9', 901442, 'lh'),
        ('R7', 826353, 'rh'),
        ('R7', 195041, 'rh'))
def call_allproc(sid, h):
    return allproc(region, rater=raters, sid=sid, hemisphere=h, **opts)
def firstarg(a, b):
    return a
jobs = makejobs(sids, hemis)
# Run this step in the processing.
dfs = proc_traces_results = mprun(
    call_allproc, jobs, region,
    nproc=nproc,
    onfail=firstarg,
    onokay=firstarg)
df = pd.concat(dfs)

logs_path = data_path / 'logs'
if not logs_path.is_dir():
    logs_path.mkdir(exist_ok=True, parents=True)
df.to_csv(
    logs_path / f'proc_{region}.tsv',
    sep='\t',
    index=False)

