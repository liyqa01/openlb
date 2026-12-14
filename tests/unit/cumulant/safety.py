#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Bounded, isolated lifetime/MPI/first-step/restart safety verification."""
import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path
import build_portable as build

ENV={**os.environ,'OMP_NUM_THREADS':'1','ASAN_OPTIONS':'detect_leaks=0:abort_on_error=0'}


def execute(command,log,timeout=45):
    started=time.monotonic()
    process=subprocess.Popen(list(map(str,command)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,start_new_session=True,env=ENV)
    timed_out=False
    try:
        text=process.communicate(timeout=timeout)[0]
    except subprocess.TimeoutExpired:
        timed_out=True
        os.killpg(process.pid,signal.SIGTERM)
        try:
            text=process.communicate(timeout=5)[0]
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL)
            text=process.communicate()[0]
    log.write_text(text)
    record=dict(command=list(map(str,command)),returncode=process.returncode,
                timed_out=timed_out,seconds=time.monotonic()-started,log=str(log))
    return record,text


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mpi',action='store_true')
    parser.add_argument('--kf3',action='store_true')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    records=[]
    serial=build.support(build.ROOT,out/'support')
    lifetime=out/'lifetime'
    build.binary(build.HERE/'safety_lifetime.cpp',lifetime,build.ROOT,serial,optimization='-O0',
                 defines=['-g','-fsanitize=address,undefined','-fno-omit-frame-pointer'])
    result,text=execute([lifetime],out/'lifetime.log',60)
    assert result['returncode']==0 and 'LIFETIME_PASS' in text and 'ERROR: AddressSanitizer' not in text,text
    records.append(dict(test='lifetime_ASan_UBSan',**result))
    if args.mpi:
        objects=build.support(build.ROOT,out/'mpi-support',mpi=True)
        binary=out/'mpi_failure'
        build.binary(build.HERE/'safety_mpi.cpp',binary,build.ROOT,objects,mpi=True,
                     defines=['-DCUM_SAFETY_KF3'] if args.kf3 else [])
        cases=[('setter_gr','K17GR'),('setter_lambda','K17L'),('setter_omega','K17GR'),
               ('setter_gr_empty','K17GR'),('setter_lambda_empty','K17L'),
               ('raw_gr','K17GR'),('raw_lambda','K17L'),('raw_omega','K17GR'),
               ('effective_rate','K17GR'),('nonfinite_population','K17GR')]
        if args.kf3:
            cases += [('setup_empty','KF3GR'),('setup_dynamics','KF3GR'),('setup_duplicate','KF3GR'),
                      ('prepare_topology','KF3GR'),('nonfinite_population','KF3GR'),
                      ('raw_lambda','KF3L'),('effective_rate','KF3GR')]
        for ranks in (2,4):
            for mode,model in [('normal','K17GR'),('inactive_bgk_invalid','K17GR'),*cases]:
                result,text=execute(['mpiexec','-n',ranks,binary,mode,model],out/f'{mode}_{model}_r{ranks}.log')
                assert not result['timed_out'],result
                if mode=='normal':
                    assert result['returncode']==0 and text.count('NORMAL_PASS')==ranks,text
                elif mode=='inactive_bgk_invalid':
                    assert result['returncode']>0 and 'APPLICATION_CAUGHT' in text and 'FATAL:' not in text,text
                else:
                    # Do not depend on an MPI vendor's optional abort banner.
                    assert result['returncode']>0 and 'FATAL:' in text,text
                    assert 'Floating point exception' not in text and 'SIGFPE' not in text,text
                records.append(dict(test=mode,model=model,ranks=ranks,**result))
        if args.kf3:
            startup=out/'startup'
            build.binary(build.HERE/'safety_startup.cpp',startup,build.ROOT,objects,mpi=True)
            for shape in ('periodic','walls','thin1','thin2'):
                baseline=None
                for ranks in (1,2,4):
                    prefix=out/f'{shape}_r{ranks}'
                    command=[startup,shape,prefix]
                    if ranks>1:command=['mpiexec','-n',ranks,*command]
                    result,text=execute(command,out/f'startup_{shape}_r{ranks}.log',60)
                    assert result['returncode']==0 and not result['timed_out'] and 'STARTUP_RESTART_PASS' in text,text
                    snapshots={}
                    for tag,steps in [('baseline',(1,2)),('poison',(1,2)),('resume',(2,))]:
                        for step in steps:
                            values=[]
                            for file in out.glob(prefix.name+f'.{tag}.step{step}.rank*.csv'):
                                with file.open() as stream:values += [list(map(float,row)) for row in csv.reader(stream)]
                            values.sort(key=lambda row:row[:3]);assert values
                            snapshots[tag,step]=values
                    assert snapshots['baseline',1]==snapshots['poison',1]
                    assert snapshots['baseline',2]==snapshots['poison',2]==snapshots['resume',2]
                    if baseline is None:baseline=snapshots
                    else:assert baseline==snapshots,(shape,ranks)
                    records.append(dict(test='first_step_and_population_checkpoint_restart',shape=shape,ranks=ranks,
                                        full_population_q_H_bitwise=True,**result))
    result=dict(passed=True,records=records,
                source_sha256={str(file.relative_to(build.ROOT)):hashlib.sha256(file.read_bytes()).hexdigest()
                               for file in [build.HERE/'safety_lifetime.cpp',build.HERE/'safety_mpi.cpp',build.HERE/'safety.py',
                                            build.ROOT/'src/core/blockLattice.h',build.ROOT/'src/core/platform/cpu/sisd/operator.h']},
                new_normal_collectives=0,timeout_seconds=45,
                scope='CPU_SISD double, MPI ranks 1/2/4 with one thread; tiny grids only')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print('SAFETY PASS',len(records),'isolated checks',flush=True)


if __name__=='__main__':
    main()
