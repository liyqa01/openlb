#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Compile-time rejection of unsupported model/regularization combinations."""
import argparse,json,subprocess
from pathlib import Path
from build_portable import ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    fixtures={
        'K15_soft':(False,'using X=olb::cumulant::WithRegularization<olb::cumulant::K15,olb::cumulant::regularization::Soft>; static_assert(sizeof(X)>0);'),
        'unknown_policy':(False,'struct Unknown{}; using X=olb::cumulant::WithRegularization<olb::cumulant::K17,Unknown>; static_assert(sizeof(X)>0);'),
        'K17_soft':(True,'using X=olb::cumulant::WithRegularization<olb::cumulant::K17,olb::cumulant::regularization::Soft>; static_assert(X::limited);'),
        'K17_GR':(True,'using X=olb::cumulant::WithRegularization<olb::cumulant::K17,olb::cumulant::regularization::GR>; static_assert(olb::cumulant::usesGR<X>);'),
    }
    records=[]
    for name,(expected,body) in fixtures.items():
        source=a.output/(name+'.cpp');source.write_text('#include "dynamics/cumulantModels.h"\n'+body+'\nint main(){}\n')
        result=subprocess.run(['g++','-std=c++20','-fsyntax-only','-I'+str(ROOT/'src'),str(source)],capture_output=True,text=True)
        (a.output/(name+'.log')).write_text(result.stdout+result.stderr);assert (result.returncode==0)==expected,(name,result.stderr)
        records.append(dict(name=name,expected_accept=expected,accepted=result.returncode==0))
    (a.output/'summary.json').write_text(json.dumps(dict(passed=True,cases=records),indent=2)+'\n')
    print('Compile-time API checks passed')

if __name__=='__main__':main()
