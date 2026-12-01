#!/usr/bin/env python3
"""Read TrackEval two-line summary files without averaging sequences."""
from pathlib import Path
import argparse,json

def read_summary(path):
    lines=[x.strip() for x in Path(path).read_text().splitlines() if x.strip()]
    if len(lines)!=2:raise ValueError('Expected a TrackEval two-line summary file')
    keys,values=lines[0].split(),lines[1].split()
    if len(keys)!=len(values) or len(set(keys))!=len(keys):raise ValueError('Malformed summary columns')
    result=dict(zip(keys,map(float,values)))
    required={'HOTA','DetA','AssA','MOTA','IDF1'}
    if not required.issubset(result):raise ValueError(f'Missing metrics: {sorted(required-set(result))}')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('summary',type=Path);a=p.parse_args()
    print(json.dumps(read_summary(a.summary),indent=2,allow_nan=False))
