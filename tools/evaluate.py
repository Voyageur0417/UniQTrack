#!/usr/bin/env python3
"""Invoke official TrackEval; never infer metrics from HOTA."""
from pathlib import Path
import argparse,subprocess,sys,json,hashlib

def main():
    p=argparse.ArgumentParser(description='Official TrackEval MOT metrics: HOTA, CLEAR/MOTA and Identity/IDF1')
    p.add_argument('--trackeval-root',type=Path,default=Path('external/TrackEval'))
    p.add_argument('--gt-folder',type=Path,required=True)
    p.add_argument('--trackers-folder',type=Path,required=True)
    p.add_argument('--tracker',required=True,help='Tracker directory name inside --trackers-folder')
    p.add_argument('--seqmap-file',type=Path,required=True)
    p.add_argument('--benchmark',default='MOT17')
    p.add_argument('--split',default='train')
    p.add_argument('--tracker-sub-folder',default='data')
    p.add_argument('--output-folder',type=Path,required=True)
    p.add_argument('--skip-split-folder',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    script=args.trackeval_root/'scripts/run_mot_challenge.py'
    cmd=[sys.executable,str(script),'--BENCHMARK',args.benchmark,'--SPLIT_TO_EVAL',args.split,'--GT_FOLDER',str(args.gt_folder),'--TRACKERS_FOLDER',str(args.trackers_folder),'--TRACKERS_TO_EVAL',args.tracker,'--TRACKER_SUB_FOLDER',args.tracker_sub_folder,'--SEQMAP_FILE',str(args.seqmap_file),'--OUTPUT_FOLDER',str(args.output_folder),'--METRICS','HOTA','CLEAR','Identity','--USE_PARALLEL','False','--PLOT_CURVES','False','--OUTPUT_SUMMARY','True','--OUTPUT_DETAILED','True','--SKIP_SPLIT_FOL',str(args.skip_split_folder)]
    print(json.dumps({'interface':'Official TrackEval Python API','equivalent_options':cmd[2:]},indent=2),flush=True)
    if args.dry_run:return
    for file in [script,args.seqmap_file]:
        if not file.is_file():raise FileNotFoundError(file)
    if not args.gt_folder.is_dir() or not args.trackers_folder.is_dir():raise FileNotFoundError('GT/trackers folder missing')
    args.output_folder.mkdir(parents=True,exist_ok=True)
    manifest=args.output_folder/'evaluation_invocation.json'
    if manifest.exists():raise FileExistsError('Use a new output folder to retain provenance')
    with args.seqmap_file.open('rb') as f:seq_sha=hashlib.file_digest(f,'sha256').hexdigest()
    try:revision=subprocess.check_output(['git','-C',str(args.trackeval_root),'rev-parse','HEAD'],stderr=subprocess.DEVNULL,text=True).strip()
    except subprocess.CalledProcessError:revision=None
    # Older TrackEval CLI parsers turn None-valued path options into lists.
    # The official API keeps these scalar paths typed correctly across versions.
    sys.path.insert(0,str(args.trackeval_root.resolve()))
    import numpy as np
    for key,value in [('float',float),('int',int),('bool',bool)]:
        if key not in np.__dict__:setattr(np,key,value)
    import trackeval
    dc=trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dc.update(GT_FOLDER=str(args.gt_folder),TRACKERS_FOLDER=str(args.trackers_folder),TRACKERS_TO_EVAL=[args.tracker],SEQMAP_FILE=str(args.seqmap_file),BENCHMARK=args.benchmark,SPLIT_TO_EVAL=args.split,TRACKER_SUB_FOLDER=args.tracker_sub_folder,OUTPUT_FOLDER=str(args.output_folder),SKIP_SPLIT_FOL=args.skip_split_folder,CLASSES_TO_EVAL=['pedestrian'],PRINT_CONFIG=False)
    ec=trackeval.Evaluator.get_default_eval_config()
    ec.update(USE_PARALLEL=False,PLOT_CURVES=False,OUTPUT_SUMMARY=True,OUTPUT_DETAILED=True,BREAK_ON_ERROR=True,PRINT_CONFIG=False,LOG_ON_ERROR=str(args.output_folder/'trackeval_errors.log'))
    metric_objects=[trackeval.metrics.HOTA({'PRINT_CONFIG':False}),trackeval.metrics.CLEAR({'PRINT_CONFIG':False}),trackeval.metrics.Identity({'PRINT_CONFIG':False})]
    manifest.write_text(json.dumps({'interface':'Official TrackEval Python API','dataset_config':dc,'evaluator_config':ec,'metric_families':['HOTA','CLEAR','Identity'],'TrackEval_commit':revision,'seqmap_sha256':seq_sha,'numpy':np.__version__,'scope':'Local split evaluation; not an official hidden-test score'},indent=2))
    trackeval.Evaluator(ec).evaluate([trackeval.datasets.MotChallenge2DBox(dc)],metric_objects)

if __name__=='__main__':main()
