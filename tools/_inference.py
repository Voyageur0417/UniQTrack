"""Portable inference and complete-scope timing around the preserved native tracker."""
from pathlib import Path
import argparse,hashlib,json,statistics,time,sys,configparser

ROOT=Path(__file__).resolve().parents[1]

def parser(benchmark=False):
    p=argparse.ArgumentParser(description='UniQTrack native MOT inference'+(' and timing' if benchmark else ''))
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--checkpoint-sha256',help='Optional expected digest; checked before loading')
    p.add_argument('--sequence',type=Path,required=True,help='One MOT sequence containing seqinfo.ini and img1/')
    p.add_argument('--output',type=Path,required=True,help='New output directory; existing result files are refused')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--policy',choices=['adaptive','fixed350','fixed500'],default='adaptive')
    p.add_argument('--rejection',choices=['on','off'],default='on')
    p.add_argument('--side',type=int,default=640)
    p.add_argument('--scope',choices=['online','full-pipeline'],default='online')
    p.add_argument('--warmup',type=int,default=50)
    p.add_argument('--repeats',type=int,default=5 if benchmark else 1)
    p.add_argument('--limit',type=int,help='Smoke-test only; makes output unsuitable as a full-sequence benchmark')
    return p

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def run(args):
    if args.repeats<1 or args.warmup<0 or args.side<32 or (args.limit is not None and args.limit<1):
        raise ValueError('Invalid repeat, warm-up, side or frame-limit value')
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Use an empty output directory to preserve existing predictions/timings')
    checkpoint=args.checkpoint.resolve();checkpoint_sha=digest(checkpoint)
    if args.checkpoint_sha256 and checkpoint_sha!=args.checkpoint_sha256:
        raise ValueError('Checkpoint digest differs from --checkpoint-sha256')
    sys.path.insert(0,str(ROOT/'source'))
    import torch
    import numpy as np
    from PIL import Image
    from uniqtrack.upstream import build_detector
    from uniqtrack.sequence_tracker import SequenceTracker
    from uniqtrack.phase1_controls import Controls
    from uniqtrack.mot_data import ViewMap
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is not available')
    torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    model=SequenceTracker(build_detector())
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(payload.get('model',payload),strict=True)
    model.phase1_controls=Controls(allocation='adaptive' if args.policy=='adaptive' else 'fixed',fixed_k=350 if args.policy=='fixed350' else 500,interaction='selective',observation_rejection=args.rejection=='on',writer='quality',arbitration=False,experiment_kind='INFERENCE_INTERVENTION')
    model.requires_grad_(False).to(device).eval()
    ini=args.sequence/'seqinfo.ini';cfg=configparser.ConfigParser()
    if not ini.is_file():raise FileNotFoundError(ini)
    cfg.read(ini);info=cfg['Sequence'];size=(int(info['imHeight']),int(info['imWidth']))
    frame_dir=args.sequence/info.get('imDir','img1')
    frames=sorted((p for p in frame_dir.iterdir() if p.is_file() and p.stem.isdigit() and p.suffix.lower() in ['.jpg','.jpeg','.png']),key=lambda p:int(p.stem))
    if args.limit is not None:frames=frames[:args.limit]
    if not frames:raise ValueError('No numbered image frames found')
    view=ViewMap(size,args.side)
    args.output.mkdir(parents=True,exist_ok=True)
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    def prepare(path):
        with Image.open(path) as im:return view.image(im.convert('RGB'))[None].to(device)
    def serialize(result,frame):
        lines=[];hh,ww=size
        for state in result.emitted:
            cx,cy,bw,bh=state.stored_box.detach().cpu().tolist()
            confidence=float(state.last_conf.detach().cpu())
            lines.append(f'{frame},{state.track_id},{(cx-bw/2)*ww+1:.6f},{(cy-bh/2)*hh+1:.6f},{bw*ww:.6f},{bh*hh:.6f},{confidence:.8f},-1,-1,-1\n')
        return ''.join(lines)
    repeats=[];predictions=[]
    with torch.inference_mode():
        for repeat in range(1,args.repeats+1):
            model.lifecycle.reset()
            for k in range(args.warmup):
                model.infer_frame(prepare(frames[k%len(frames)]),view)
            model.lifecycle.reset();sync()
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            lat=[];work=[];path=args.output/f'{args.sequence.name}.run{repeat}.txt'
            with path.open('x') as stream:
                for framepath in frames:
                    if args.scope=='online':image=prepare(framepath);sync()
                    else:sync()
                    start=time.perf_counter()
                    if args.scope=='full-pipeline':image=prepare(framepath)
                    result=model.infer_frame(image,view);sync()
                    if args.scope=='full-pipeline':
                        stream.write(serialize(result,int(framepath.stem)));stream.flush()
                    elapsed=(time.perf_counter()-start)*1000;lat.append(elapsed)
                    if args.scope=='online':stream.write(serialize(result,int(framepath.stem)))
                    work.append({key:result.stats[key] for key in ['detection','entry_active','entry_inactive','processed','interacted']})
            predictions.append({'file':path.name,'sha256':digest(path)})
            row={'repeat':repeat,'frames':len(frames),'mean_ms':statistics.mean(lat),'P95_ms':float(np.quantile(lat,.95)),'FPS':len(lat)*1000/sum(lat),'frame_latencies_ms':lat,'workload_mean':{k:statistics.mean(x[k] for x in work) for k in work[0]},'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None}
            repeats.append(row)
            print(json.dumps({k:v for k,v in row.items() if k not in ['frame_latencies_ms','workload_mean']}),flush=True)
    summary={'checkpoint_sha256':checkpoint_sha,'sequence':args.sequence.name,'sequence_metadata_sha256':digest(ini),'policy':args.policy,'rejection':args.rejection,'precision':'FP32; TF32 disabled','side':args.side,'device':str(device),'warmup_frames':args.warmup,'scope':args.scope,'scope_definition':'online: prepared device tensor through native inference/lifecycle/suppression; excludes image read/resize/transfer/serialization. full-pipeline: includes read/resize/transfer and synchronous stream.flush() output, without fsync durability.','smoke_frame_limit':args.limit,'predictions':predictions,'repeat_mean_ms':statistics.mean(r['mean_ms'] for r in repeats),'repeat_mean_sample_SD_ms':statistics.stdev(r['mean_ms'] for r in repeats) if len(repeats)>1 else None,'repeats':repeats,'software':{'torch':torch.__version__,'cuda':torch.version.cuda},'implementation_scope':'Preserved supplementary diagnostic implementation; does not establish original official benchmark runtime.'}
    (args.output/'timing.json').write_text(json.dumps(summary,indent=2))
    return summary
