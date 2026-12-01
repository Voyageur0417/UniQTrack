"""Explicit-manifest, read-only MOT image sequence loader. No dataset discovery outside roots.

MOT17/20 mark/class and DanceTrack's MOT-format annotations are retained in full.
Smoke augmentation is an invertible flip plus shared brightness, not a claimed
reproduction of the full training augmentation distribution.
"""
import configparser
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset
from .identity_policy import valid_raw_identity


def sha256(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def assert_training_frame(frame):
    """Recheck source manifest, not the caller-editable partition label."""
    source = Path(frame.get('manifest_path', ''))
    if not source.is_file() or sha256(source) != frame.get('manifest_sha256'):
        raise ValueError('Training requires unchanged source manifest provenance')
    payload = json.loads(source.read_text())
    entries = [e for e in payload['sequences']
               if (e['dataset'], e['sequence']) == (frame['dataset'], frame['sequence'])]
    if len(entries) != 1:
        raise ValueError('Training frame does not identify one manifest sequence')
    entry = entries[0]
    roles = [r['partition'] for r in entry['ranges'] if r['start'] <= frame['frame'] <= r['end']]
    if roles != ['train'] or frame['partition'] != 'train':
        raise ValueError('Training frame is outside manifest TRAIN partition')
    path = Path(entry['path'])
    if not path.is_absolute(): path = source.parent / path
    image = Path(frame['path']).resolve()
    info = configparser.ConfigParser(); info.read(path / 'seqinfo.ini')
    folder = (path / info['Sequence'].get('imDir', 'img1')).resolve()
    if image.parent != folder or not image.stem.isdigit() or int(image.stem) != frame['frame']:
        raise ValueError('Training image differs from manifest sequence/frame')


@dataclass(frozen=True)
class ViewMap:
    original_size: tuple  # H,W
    side: int
    flip: bool=False
    brightness: float=1.

    def boxes_to_view(self, boxes):
        # Both domains use normalized cxcywh; resize cancels, horizontal flip is affine.
        if not self.flip:return boxes.clone()
        return torch.stack((1-boxes[...,0],boxes[...,1],boxes[...,2],boxes[...,3]),-1)

    def boxes_to_original(self, boxes):return self.boxes_to_view(boxes)

    def image(self, image):
        if image.size!=(self.original_size[1],self.original_size[0]):
            raise ValueError('Image size differs from seqinfo.ini')
        if self.flip:image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.brightness!=1.:image=ImageEnhance.Brightness(image).enhance(self.brightness)
        image=image.resize((self.side,self.side),Image.Resampling.BILINEAR)
        return torch.from_numpy(np.asarray(image.convert('RGB')).copy()).permute(2,0,1).float()/255


class AdjacentMOTDataset(Dataset):
    """Manifest entries declare exact sequence path and disjoint inclusive partitions.

    {dataset, sequence, path, ranges:[{partition,start,end}], synthetic:false}
    Explicit manifests are required; directory names never imply train permission.
    """
    def __init__(self, manifest, partition='train', side=480, seed=42, augment=True):
        self.manifest_path=Path(manifest)
        self.manifest_sha256=sha256(manifest)
        payload=json.loads(self.manifest_path.read_text())
        if payload.get('schema')!='uniqtrack_mot_v1':raise ValueError('Unknown manifest schema')
        self.synthetic=bool(payload.get('synthetic',False))
        self.partition,self.side,self.seed,self.augment=partition,side,seed,augment
        self.sequences=[]
        self.clips=[]
        self.identity_manifest={}
        self.input_hashes={str(self.manifest_path.resolve()):self.manifest_sha256}
        seen_sequences=set()
        for entry in payload['sequences']:
            key=(entry['dataset'],entry['sequence'])
            if key in seen_sequences:raise ValueError('Duplicate sequence in manifest')
            seen_sequences.add(key)
            path=Path(entry['path'])
            if not path.is_absolute():path=self.manifest_path.parent/path
            path=path.resolve()
            config=configparser.ConfigParser()
            ini=path/'seqinfo.ini'
            if not ini.is_file() or not (path/'gt/gt.txt').is_file():
                raise FileNotFoundError(f'Missing seqinfo.ini or gt/gt.txt: {path}')
            if not ini.resolve().is_relative_to(path) or not (path/'gt/gt.txt').resolve().is_relative_to(path):
                raise ValueError('Annotation/metadata escapes declared sequence')
            config.read(ini)
            info=config['Sequence']
            length=int(info['seqLength'])
            size=(int(info['imHeight']),int(info['imWidth']))
            image_dir=(path/info.get('imDir','img1')).resolve()
            if not image_dir.is_relative_to(path):raise ValueError('Image directory escapes declared sequence')
            images={}
            for file in image_dir.iterdir():
                if file.is_file() and file.suffix.lower()==info.get('imExt','.jpg').lower() and file.stem.isdigit():
                    if not file.resolve().is_relative_to(path):raise ValueError('Image escapes declared sequence')
                    number=int(file.stem)
                    if number in images:raise ValueError('Duplicate image frame index')
                    images[number]=file
            ranges=entry['ranges']
            occupancy={}
            for span in ranges:
                if not 1<=span['start']<=span['end']<=length:raise ValueError('Invalid partition range')
                for frame in range(span['start'],span['end']+1):
                    if frame in occupancy:raise ValueError('Overlapping partitions')
                    occupancy[frame]=span['partition']
            rows={}
            gt_path=path/'gt/gt.txt'
            for number,line in enumerate(gt_path.read_text().splitlines(),1):
                if not line.strip():continue
                fields=[float(x) for x in line.strip().split(',')]
                if len(fields)<9 or not np.isfinite(fields).all():raise ValueError(f'Invalid GT row {number}')
                frame,identity=fields[:2]
                if frame!=int(frame) or identity!=int(identity) or not 1<=frame<=length:
                    raise ValueError('Invalid GT frame/identity')
                if fields[4]<=0 or fields[5]<=0:raise ValueError('Invalid GT width/height')
                if fields[8]!=-1 and not 0<=fields[8]<=1:raise ValueError('Invalid visibility')
                rows.setdefault(int(frame),[]).append(fields)
            for frame,values in rows.items():
                ids=[int(v[1]) for v in values if valid_raw_identity(entry['dataset'],v[1]) and v[6]!=0 and v[7]==1]
                if len(ids)!=len(set(ids)):raise ValueError('Duplicate positive identity within frame')
                if occupancy.get(frame)=='train':
                    for identity in ids:
                        key=(entry['dataset'],entry['sequence'],identity)
                        self.identity_manifest.setdefault(key,len(self.identity_manifest))
            record={'entry':entry,'path':path,'size':size,'images':images,'rows':rows,
                    'frame_partitions':occupancy}
            index=len(self.sequences)
            self.sequences.append(record)
            for span in ranges:
                if span['partition']!=partition:continue
                for start in range(span['start'],span['end']-1):
                    if all(f in images for f in range(start,start+3)):self.clips.append((index,start))
            for source in (ini,gt_path):self.input_hashes[str(source)]=sha256(source)

    def __len__(self):return len(self.clips)

    def frame(self, index, frame, view, *, read_only=False):
        """Partition-scoped read; cross-role evaluation must opt in explicitly."""
        sequence=self.sequences[index]
        entry=sequence['entry']
        actual_partition=sequence['frame_partitions'].get(frame)
        if actual_partition is None:
            raise ValueError('Frame has no declared manifest partition')
        if actual_partition != self.partition and not read_only:
            raise ValueError('Frame request leaves dataset partition; evaluation requires read_only=True')
        rows=sequence['rows'].get(frame,[])
        values=torch.tensor(rows,dtype=torch.float32) if rows else torch.empty(0,9)
        xywh=values[:,2:6].clone()
        xywh[:,:2]-=1.  # MOTChallenge image coordinates are 1-based.
        h,w=sequence['size']
        boxes=torch.cat((xywh[:,:2]+xywh[:,2:]/2,xywh[:,2:]),-1)/torch.tensor([w,h,w,h])
        ignore=(values[:,6]==0)|(values[:,7]!=1)
        keys=[(entry['dataset'],entry['sequence'],int(v[1])) if valid_raw_identity(entry['dataset'],v[1]) else None for v in values]
        target={'boxes':view.boxes_to_view(boxes),'original_boxes':boxes,'labels':torch.zeros(len(rows),dtype=torch.long),
                'ignore':ignore,'train_keys':keys,'raw_ids':values[:,1].long(),
                'visibility':values[:,8],'visibility_valid':values[:,8]>=0,
                'raw_gt':values,'original_xywh':xywh}
        file=sequence['images'][frame]
        with Image.open(file) as image: tensor=view.image(image)
        return {'image':tensor,'target':target,'view':view,'frame':frame,'sequence':entry['sequence'],
                'dataset':entry['dataset'],'partition':actual_partition,'path':str(file),
                'manifest_path':str(self.manifest_path.resolve()),'manifest_sha256':self.manifest_sha256,
                'image_sha256':sha256(file),'synthetic':self.synthetic}

    def __getitem__(self, index):
        sequence,start=self.clips[index]
        generator=torch.Generator().manual_seed(self.seed+index)
        flip=bool(torch.rand((),generator=generator)<.5) if self.augment else False
        brightness=float(.8+.4*torch.rand((),generator=generator)) if self.augment else 1.
        size=self.sequences[sequence]['size']
        shared=ViewMap(size,self.side,flip,brightness)
        return [self.frame(sequence,start+i,shared if i<2 else ViewMap(size,self.side)) for i in range(3)]


def collate_mot_clips(clips):
    # Preserve varying GT counts and explicit view metadata; trainer consumes one clip at a time.
    return clips


def build_mot_loader(manifest,partition='train',side=480,seed=42,num_workers=0):
    from torch.utils.data import DataLoader
    dataset=AdjacentMOTDataset(manifest,partition,side,seed)
    return DataLoader(dataset,batch_size=1,shuffle=False,num_workers=num_workers,collate_fn=collate_mot_clips,
                      generator=torch.Generator().manual_seed(seed),
                      multiprocessing_context='spawn' if num_workers else None)


def create_synthetic_sequence_fixture(directory, ignored=True, missing_frame=None):
    """Small explicitly marked MOT-format fixture, never a real MOT dataset."""
    directory=Path(directory)
    sequence=directory/'synthetic_sequence'
    (sequence/'img1').mkdir(parents=True,exist_ok=True)
    (sequence/'gt').mkdir(exist_ok=True)
    (sequence/'seqinfo.ini').write_text('[Sequence]\nname=synthetic_sequence\nimDir=img1\nimExt=.jpg\n'
                                        'seqLength=6\nimWidth=320\nimHeight=240\nframeRate=30\n')
    from PIL import ImageDraw
    rows=[]
    for frame in range(1,7):
        image=Image.new('RGB',(320,240),(60+frame*4,80,100))
        draw=ImageDraw.Draw(image)
        for identity,x in [(1,35+frame*2),(2,190-frame*2)]:
            if identity==2 and frame==2:continue  # disappearance then reappearance
            draw.rectangle((x,40,x+50,180),fill=(180,40*identity,40))
            rows.append(f'{frame},{identity},{x+1},41,50,140,1,1,0.8\n')
        if ignored:rows.append(f'{frame},99,1,1,20,30,0,8,0.1\n')
        if frame!=missing_frame:image.save(sequence/'img1'/f'{frame:06d}.jpg')
    (sequence/'gt/gt.txt').write_text(''.join(rows))
    payload={'schema':'uniqtrack_mot_v1','synthetic':True,'sequences':[{'dataset':'SYNTHETIC_MOT_FORMAT',
             'sequence':'synthetic_sequence','path':'synthetic_sequence','ranges':[
                 {'partition':'train','start':1,'end':3},{'partition':'reporting','start':4,'end':6}]}]}
    manifest=directory/'manifest.json'
    manifest.write_text(json.dumps(payload,indent=2))
    return manifest
