"""Small, explicitly synthetic COCO fixtures for data pipeline compatibility checks."""
import copy
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image,ImageDraw
import torch
from .upstream import load_modules,merged_config


def create_fixture(directory,count=4):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    images,annotations=[],[]
    for index in range(count):
        image=Image.new('RGB',(320,240),(32+index,48,64))
        draw=ImageDraw.Draw(image)
        boxes=[[30,20,70,110],[180,60,80,130]]
        for person,(x,y,w,h) in enumerate(boxes):
            draw.rectangle((x,y,x+w,y+h),fill=(180,90+person*80,50+index*5))
            annotations.append({'id':len(annotations)+1,'image_id':index+1,
                                'category_id':1,'bbox':[x,y,w,h],'area':w*h,'iscrowd':0})
        name=f'synthetic_{index+1:02d}.png'
        image.save(directory/name)
        images.append({'id':index+1,'file_name':name,'width':320,'height':240})
    payload={'info':{'description':'P0-R1 SYNTHETIC fixture, not MOT data'},
             'images':images,'annotations':annotations,'categories':[{'id':1,'name':'person'}]}
    annotation=directory/'synthetic_annotations.json'
    annotation.write_text(json.dumps(payload))
    return directory,annotation


def build_loader(directory,training=True,num_workers=0,batch_size=2):
    load_modules()
    from src.core import YAMLConfig
    from .upstream import SOURCE
    image_dir,annotation=create_fixture(directory)
    config=YAMLConfig(str(SOURCE/'configs/rtdetr/rtdetr_r50vd_6x_coco.yml'))
    section='train_dataloader' if training else 'val_dataloader'
    loader=config.yaml_cfg[section]
    loader['dataset']['img_folder']=str(image_dir)
    loader['dataset']['ann_file']=str(annotation)
    loader.update(batch_size=batch_size,num_workers=num_workers,drop_last=False,shuffle=False)
    # Use the official configuration factory and untouched augmentation operations/order.
    return config.train_dataloader if training else config.val_dataloader


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
