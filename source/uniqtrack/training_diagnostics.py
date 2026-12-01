"""Detached diagnostics only; never added to the training objective."""
import torch
from .audit_proposals import proposed_vfl_reference


@torch.no_grad()
def main_loss_partition(official,outputs,raw,target,assignment,detection_queries,ignore_mask):
    """Additive main branch split by DetQ / TrackQ using the SAME GT denominator.

    Includes unmatched classification rows; positive regression only. Auxiliary
    and DN losses remain in the total and are not claimed to be partitioned here.
    """
    norm=max(1,len(target['boxes']))
    q,g=assignment
    n=outputs['pred_logits'].shape[1]
    report={}
    for name,start,end in [('detection',0,detection_queries),('track',detection_queries,n)]:
        selected=(q>=start)&(q<end)
        indices=[(q[selected]-start,g[selected])]
        prediction={key:outputs[key][:,start:end].detach() for key in ['pred_logits','pred_boxes']}
        if end==start:
            values={key:0. for key in ['loss_vfl','loss_bbox','loss_giou']}
        else:
            if ignore_mask:
                regions=raw['boxes'][raw['ignore']]
                merged=dict(target,boxes=torch.cat((target['boxes'],regions)),
                    labels=torch.cat((target['labels'],target['labels'].new_zeros(len(regions)))),
                    ignore=torch.cat((torch.zeros(len(target['boxes']),dtype=torch.bool,device=q.device),
                                      torch.ones(len(regions),dtype=torch.bool,device=q.device))))
                values={'loss_vfl':proposed_vfl_reference(prediction,[merged],indices,norm,official.alpha,official.gamma)}
            else:values=official.get_loss('vfl',prediction,[target],indices,norm)
            values.update(official.get_loss('boxes',prediction,[target],indices,norm))
            values={key:float(value*official.weight_dict[key]) for key,value in values.items()}
        report[name]={'queries':end-start,'positive_queries':int(selected.sum()),'weighted_losses':values,'sum':sum(values.values())}
    report['scope']='main_only_additive_diagnostic_not_extra_objective_or_identity_loss'
    return report
