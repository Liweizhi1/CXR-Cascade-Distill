"""Optional speed helpers. Same objectives, separate from live trainer."""
import torch
import numpy as np

def smooth_ap_dense(cur_logits, cur_targets, queued_logits, queued_targets, temp, weights):
    cur=cur_logits.float()
    targets=cur_targets.float()
    scores=torch.cat((cur,queued_logits),0) if queued_logits.numel() else cur
    labels=torch.cat((targets,queued_targets),0) if queued_targets.numel() else targets
    scores=scores.t()
    pos=(labels.t()>0.99)
    sim=torch.sigmoid((scores[:,None,:]-scores[:,:,None])/temp)
    eye=torch.eye(scores.shape[1],device=scores.device,dtype=torch.bool)[None]
    sim=sim.masked_fill(eye,0.0)
    rank_all=1.0+sim.sum(-1)
    rank_pos=1.0+(sim*pos[:,None,:]).sum(-1)
    npos=pos.sum(-1)
    ap=((rank_pos/rank_all.clamp_min(1.0))*pos).sum(-1)/npos.clamp_min(1)
    valid=(npos>=2)
    w=torch.as_tensor(weights,device=cur.device,dtype=torch.float32)*valid
    return ((1.0-ap)*w).sum()/w.sum().clamp_min(1.0)

def make_fast_ap_class(reference_class, weights):
    class FastAP(reference_class):
        def loss_and_enqueue(self,cur_logits9,cur_targets9):
            device=cur_logits9.device
            if self.q_logits is None:
                self.q_logits=torch.zeros((self.queue_size,self.num_classes),device=device,dtype=torch.float32)
                self.q_targets=torch.zeros_like(self.q_logits)
            loss=smooth_ap_dense(cur_logits9,cur_targets9,self.q_logits[:self.filled],self.q_targets[:self.filled],self.temp,weights)
            with torch.no_grad():
                b=cur_logits9.shape[0]
                first=min(b,self.queue_size-self.ptr)
                self.q_logits[self.ptr:self.ptr+first].copy_(cur_logits9[:first].detach())
                self.q_targets[self.ptr:self.ptr+first].copy_(cur_targets9[:first].detach())
                if first<b:
                    self.q_logits[:b-first].copy_(cur_logits9[first:].detach())
                    self.q_targets[:b-first].copy_(cur_targets9[first:].detach())
                self.ptr=(self.ptr+b)%self.queue_size
                self.filled=min(self.queue_size,self.filled+b)
            return loss
    return FastAP

@torch.no_grad()
def foreach_ema_update(self,model):
    self.updates+=1
    import math
    d=self.decay*(1.0-math.exp(-self.updates/200.0))
    source=model.state_dict()
    buckets={}
    for k,v in self.ema.state_dict().items():
        s=source[k].detach()
        if v.is_floating_point():
            buckets.setdefault((v.device,v.dtype),([],[]))
            a,b=buckets[(v.device,v.dtype)]
            a.append(v); b.append(s)
        else:
            v.copy_(s)
    for a,b in buckets.values():
        torch._foreach_mul_(a,d)
        torch._foreach_add_(a,b,alpha=1.0-d)

def search_best_global_gate_sorted(y_true,y_prob,grid=None):
    if grid is None:grid=np.linspace(0.05,0.85,161)
    grid=np.asarray(grid)
    yt=np.asarray(y_true,dtype=np.int32)[:,:9]
    yp=np.asarray(y_prob)[:,:9]
    support=yt.sum(0).astype(np.float64)
    if support.sum()<=0:return 0.5,0.0
    scores=np.zeros(len(grid),dtype=np.float64)
    for c in range(9):
        order=np.argsort(yp[:,c],kind="stable")
        s=yp[order,c]; t=yt[order,c]
        thresholds=grid.astype(s.dtype) if np.issubdtype(s.dtype,np.floating) else grid
        idx=np.searchsorted(s,thresholds,side="left")
        prefix=np.r_[0,np.cumsum(t,dtype=np.int64)]
        tp=support[c]-prefix[idx]
        npos=len(s)-idx
        denom=npos+support[c]
        f1=2.0*tp/np.maximum(denom,1e-12)
        scores+=(support[c]/support.sum())*f1
    i=int(np.argmax(scores))
    return float(grid[i]),float(scores[i])
