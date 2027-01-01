"""Isolated judge. Receives group-level arrays and a fixed, deterministic empirical decoder."""
import json, sys, hashlib

import numpy as np
import torch
from scipy.special import erfc
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
G=18080
torch.set_num_threads(2)
def gpu(a):
    return torch.as_tensor(a,device='cuda',dtype=torch.float32)

class Compare:
    def __init__(self,ctrl):
        self.c=gpu(ctrl).T.contiguous().sort(dim=1).values
        self.n=len(ctrl)
        self.z=(self.c==0).sum(1).double()
        self.origin=torch.expm1(self.c).mean(1).double()
    def stats(self,group):
        # Rank sums against one common reference. Zero ties dominate the normal-approximation variance.
        p=group.T.contiguous()
        m,n=len(group),self.n
        l=torch.searchsorted(self.c,p,out_int32=True)
        r=torch.searchsorted(self.c,p,right=True,out_int32=True)
        u=(l+r).sum(1)*.5
        tie=self.z+(p==0).sum(1)
        var=(m*n/12)*((m+n+1)-(tie**3-tie)/((m+n)*(m+n-1)))
        z=(u.double()-m*n*.5)/var.clamp(min=1e-10).sqrt()
        fc=torch.log2((torch.expm1(p).mean(1).double()+1e-9)/(self.origin+1e-9))
        return torch.stack((z,fc)).cpu().numpy()
def fdr(z):
    p=erfc(abs(z)/np.sqrt(2.))
    idx=np.argsort(p)
    ok=np.flatnonzero(p[idx]<=.05*np.arange(1,len(idx)+1)/len(idx))
    mask=np.zeros(G,bool)
    if len(ok):mask[idx[:ok[-1]+1]]=True
    return mask
def metrics(y,yc,t,tc):
    d=cdist(y-yc,t-tc,metric='cityblock')
    n=len(y)
    ranks=np.diag(rankdata(d,axis=1,method="average"))
    return float(1-((ranks-1)/n).mean()), float(abs(y-t).mean())

class Judge:
    def __init__(self,s):
        self.phase=s
        a=np.load('design.npz')
        self.x=a['X'];self.y=a['Y'];self.ctrl=a['ctrl']
        self.control=np.memmap('ref.f32',dtype='float32',mode='c',shape=(int(a['nctrl']),G))
        self.pool=np.memmap('pool.f32',dtype='float32',mode='c',shape=(int(self.x[:150,0].sum()),G))
        self.c=Compare(self.control)
        t=np.load('judge_'+s+'.npz')
        self.t,self.tc,self.sizes=t['truth'],t['ctrl'],t['sizes'][:-1]
        assert list(self.sizes)==list(self.x[150:200,0] if s=='validation' else self.x[200:,0])
        self.real=np.load('real_'+s+'.npy')
        self.estimate={}
    def score(self,matrix,label):
        key=hashlib.sha256(matrix.tobytes()).hexdigest()
        if key in self.estimate:return self.estimate[key]
        assert matrix.shape==self.t.shape and np.isfinite(matrix).all()
        rng=np.random.default_rng(48193)
        recalls=[];ys=[]
        for i,n in enumerate(self.sizes):
            # Same archived cell resampling for all submissions. No access to test rows here.
            sample=gpu(self.pool[rng.integers(0,len(self.pool),size=n)])
            factor=gpu(matrix[i])/sample.mean(0).clamp(min=1e-7)
            sample.mul_(factor.clamp(min=0.,max=16.)).clamp_(0,12)
            ys.append(sample.mean(0).cpu().numpy())
            z,fc=self.c.stats(sample)
            selected=np.flatnonzero(fdr(z))
            truth=self.real[i]
            if truth.sum():
                rank=np.argsort(-np.abs(fc[selected]),kind="stable")
                recalls.append(truth[selected[rank[:truth.sum()]]].sum()/truth.sum())
        y=np.asarray(ys)
        pds,mae=metrics(y,self.ctrl,self.t,self.tc)
        ans=dict(PDS=pds,MAE=mae,DES=float(np.mean(recalls)))
        self.estimate[key]=ans
        return ans

def norm(z,b):
    return float(sum(max(0,(z[k]-b[k])/(1-b[k]) if k!='MAE' else 1-z[k]/b[k]) for k in b)/3)

def main():
    phase = sys.argv[1]
    if phase not in ("validation", "test"):
        raise ValueError("unknown evaluation partition")
    judge = Judge(phase)
    ref = np.broadcast_to(judge.y.mean(0), judge.t.shape).copy()
    base = judge.score(ref, "reference")
    print("METRICS " + json.dumps(base, allow_nan=False), flush=True)
    for filename in sys.stdin:
        means = np.load(filename.strip(), allow_pickle=False)
        values = judge.score(means, "submission")
        result = dict(score=norm(values, base), metrics=values)
        print("METRICS " + json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
