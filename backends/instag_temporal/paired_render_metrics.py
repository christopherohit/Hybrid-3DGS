"""Paired held-out render metrics. Requires exact, raw PNG IDs from native renderer."""
from __future__ import annotations
import argparse
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
import lpips

from trial_protocol import expected_evaluation_ids, load_manifest, validate_data_split, validate_raw_export


def rgb(path):
    with Image.open(path) as im:
        if im.mode!="RGB":
            raise ValueError(f"non-RGB: {path}")
        return np.array(im,copy=True)


def as_tensor(a, device):
    return torch.from_numpy(a.transpose(2,0,1).copy()).to(device=device,dtype=torch.float32).unsqueeze(0)/255


def ssim(a,b):
    x=torch.arange(-5,6,dtype=a.dtype,device=a.device)
    w=torch.exp(-x.square()/4.5);w=w/w.sum()
    k=(w[:,None]*w[None,:]).expand(3,1,11,11)
    avg=lambda q:F.conv2d(q,k,groups=3)
    u,v=avg(a),avg(b)
    va,vb,c=avg(a*a)-u*u,avg(b*b)-v*v,avg(a*b)-u*v
    return float((((2*u*v+.01**2)*(2*c+.03**2))/((u*u+v*v+.01**2)*(va+vb+.03**2))).mean())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--reference",type=Path,required=True,help="native baseline raw RGB dir")
    p.add_argument("--candidate",type=Path,required=True,help="candidate raw RGB dir")
    p.add_argument("--data",type=Path,required=True,help="reference dataset root with ori_imgs/*.lms")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--trial-manifest", type=Path, help="predeclared split; defaults to Lieu pilot holdout")
    a=p.parse_args()
    manifest = load_manifest(a.trial_manifest) if a.trial_manifest else None
    ids = expected_evaluation_ids(manifest)
    if manifest is not None:
        validate_data_split(a.data, manifest)
    for path in (a.reference, a.candidate):
        validate_raw_export(path, ids)
    if a.output.exists():
        raise FileExistsError(a.output)
    net=lpips.LPIPS(net="alex").eval().to(a.device)
    prev=None
    rows=[]
    for j in ids:
        gt=rgb(a.reference/f"gt_{j}.png")
        if not np.array_equal(gt,rgb(a.candidate/f"gt_{j}.png")):
            raise ValueError(f"GT mismatch at {j}")
        imgs=[gt,rgb(a.reference/f"pred_{j}.png"),rgb(a.candidate/f"pred_{j}.png")]
        if any(x.shape!=gt.shape for x in imgs):
            raise ValueError("shape mismatch")
        g,x,y=[as_tensor(z,a.device) for z in imgs]
        def l(v,w):return float(net(v,w,normalize=True).item())
        def spatial(z):
            mse=float((z-g).square().mean())
            if not mse>0: raise ValueError("unexpected zero/nonfinite spatial MSE")
            return [-10*np.log10(mse),ssim(g,z),l(g,z)]
        with torch.inference_mode():
            rec={"id":j}
            for tag,z in (("A",x),("candidate",y)):
                rec.update({f"{k}_{tag}":v for k,v in zip(("psnr","ssim","lpips"),spatial(z))})
            if prev is not None:
                gprev,xprev,yprev,prev_lms=prev
                lms=np.loadtxt(a.data/"ori_imgs"/f"{j}.lms")[48:68]
                # Same union of lip landmarks across adjacent GT frames; does not
                # estimate output lip-sync, merely a motion preservation proxy.
                lms=np.concatenate([lms,prev_lms])
                h,w=gt.shape[:2]
                lo=np.floor(lms.min(axis=0)).astype(int)-4
                hi=np.ceil(lms.max(axis=0)).astype(int)+5
                x1,y1=np.maximum(lo,0);x2,y2=np.minimum(hi,[w,h])
                if x2<=x1 or y2<=y1:raise ValueError("empty mouth ROI")
                rec["tlpips_GT"]=l(g,gprev)
                gd=g-gprev
                gd_m=gd[:,:,y1:y2,x1:x2]
                gt_change=float(gd_m.abs().mean())
                rec["mouth_gt_change"]=gt_change
                for tag,z,zp in (("A",x,xprev),("candidate",y,yprev)):
                    d=z-zp;dm=d[:,:,y1:y2,x1:x2]
                    rec[f"tlpips_{tag}"]=l(z,zp)
                    rec[f"tlpips_abs_error_{tag}"]=abs(rec[f"tlpips_{tag}"]-rec["tlpips_GT"])
                    rec[f"gt_relative_delta_mae_{tag}"]=float((d-gd).abs().mean())
                    rec[f"mouth_delta_mae_{tag}"]=float((dm-gd_m).abs().mean())
                    rec[f"mouth_pred_change_{tag}"]=float(dm.abs().mean())
            prev=(g,x,y,np.loadtxt(a.data/"ori_imgs"/f"{j}.lms")[48:68])
        rows.append(rec)
        if j%25==0: print("SCORE",j,flush=True)
    output=a.output
    cols=sorted(set().union(*(r.keys() for r in rows)))
    with output.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=cols)
        writer.writeheader();writer.writerows(rows)
    stats={}
    for col in cols:
        if col=="id":continue
        arr=[r[col] for r in rows if col in r]
        stats[col]=float(np.mean(arr))
    for tag in ("A","candidate"):
        stats[f"mouth_motion_ratio_{tag}"]=stats[f"mouth_pred_change_{tag}"]/max(stats["mouth_gt_change"],1e-12)
    # Moving-block bootstrap on paired frame-level candidate-minus-baseline
    # differences; estimates within-clip uncertainty, not across seeds/users.
    def block_ci(values):
        arr=np.asarray(values,dtype=np.float64)
        if not np.isfinite(arr).all() or len(arr)<25:
            raise ValueError("invalid paired metric")
        rng=np.random.default_rng(0)
        n=len(arr); L=25
        starts=rng.integers(0,n-L+1,size=(2000,(n+L-1)//L))
        samples=arr[(starts[...,None]+np.arange(L)).reshape(2000,-1)[:,:n]]
        lo,hi=np.percentile(samples.mean(axis=1),[2.5,97.5])
        return [float(arr.mean()),float(lo),float(hi)]
    cis={}
    for field in ("psnr","ssim","lpips","tlpips","tlpips_abs_error",
                  "gt_relative_delta_mae","mouth_delta_mae"):
        k1,k2=f"{field}_A",f"{field}_candidate"
        cis[field]=block_ci([r[k2]-r[k1] for r in rows if k1 in r and k2 in r])
    print("METRICS",json.dumps(stats,sort_keys=True),flush=True)
    print("BLOCK25_CI_CANDIDATE_MINUS_A",json.dumps(cis,sort_keys=True),flush=True)
    print("SHA256",hashlib.sha256(output.read_bytes()).hexdigest(),flush=True)


if __name__=="__main__":
    main()
