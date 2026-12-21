"""Estimate how many *different* things respond to one active input.
Use the interval already applied by the game, then subtract motion during
the short release. Position and speed are relative to the displayed image.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from .first_response import gray,vectors,center_table

def picture(data):
    rgb=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
    return gray(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB))
def probes(first,release,last,pressed=2,frames=4,axis=None):
    if not 0<pressed<frames or not(first.shape==release.shape==last.shape):return []
    h,w=first.shape
    a,b,c=vectors(first,release,last)
    if len(c)<3:return []
    # The control either adds to an existing drift or replaces that drift.
    on=(b-a)/pressed
    idle=(c-b)/(frames-pressed)
    diff=on-idle
    if not len(c):return []
    axes=[axis]if axis is not None else [0,1]
    cells=center_table(c,w,h)
    coverage=len(np.unique(cells))
    found=[]
    for j in axes:
        across=1-j
        for sign in (1,-1):
            gain=sign*diff[:,j]
            responsive=(gain>.67)&(np.abs(diff[:,across])<.5+.37*gain)
            if responsive.sum()<3:continue
            # A whole scrolling scene is not a large set of moving actors.
            if len(np.unique(cells[responsive]))>=max(9,coverage*.25):continue
            z=np.flatnonzero(responsive)
            # A matching pair of opposite edges may be far apart. Require
            # agreement on both intervals before merging the two.
            viable=np.ones(len(z),bool)
            sizes=np.array([w,h],np.float32)
            for k in np.argsort(-gain[z]):
                if not viable[k]:continue
                m=z[k]
                eps=.79+.17*gain[m]
                mask=viable & (abs(on[z,j]-on[m,j])<eps) & (abs(idle[z,j]-idle[m,j])<eps)
                mask &= (abs(c[z,j]-c[m,j])<.143*w)&(abs(c[z,across]-c[m,across])<.091*w)
                if mask.sum()<3:continue
                ii=z[mask]
                extent=np.ptp(c[ii],axis=0)
                if min(extent)<1.95 or max(extent)>.19*w:continue
                center=(c[ii].max(0)+c[ii].min(0))*.5
                speed=float(np.median(on[ii,j]));base=float(np.median(idle[ii,j]))
                value=abs(speed-base)
                if value<.79:continue
                if min(extent)<max(extent)*.10:continue
                # A changing effect that appears only in the perpendicular
                # dimension of a scan is not a controlled trajectory.
                if np.linalg.norm(np.median(on[ii]-idle[ii],axis=0)[across])>.46*value+.27:continue
                viable[mask]=False
                p=center/sizes
                found.append(dict(xy=p.round(6).tolist(),size=((extent+4)/sizes).round(5).tolist(),
                                  axis=j,on=round(speed,3),free=round(base,3),support=len(ii),
                                  pixels=[int(w),int(h)],gain=round(speed-base,3)))
    return sorted(found,key=lambda item:-abs(item['gain'])*min(12,item['support'])**.5)

def mirrored(candidates):
    """Two separate units accelerate in opposite directions when one key is used."""
    pairs=[]
    for n,a in enumerate(candidates):
        for b in candidates[n+1:]:
            if a['axis']!=b['axis']or a['gain']*b['gain']>=0:continue
            j=a['axis']
            distance=abs(a['xy'][1-j]-b['xy'][1-j])
            if distance<.15:continue
            if min(abs(a['gain']),abs(b['gain']))<.70*max(abs(a['gain']),abs(b['gain'])):continue
            if abs(a['on']+b['on'])>max(.84,.25*abs(a['on'])):continue
            if abs(a['free']+b['free'])>max(.90,.34*abs(a['free'])):continue
            same=np.array(a['size'])/np.array(b['size'])
            if not (.55<same.min() and same.max()<1.82):continue
            first,second=sorted((a,b),key=lambda q:q['xy'][1-j])
            pairs.append(dict(axis=j,gap=round(distance,4),first=first,second=second))
    return pairs

class Scan:
    def __init__(self):
        self.plan=None
        self.initial=None
    def step(self,obs):
        record=None
        if self.plan:
            key,t,count=self.plan;self.plan=None
            dt=obs.frame-t
            if count+1<=dt<=6:
                fps=obs.info.get('fps',20)
                half=next((buf for st,buf in obs.frames if round(st*fps)==t+count),None)
                if half:
                    opts=probes(self.initial,picture(half),picture(obs.image),count,dt)
                    record=dict(start=t,key=key,end=obs.frame,candidates=opts,pairs=mirrored(opts))
        self.initial=None
        active=[z for z in obs.program or [] if z.get('keys') and z['start_frame']==obs.frame and 1<=z['end_frame']-obs.frame<=3]
        if len(active)==1 and len(active[0]['keys'])==1:
            action=active[0]
            self.initial=picture(obs.image)
            self.plan=action['keys'][0],obs.frame,action['end_frame']-obs.frame
        return record
