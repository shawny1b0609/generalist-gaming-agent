"""A small visual dictionary built from one unlabelled observation.
The briefing interpreter can assign simultaneous roles to its numbered entries.
"""
from .aim_objects import sense
import cv2,numpy as np

def desc(f):
    # Color distances help re-identify an instance inside this game only.
    # Scale, aspect and occupancy permit animated palette or orientation changes.
    return np.c_[f[:,4:7]/64.,np.log(f[:,7].clip(1))/.95,
               np.log(f[:,2]*f[:,3])/.94,(np.minimum(f[:,2],f[:,3])/np.maximum(f[:,2],f[:,3]))/.63]

def groups(f,shape,cap=9):
    if not len(f):return []
    v=desc(f)
    patch=[]
    order=np.argsort(-f[:,7])
    lower=max(9.,(min(shape[2:4])*.009)**2)
    for i in order:
        if f[i,7]<lower:continue
        if patch:
            dist=np.linalg.norm(v[[t[0]for t in patch]]-v[i],axis=-1)
            if dist.min()<1.38:
                patch[int(np.argmin(dist))].append(i)
                continue
        patch.append([i])
    def rank(t):
        i=t[0]
        return (f[i,7]**.72)*(1.+min(.8,.17*(len(t)-1)))*(1.+f[i,9]/245.)
    return sorted(patch,key=rank,reverse=True)[:cap]

def panel(blob,read=sense):
    f,_,s,_=read(blob)
    patches=groups(f,s)
    bgr=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
    h,w=bgr.shape[:2]
    view=cv2.resize(bgr,(756,round(756*h/w)),interpolation=cv2.INTER_AREA)
    height=view.shape[0]
    sheet=np.full((height+128,756,3),237,np.uint8)
    sheet[:height]=view
    catalog=[]
    for index,t in enumerate(patches):
        i=t[0]
        x,y,a,b=f[i,:4]
        point=(s[:2]+[x,y])/s[4:]
        cx,cy=map(int,np.rint(point*[w,h]))
        half=max(4,round(.73*max(a,b)*w/s[4]))
        cut=bgr[max(0,cy-half):cy+half,max(0,cx-half):cx+half]
        if cut.size==0:raise ValueError('outside panel')
        big=cv2.resize(cut,(76,76),interpolation=cv2.INTER_NEAREST)
        x0=index*84
        sheet[height+9:height+85,x0+4:x0+80]=big
        cv2.putText(sheet,str(index+1),(x0+32,height+116),cv2.FONT_HERSHEY_DUPLEX,.91,(5,5,5),2,cv2.LINE_AA)
        catalog.append(dict(id=index+1,examples=len(t),prototype=desc(f[t]).mean(0).tolist(),raw=f[t].tolist(),
                            center=point.tolist()))
    return cv2.imencode('.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,94])[1].tobytes(),catalog

FIELDS=('self','collect','drop','avoid','attack')
def prompt(info):
    # The policy needs tags, not a list of game names, free-form code or scores.
    return """You are identifying objects to control this game from one screenshot.
The game is on top. At the bottom are numbered enlarged samples cropped from that screenshot.
Assign each role the number of its matching sample. Treat a sample as representing its whole family.
Use 0 for a missing role or if no sample represents the role. An enemy can be both attack and avoid.
self = the player we control. collect = the object to pick up for progress. drop = place to deliver or exit.
avoid = collision hazard. attack = an opponent we should shoot. Ignore HUD text, particles and decoration.
Game description: """+str(info['description'])+"\nControls: "+str(info['controls'])+"""
Return only a JSON dictionary of five integer IDs, using these keys: self, collect, drop, avoid, attack."""

def assign(data,items):
    if not isinstance(data,dict):return {}
    chosen={}
    for k in FIELDS:
        v=data.get(k,0)
        if str(v).isdecimal()and 0<int(v)<=len(items):
            chosen[k]=dict(items[int(v)-1])
    return chosen
