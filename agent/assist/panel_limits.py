"""Measure a visible overlay, then keep the controlled unit in sight."""
import numpy as np
import cv2
from .flight_objects import crop
from .flight_identity import motion

def boundary(raw,area,labels):
    if not area or len(labels)<2:return
    im,_=crop(raw,area)
    h,w=im.shape[:2]
    ymin=min(t for l,t,r,b in labels)*.5-area[1]
    heights=np.median([b-t for l,t,r,b in labels])*.5
    if not .6*h<ymin<h or heights<=0:return
    pos=max(1,int(ymin-3*heights))
    end=min(h,int(ymin+heights))
    band=im[pos:end]
    if len(band)<4:return
    mx=np.max(band,axis=2)
    mn=np.min(band,axis=2)
    median=float(np.median(np.max(im[int(.22*h):int(.55*h):4,::4],axis=2)))
    signal=(np.abs(mx.astype(np.int16)-median)>81)|((mx-mn)>110)
    fraction=signal.mean(axis=1)
    dense=fraction>.22
    begins=np.flatnonzero(dense[:-2]&dense[1:-1]&dense[2:])
    edge=int(begins[0])+pos if len(begins)else ymin-heights*.65
    return min(float(ymin),edge)/h

def keep_visible(bodies,speed,obs,own,keys,edge):
    if edge is None or own is None:return keys
    v=motion(obs.held,bodies.book['move'])[1]
    step=speed[1]
    down=bodies.book['move'][3]
    if down in keys and own.y+max(0,v)*step+step+own.h*.61>=edge:
        keys=[q for q in keys if q!=down]
    return keys

def recover(bodies,edge):
    """When the tracked unit vanishes against an edge, undo that motion once.
    Require a verified movement response. No guesses in the middle of the field.
    """
    old=bodies.previous
    if not old or bodies.positives<2 or not 1<=bodies.drops<=2:return []
    left,right,up,down=bodies.book['move']
    keys=[]
    if old.y>=(edge or .97)-max(.05,old.h,1.8*bodies.step):keys.append(up)
    elif old.y<max(.05,old.h,1.8*bodies.step):keys.append(down)
    if old.x<max(.045,old.w,1.6*bodies.step):keys.append(right)
    elif old.x>1-max(.045,old.w,1.6*bodies.step):keys.append(left)
    return keys
