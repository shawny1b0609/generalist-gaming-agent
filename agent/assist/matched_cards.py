"""Remember a face at its own position, and check actual face-down returns."""
import cv2
import numpy as np
from .cell_actions import crops,click,wait

def fingerprint(p):
    # Discard the card background, preserving a small foreground drawing.
    bg=np.median(p[[0,1,-2,-1]],axis=(0,1))
    d=p-bg
    diff=cv2.GaussianBlur(d,(5,5),1.6)
    return cv2.resize(diff,(13,13),interpolation=cv2.INTER_AREA)

def gap(x,y):
    return float(np.mean(np.minimum(110,np.abs(x-y))))

class Match:
    def __init__(self):
        self.old=None
        self.known={};self.done=set()
        self.opened=[]
        self.awaiting=None
        self.pairs=0;self.finished=False
        self.delay=None;self.poor={}
    def choose(self,available):
        face=self.known.get(self.opened[0]) if self.opened else None
        # Prefer pairs which have both been seen.
        choices=[]
        for i in available:
            if i not in self.known:continue
            if face is None:
                for j in available:
                    if i<j and j in self.known:
                        choices.append((gap(self.known[i],self.known[j])+20*self.poor.get((i,j),0),i))
            else:
                pair=tuple(sorted((self.opened[0],i)))
                choices.append((gap(face,self.known[i])+20*self.poor.get(pair,0),i))
        unseen=[i for i in available if i not in self.known]
        if choices and (min(choices)[0]<4.4 or not unseen):return min(choices)[1]
        if unseen:return min(unseen)
        if available:return min(available)
    def step(self,o,im,g):
        if not 6<=g.count<=80 or g.count%2:return
        cards=crops(im,g,.32,32)
        if self.old is None:
            # Only start when the faces are down. A visible preview can
            # otherwise cause the back motif to be learned as a match.
            if np.percentile(abs(cards-np.median(cards,axis=0)),90)>11:return wait('preview')
            self.old=cards
        delta=np.abs(self.old-cards).mean((1,2,3))
        if self.awaiting is not None:
            i,t=self.awaiting
            if o.frame-t<16:return wait('flip')
            if delta[i]<4:
                if o.frame-t<26:return wait('flip')
                return
            self.known[i]=fingerprint(cards[i])
            self.opened.append(i)
            self.awaiting=None
            if len(self.opened)==2:
                self.delay=t;self.pairs+=1
        if len(self.opened)==2:
            a,b=self.opened
            # Let a mismatch turn back before issuing another command.
            if o.frame-self.delay<28:return wait('pair_settle')
            if max(delta[a],delta[b])<5:
                pair=tuple(sorted((a,b)))
                self.poor[pair]=self.poor.get(pair,0)+1
            elif min(delta[a],delta[b])>=7:
                self.done.update((a,b))
            elif o.frame-self.delay<41:return wait('pair_settle')
            else:return
            self.opened=[]
        if len(self.done)==g.count:
            self.finished=True
            return wait('last_pair')
        if self.pairs>=2*g.count:return
        choices=sorted(set(range(g.count))-self.done-set(self.opened))
        i=self.choose(choices)
        if i is None:return
        self.awaiting=(i,o.frame)
        # A hover style may make a closed card look different. Park in
        # an inter-cell gap after releasing, before judging a match.
        away=(g.left+.5*g.dx,g.top+.5*g.dy)
        return click(o,g.at(i),'reveal',away=away,index=i,remembered=len(self.known),cleared=len(self.done))
