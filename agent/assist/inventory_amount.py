"""Visible evidence for carrying value, as opposed to the presence of cargo."""
import re,cv2,numpy as np

def guess_numeric(box,width,height):
    a,b,c,d=box
    h=max(1,d-b)
    x=int(max(0,a-.18*h));top=max(0,round(d-.13*h))
    r=min(width,round(a+max(c-a,3.7*h)));bottom=min(height,round(d+1.5*h))
    if r-x>8 and bottom-top>6:return x,top,r,bottom

def numeric_rows(rows,shape):
    from .load_status import LOAD,STORED
    selected={}
    for r in rows:
        if r['conf']<.8:continue
        for name,pattern in [('load',LOAD),('stored',STORED)]:
            m=pattern.fullmatch(r['text'].strip())
            if not m or m[1]!='' or name in selected:continue
            crop=guess_numeric(r['xyxy'],shape[1],shape[0])
            if crop:selected[name]=crop
    return selected

class Amount:
    """Confirm an initially empty number near an unambiguous label.
    Read individual numbers only on change. Abstain if uncertain.
    """
    def __init__(self,reader,rows,pic):
        self.reader=reader
        self.start_rows=rows
        self.bar=None
        self.level=None
        self.box=numeric_rows(rows,pic.shape)
        self.saved={}
        self.now={}
        self.age={}
        self.last_scan=-20
        self.wakes=0
        self.update(pic,0)
        # Adjacent headings can make a tall crop unreliable. Compare a tighter
        # view before deciding that this label is unusable.
        for n,(x,y,r,b) in list(self.box.items()):
            if self.now.get(n)==0:continue
            h=b-y
            opts=[(x,y,x+round((r-x)*u),y+round(h*v))for u,v in [(.82,.75),(.9,.8),(.77,.86)]]
            reads=reader.read(pic,opts)
            if sum(s.strip()=='0'for s,c in reads)>=2:
                j=max(range(len(reads)),key=lambda i:reads[i][1]if reads[i][0].strip()=='0'else -1.)
                if reads[j][1]>.88:
                    self.box[n]=opts[j];self.age[n]=0;self.now[n]=0
        for n in list(self.box):
            if self.now.get(n,1)!=0:self.box.pop(n)
        self.now={k:v for k,v in self.now.items()if k in self.box}
    def update(self,v,frame):
        needed=[]
        patch={}
        for k,(a,b,c,d)in self.box.items():
            tile=v[b:d,a:c]
            if tile.size==0:continue
            thumb=cv2.resize(tile,(52,20),interpolation=cv2.INTER_AREA)
            patch[k]=thumb
            if k in self.saved:
                diff=cv2.absdiff(thumb,self.saved[k]).max(2)
                if diff.mean()<2.5 and (diff>23).sum()<19:
                    self.age[k]=frame
                    continue
            needed.append(k)
        if needed and frame-self.last_scan>=4:
            self.last_scan=frame
            self.wakes+=1
            data=self.reader.read(v,[self.box[k]for k in needed])
            for k,(text,conf)in zip(needed,data):
                text=text.strip().replace(',','')
                if conf<.90 or not re.fullmatch('[0-9]{1,6}',text):continue
                self.now[k]=int(text)
                self.saved[k]=patch[k]
                self.age[k]=frame
        return {k:v for k,v in self.now.items() if frame-self.age.get(k,-100)<=3}

class Estimate:
    def __init__(self):
        self.values={}
        self.collision=None
        self.price=None
        self.seen=None
        self.last=0
        self.near={}
        self.collect=0
        self.stored=None
        self.finished=0
        self.note={}
        self.last_confirmed=-200
        self.contact=None
        self.refills=None
    def expected(self,index):
        import statistics
        got=self.values.get(int(index))
        if not got:return
        if self.collision is not None:
            from collections import Counter
            n,t=Counter(got).most_common(1)[0]
            if t>=2 and 3*t>=2*len(got):return n
            return
        return statistics.median(got)
    def update(self,data,units,body,frame):
        self.note=dict(numbers=dict(data))
        value=data.get('load')
        payout=data.get('stored')
        self.price=value
        self.collect=0
        if value is not None:
            if self.seen is not None and self.last>=frame-12:
                self.collect=value-self.seen
                if value==0 and self.seen>0 and payout is not None and self.stored is not None and payout>self.stored:
                    self.finished+=1
                    self.note['delivered']=payout-self.stored
                if self.collect>0:
                    options=set(i for i,last in self.near.items()if last>=frame-8)
                    self.note['gain']=self.collect
                    if len(options)==1 and frame-self.last_confirmed>4:
                        obj=next(iter(options))
                        accept=True
                        if self.collision is not None:
                            self.note['proposed']=obj
                            why=self.collision.assess(frame,body,obj)
                            self.note['check']=why
                            accept=why=='single'
                        if accept:
                            self.values.setdefault(obj,[]).append(self.collect)
                            self.values[obj]=self.values[obj][-21:]
                            self.note['item']=obj
                    self.last_confirmed=frame
                if value!=self.seen:self.near.clear()
            self.last=frame
            self.seen=value
        if payout is not None:self.stored=payout
        if body is not None:
            x,y,w,h=body[:4]
            for k in units.get('take',[]):
                dx=float(k[0]-x);dy=float(k[1]-y)
                reach=.54*(max(w,h)+max(k[2:4]))+6.
                if dx*dx+dy*dy<=reach*reach:
                    self.near[int(k[-2])]=frame
        if self.values:
            self.note['estimates']={str(int(i)):[len(s),int(np.median(s))]for i,s in self.values.items()}

class Choose:
    """Refine target choice only when an on-screen amount is legible."""
    def __init__(self,amount,mode,estimate=None):
        self.meter=amount
        self.estimate=estimate if estimate is not None else Estimate()
        self.estimate.near.clear()
        if 'effect'in mode:
            if self.estimate.contact is None:
                from .cause_meter import Contact
                self.estimate.contact=Contact()
            self.estimate.contact.clear()
            if 'supply'in mode or 'budget'in mode:
                if self.estimate.refills is None:
                    from .supply_purpose import Refills
                    self.estimate.refills=Refills()
                self.estimate.refills.restart()
        self.estimate.seen=None
        self.estimate.stored=None
        self.mode=mode
        self.numbers={}
        self.picked=None
        self.last=-100
        self.until=0
        self.pending=None

    def observe(self,obs):
        if self.meter and self.meter.box:
            from .screen_text import image
            pic=image(obs.image)
            self.numbers=self.meter.update(pic,obs.frame)
            if 'supply'in self.mode:
                from .resource_level import Bar
                if self.meter.bar is None:self.meter.bar=Bar(pic,self.meter.start_rows)
                self.meter.level=self.meter.bar.read(pic)

    def refine(self,trip,body,units,frame,rect,job,target):
        if not self.meter or 'load' not in self.meter.box:return job,target
        e=self.estimate
        e.update(self.numbers,units,body,frame)
        count=e.price
        signal=e.contact
        if signal is not None:
            signal.test(frame,body,(body[2]+body[3])*.5,count)
            e.note['evidence']=signal.record()
            if signal.event:e.note['probe']=signal.event
        supply=e.refills
        if supply is not None:
            supply.observe(frame,body,(body[2]+body[3])*.5,count,self.meter.level)
            if self.meter.level is not None:e.note.update(level=round(self.meter.level,3))
            if supply.sign:e.note['benefit']={str(i):int(n) for i,n in supply.sign.items()}
            if supply.got:e.note['seen_increase']=supply.got
        if 'audit' in self.mode or count is None:return job,target
        x,y,w,h=body
        l,t,r,b=rect
        u=min(r-l,b-t)
        pos=body[:2]
        upper=trip.home=='upper'
        home=np.array([x,t,w,h])if upper else trip.point
        if home is None:return job,target
        def way(p):
            return max(0,p[1]-t) if upper else np.linalg.norm(p[:2]-home[:2])
        if supply is not None and 'alarm'in self.mode and self.meter.bar is not None:
            alert=self.meter.bar.changed
            urgent=supply.emergency(frame,self.meter.level,alert)
            if alert:e.note['warning']=True
            if urgent is not None:
                options=[row for row in units.get('take',[])if int(row[-2])==urgent]
                if options:
                    row=min(options,key=lambda z:np.linalg.norm(z[:2]-pos))
                    e.note.update(urgent=int(urgent),chosen=int(urgent))
                    supply.plan(frame,row,self.meter.level)
                    self.picked=trip.target=row[:4]
                    trip.since=frame
                    return 'take',row[:4]
        if count>0:
            trip.load=True
            if self.last<frame-16:self.pending=None
            if e.collect>0:
                self.pending=None
                self.until=frame+14
            if 'chain' not in self.mode or frame>self.until:
                return 'return',home
        else:
            if e.collect<0:self.pending=None
            trip.load=False
            self.until=0
        self.last=frame
        items=units.get('take',[])
        if not len(items):
            return ('return',home) if count>0 else (job,target)
        candidates=np.stack(items)
        measures=np.array([e.expected(row[-2]) or -1 for row in candidates])
        known=[e.expected(i)for i in e.values if e.expected(i) is not None]
        if e.collision is not None:e.note['stable']={str(i):e.expected(i) for i in e.values}
        center=float(np.median(known)) if known else 1.
        values=np.where(measures<=0,center,measures)
        gap=np.linalg.norm(candidates[:,:2]-pos,axis=1)
        returns=np.array([way(q)for q in candidates])
        # Compare the time cost of an extra trip against the gain from a
        # particular item. A yet-unknown object is never assumed worthless.
        if 'price'in self.mode:
            attraction=np.clip(values/center,.33,3.0)**.54
            route_cost=gap+.34*returns+.24*u
            cost=route_cost.copy() if 'neutral'in self.mode else route_cost/attraction
        else:
            cost=gap+.19*returns
        cost+=candidates[:,-1]*.31*max(w,h)
        if self.picked is not None:
            err=np.linalg.norm(candidates[:,:2]-self.picked[:2],axis=1)
            cost-=np.where(err<max(w,h)*.8,max(w,h)*.75,0.)
        if signal is not None and not count:
            suspect=np.asarray([signal.prefer_other(int(q[-2])) for q in candidates])
            if supply is not None and suspect.any():
                kind='budget'if 'budget'in self.mode else 'reading'
                allowed=np.array([supply.permitted(frame,int(q[-2]),self.meter.level,kind) for q in candidates])
                first=int(cost.argmin())
                if suspect[first] and allowed[first]:
                    supply.commit(frame)
                    e.note['detour']=int(candidates[first,-2])
                suspect=suspect&~allowed
            if suspect.any() and not suspect.all():
                # Negative evidence for taking cargo does not mean danger.
                # Prefer other visible targets without forbidding this one.
                first=int(np.argmin(cost))
                if suspect[first]:e.note['replaced']=int(candidates[first,-2])
                cost=cost+suspect*(u*1.4)
        if count>0:
            # Limit detours. Revert to the last certain delivery as soon as
            # the extra contact stops increasing the number in the bag.
            extra=gap+returns-way(pos)
            allowed=(extra<.23*u)&(gap<.31*u)&(gap>.38*max(w,h))
            allowed&=(values>.30*count)|(extra<.085*u)
            if self.pending is not None:
                allowed&=np.linalg.norm(candidates[:,:2]-self.pending[:2],axis=1)<max(w,h)*.85
            if not allowed.any() or count>4.*center:
                self.until=0
                self.pending=None
                return 'return',home
            cost=np.where(allowed,extra+.22*gap-.075*u*values/max(1,center),np.inf)
        elif 'price'not in self.mode:return job,target
        idx=int(np.argmin(cost));row=candidates[idx]
        if 'price'in self.mode and not count:
            regular=route_cost+candidates[:,-1]*.31*max(w,h)
            if self.picked is not None:
                regular-=np.where(err<max(w,h)*.8,max(w,h)*.75,0.)
            plain=int(np.argmin(regular))
            e.note.update(nearest=int(candidates[plain,-2]),changed=bool(idx!=plain))
        if signal is not None and count==0:
            signal.plan(frame,pos,row[-2],row[:2],(row[2]+row[3])*.5)
            if supply is not None:supply.plan(frame,row,self.meter.level)
        if count>0:self.pending=row
        self.picked=trip.target=row[:4]
        trip.since=frame
        e.note.update(chosen=int(row[-2]),extra=count>0)
        return 'take',row[:4]
