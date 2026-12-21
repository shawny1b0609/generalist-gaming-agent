"""Identify one or more controlled units using both directions of a control.
A unit must respond to opposite inputs differently in the same part of
the screen. The model of each key includes motion during a release.
"""
from collections import Counter
import numpy as np
from .movement_links import Scan

def compatible(prev,here,x,y):
    j=x['axis'];k=1-j
    if j!=y['axis'] or x['pixels']!=y['pixels']:return False
    reversed_key=prev['key']!=here['key']
    if (x['on']*y['on']<0)!=reversed_key:return False
    if (x['gain']*y['gain']<0)!=reversed_key:return False
    speed=max(abs(x['on']),abs(y['on']))
    if speed<.55 or abs(abs(x['on'])-abs(y['on']))>max(.43,.23*speed):return False
    if abs(x['free']-y['free'])>max(.51,.32*speed):return False
    if not all(.47<=a/b<=2.1 for a,b in zip(x['size'],y['size'])):return False
    # Do not join distant actors even when both appear to respond to a pulse.
    if abs(x['xy'][k]-y['xy'][k])>max(.036,x['size'][k]*.88):return False
    max_shift=.56*max(x['size'][j],y['size'][j])+min(.17,(here['end']-prev['end'])*speed*1.14/x['pixels'][j])
    return abs(x['xy'][j]-y['xy'][j])<=max_shift

def tracks(log,pair,min_support=3):
    found=[]
    for row in log:
        if row['key'] not in pair:continue
        used=set()
        for u in row['candidates']:
            if abs(u['on'])<.55:continue
            matches=[(np.linalg.norm(np.subtract(u['xy'],nodes[-1][1]['xy'])),i)
                     for i,nodes in enumerate(found) if i not in used and compatible(nodes[-1][0],row,nodes[-1][1],u)]
            if matches:
                _,i=min(matches)
                found[i].append((row,u))
            else:
                i=len(found)
                found.append([(row,u)])
            used.add(i)
    result=[]
    for nodes in found:
        if len(nodes)<min_support:continue
        if len({r['key']for r,v in nodes})!=2:continue
        moves={k:float(np.median([v['on'] for r,v in nodes if r['key']==k]))for k in pair}
        last,unit=nodes[-1]
        # A measured effect is tied to the actual input, not its name.
        result.append(dict(axis=unit['axis'],n=len(nodes),steps=[r['end'] for r,v in nodes],xy=unit['xy'],
                           size=np.median([v['size'] for r,v in nodes],axis=0).round(5).tolist(),
                           pixels=unit['pixels'],free=float(np.median([v['free']for r,v in nodes])),
                           velocity=moves,from_frame=last['end']))
    return sorted(result,key=lambda u:-u['n'])

def linked(log,pair,min_support=3):
    units=tracks(log,pair,min_support)
    results=[]
    for i,x in enumerate(units):
        for y in units[i+1:]:
            if x['axis']!=y['axis'] or x['pixels']!=y['pixels']:continue
            j=x['axis'];k=1-j
            if abs(x['xy'][k]-y['xy'][k])<max(.1,1.35*max(x['size'][k],y['size'][k])):continue
            common=set(x['steps']) & set(y['steps'])
            if len(common)<2 or len({a['key'] for a in log if a['end'] in common})!=2:continue
            first,second=sorted((x,y),key=lambda z:z['xy'][k])
            v,w=first['velocity'][pair[0]],second['velocity'][pair[0]]
            relation='opposite'if v*w<0 else 'same'
            results.append(dict(axis=j,keys=list(pair),units=[first,second],relation=relation,count=len(common)))
    return sorted(results,key=lambda r:-r['count'])

class Discover:
    def __init__(self,pairs):
        self.exam=Scan()
        self.pairs=pairs
        self.log=[]
        self.complete={}
    def observe(self,obs):
        r=self.exam.step(obs)
        if not r:return
        self.log.append(r)
        for keypair in self.pairs:
            if r['key']not in keypair:continue
            verified=linked(self.log,keypair)
            if len(verified)==1:self.complete[tuple(keypair)]=verified[0]
        return self.complete
