"""Route one signal through visible binary junctions. One switch can be
approached more than once, possibly from another direction. The setting
has to agree on every visit. Return the settings *on the path* in order.
Inputs are local vertex indices, not game IDs or absolute coordinates.
"""
from heapq import heappush,heappop
from itertools import count

def route(edges,settings,entry,goal,limit=2048):
    if entry is None:return
    serial=count()
    front=[(0,0,next(serial),entry,{},(),frozenset())]
    for _ in range(limit):
        if not front:return
        edits,steps,_,s,fixed,path,seen=heappop(front)
        if s[0]==goal:return path
        if s in seen or s not in edges:continue
        i=s[0]
        for pos,t in edges[s].items():
            if t is None or (i in fixed and fixed[i]!=pos):continue
            cost=int(i not in fixed and settings[i]!=pos)
            move=(i,pos)
            heappush(front,(edits+cost,steps+1,next(serial),t,{**fixed,i:pos},path+(move,),seen|{s}))

def changes(path,settings):
    if path is None:return
    return list(dict.fromkeys(i for i,v in path if v!=settings[i]))
