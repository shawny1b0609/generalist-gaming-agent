"""Minimum-total-distance one-to-one matching for a small set of objects.
A repeated icon should not be mistaken for an extra copy of another one.
"""
import numpy as np

def match(cost):
    n,m=cost.shape
    if n>m or not np.all(np.isfinite(cost)):raise ValueError('insufficient candidates')
    # Successive shortest augmenting paths, one additional row at a time.
    left=[0.]*(n+1)
    right=[0.]*(m+1)
    parent=[0]*(m+1)
    back=[0]*(m+1)
    rows=cost.tolist()
    for row in range(1,n+1):
        j=0
        parent[0]=row
        dist=[float('inf')]*(m+1)
        seen=[False]*(m+1)
        while True:
            seen[j]=True
            i=parent[j]
            best=float('inf')
            for k in range(1,m+1):
                if seen[k]:continue
                d=rows[i-1][k-1]-left[i]-right[k]
                if d<dist[k]:
                    dist[k]=d
                    back[k]=j
                if dist[k]<best:best=dist[k];next_col=k
            for k in range(m+1):
                if seen[k]:
                    left[parent[k]]+=best
                    right[k]-=best
                else:dist[k]-=best
            j=next_col
            if parent[j]==0:break
        while j:
            before=back[j]
            parent[j]=parent[before]
            j=before
    order=[None]*n
    for k in range(1,m+1):
        if parent[k]:order[parent[k]-1]=k-1
    return tuple(order)

def identify(tiles,examples):
    def normalize(x):
        return (x-x.mean(1,keepdims=True))/np.maximum(4.,x.std(1,keepdims=True))
    cost=np.abs(normalize(tiles)[:,None]-normalize(examples)[None]).mean(2)
    nearest=tuple(map(int,cost.argmin(1)))
    if cost.min(1).max()>.47:return
    assignment=nearest if len(set(nearest))==len(nearest) else match(cost)
    if cost[range(len(tiles)),assignment].max()>.48:return
    return assignment
