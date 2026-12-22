"""Read a rotating play area as a line of adjacent positions.
All angles are screen clockwise. No game IDs or palette names."""
import cv2,math,numpy as np
from functools import lru_cache

def sweep(img):
    h,w=img.shape[:2]
    return cv2.warpPolar(img,(200,360),(w*.5,h*.5),min(h,w)*.5,
                         cv2.INTER_LINEAR+cv2.WARP_FILL_OUTLIERS)

def shift(first,second):
    # Which angular displacement best explains what followed one press?
    # Exclude the centre (often a readout), outer moving parts and borders.
    def view(a):
        return cv2.resize(a[:,21:69],(21,360),interpolation=cv2.INTER_AREA).astype('float32')
    a,b=view(first),view(second)
    costs=cv2.matchTemplate(np.vstack([b[-120:],b,b[:120]]),a,cv2.TM_SQDIFF).reshape(-1)
    ix=int(np.argmin(costs))
    d=ix-120
    if not 10<=abs(d)<=120:return
    n=round(360/abs(d))
    if abs(abs(d)-360./n)>1.6:return
    # Pixel agreement over the parts that moved.
    different=np.abs(a-b).mean(2)
    part=different>17
    if part.sum()<70:return
    rest=np.abs(np.roll(a,d,axis=0)-b).mean(2)[part]
    support=np.mean(rest<different[part]*.68)
    if support<.51 or float(costs[ix])>.81*float(costs[120]):return
    return n,1 if d>0 else -1,round(float(support),3)

def edge(view,n):
    a=view.astype(np.float32)
    radial=np.abs(a[:,2:]-a[:,:-2]).mean((0,2))
    r=int(np.argmax(radial[18:100]))+19
    if radial[r-1]<12:return
    # Fit the angular phase from spokes or the corners of the centre.
    z=a[:,max(10,r-14):r+20]
    score=np.abs(np.roll(z,1,0)-np.roll(z,-1,0)).mean((1,2))
    v=score@np.exp(2j*np.pi*n*np.arange(360)/360)
    offset=float(np.angle(v)*180/np.pi/n) if abs(v)>.038*score.sum() else 0.
    return r,offset

def near(a,b):
    if a is None or b is None:return False
    d=abs(a-b)
    return min(d,180-d)<10

def region(line,lo,hi):
    vals=line[lo:hi]
    peak=int(np.argmax(np.bincount(vals.astype(int),minlength=180)))
    return int((peak+np.median((vals.astype(int)-peak+90)%180-90))%180)

def faces(view,n,r,offset):
    """Compact radial runs at the middle of each face. Each segment has a
    colour sample, start and end radius. Keep airborne segments separately."""
    hsv=cv2.cvtColor(view,cv2.COLOR_BGR2HSV)
    data=[]
    step=360/n
    off=(np.arange(n)+.5)*step+offset
    col=np.rint(off[:,None]+np.linspace(-.093,.093,7)*step).astype(int)%360
    z=hsv[col].astype(np.int16)
    alpha=(z[:,:,:,1]>116)&(z[:,:,:,2]>115)
    strong=alpha.sum(1)>=4
    # Average hue in circular space around an actual sample. Ignore
    # non-coloured pixels in mixed pixels close to a boundary.
    h=z[:,:,:,0]
    sample=h[np.arange(n)[:,None],alpha.argmax(1),np.arange(200)]
    hue=(sample+((((h-sample[:,None]+90)%180-90)*alpha).sum(1)/np.maximum(1,alpha.sum(1))).round().astype(int))%180
    total=[]
    for on,line in zip(strong,hue):
        borders=(np.abs((line-np.roll(line,1)+90)%180-90)>=13)
        ids=np.flatnonzero((on!=np.roll(on,1))|(borders&on))
        cuts=sorted(set([r-2,200]+[int(q)for q in ids if q>r-2]))
        row=[]
        for a,b in zip(cuts,cuts[1:]):
            if not on[a] or b-a<3:continue
            c=region(line,a,b)
            if row and a-row[-1][1]<=1 and near(c,row[-1][2]):
                row[-1]=(row[-1][0],b,c)
            else:row.append((a,b,c))
        data.append(row)
        total+=[b-a for a,b,c in row if (b-a)>=4]
    if not total:return None
    # Several parts of the same shade can touch. Estimate the unit thickness
    # from the lower cluster of widths instead of an absolute pixel value.
    width=float(np.percentile(total,32))
    if width>r*.61 or width<3:return None
    board=[];air=[]
    for i,row in enumerate(data):
        here=[]
        for a,b,c in row:
            if b-a<.45*width:continue
            start=r+width*len(here)
            if a-start<.40*width:
                here.extend([c]*max(1,round((b-a)/width)))
            else:air.append((round((a-r)/width,2),i,c))
        board.append(here)
    return board,sorted(air),width

def component(board,i,h,color):
    n=len(board);stack=[(i,h)];seen=set()
    while stack:
        j,k=stack.pop()
        if (j,k) in seen or not 0<=k<len(board[j]) or not near(color,board[j][k]):continue
        seen.add((j,k))
        stack.extend((((j-1)%n,k),((j+1)%n,k),(j,k-1),(j,k+1)))
    return seen

def place(board,at,color):
    # The top item can connect to the previous one or to its neighbours.
    after=[s.copy()for s in board];y=len(board[at])
    after[at].append(color)
    hit=component(after,at,y,color)
    gain=0
    while len(hit)>=3 and gain<30:
        gain+=len(hit)
        for j,k in sorted(hit,reverse=True):after[j].pop(k)
        again=set()
        for j,k in hit:
            if k<len(after[j]):
                linked=component(after,j,k,after[j][k])
                if len(linked)>=3:again.update(linked)
        hit=again
    return after,gain

def position(board,air,how='match'):
    n=len(board)
    def turns(i):return (i+n//2)%n-n//2
    def risk(b):return .145*sum(len(s)**2 for s in b)+.7*max(map(len,b))**1.36
    if not air:return
    depth,origin,tone=air[0]
    choices=[]
    for j,row in enumerate(board):
        move=turns(origin-j)
        if how=='short':
            value=-len(row)
        else:
            nxt,gained=place(board,j,tone)
            value=gained*3.-risk(nxt)
            if not gained and len(component(nxt,j,len(row),tone))>1:value+=3.15
            if len(air)>1 and how=='pair':
                _,side,shade=air[1]
                fut=[]
                for k in range(n):
                    b,w=place(nxt,k,shade)
                    score=2*w-risk(b)+risk(nxt)-.27*abs(turns(side-k-move))
                    if not w and len(component(b,k,len(nxt[k]),shade))>1:score+=2.5
                    fut.append(score)
                value+=.58*max(fut)
        waste=max(0.,abs(move)*.62+len(row)-depth+.42)
        choices.append((value-.33*abs(move)-3.2*waste,move))
    return max(choices)[1]
