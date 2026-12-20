"""Detect repeating motion that fails to advance. Compare complete short
paths with earlier paths. Repeated inputs alone are not evidence of a loop."""
from collections import deque
class Progress:
    def __init__(self):
        self.trace=deque(maxlen=134)
        self.start=None
        self.moved=0.
        self.n=0
        self.until=0
        self.heading=0
    def visit(self,f,x,y,sign,advance,unit):
        if self.start is None:self.start=f
        scale=max(1.,float(unit))
        # Count small sustained changes too. A single noisy shift is weak
        # evidence, so require cumulative forward travel.
        self.moved=max(0.,self.moved+float(advance)/scale)
        if self.moved>.50:
            self.start=f;self.moved=0.
            self.trace.clear()
            self.until=0
        self.trace.append((f,float(x)/scale,float(y)/scale,int(sign)))
        if f-self.start<104 or len(self.trace)<16 or f<self.until:return
        a=list(self.trace);n=len(a)
        for k in range(3,min(57,(n-6)//2+1)):
            # Require the same segment three times, with the same command
            # at the same position. Half a jump is insufficient.
            d=0;match=True
            for i in range(n-6,n):
                t,u,v,q=a[i]
                for j in (i-k,i-2*k):
                    t2,w,b,r=a[j]
                    if q!=r or abs(t-t2-4*(i-j))>4:match=False;break
                    d+=abs(u-w)+abs(v-b)
                if not match or d>.98:match=False;break
            if match:
                self.trace.clear()
                self.n+=1
                self.start=f
                self.moved=0.
                self.until=f+(8,16,12)[(self.n-1)%3]
                return k
    def change(self,f,sign,where):
        if self.until<=f:return sign
        if not self.heading:self.heading=where
        return self.heading
