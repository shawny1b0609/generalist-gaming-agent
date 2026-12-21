"""One control can affect several units. Score its swept positions against
approaching objects in a shared measurement frame. Axes are independent only
after calibration. Use the sign of the interaction for gather vs. avoidance.
"""
import numpy as np
def held(program,f,pair):
    return np.array([next((i+1 for cmd in program or [] if cmd['start_frame']<=t<cmd['end_frame']
                          for i,key in enumerate(pair) if key in cmd['keys']),0) for t in range(f,f+4)],np.int32)

def decide(units,axis,interval,active,forecast,extents,polarity=-1,spans=(0,-1,1,-2,2,-3,3),bounce=False):
    """units: [along, across, radius along, radius across, free, keyA, keyB]
    forecast[frame,object,coordinate]. extents[object,coordinate] are half sizes.
    Actions describe a pulse plus a release, respecting the in-flight input.
    """
    if not len(units) or forecast is None or len(forecast)<8 or not forecast.shape[1]:return 0,{}
    units=np.asarray(units,np.float32)
    dt=len(forecast);spans=np.asarray(spans,int)
    widths=units[:,2]
    lengths=np.maximum(1.,interval[1]-interval[0]-widths*2)
    offset=widths+interval[0]
    steps=np.zeros((len(spans),dt),np.int32)
    steps[:,:4]=active
    order=np.where(spans<0,1,2)
    steps[:,4:8]=(np.arange(4)<np.abs(spans)[:,None])*order[:,None]
    # Compare short committed moves. Assume a second pulse is available if
    # a contact remains on course. Re-evaluate on the very next observation.
    if dt>8:steps[:,8:]=np.tile(steps[:,4:8],(1,(dt-5)//4))[:,:dt-8]
    speed=units[:,4:7].T
    signed=units[:,0]-offset+np.cumsum(speed[steps],axis=1)
    if bounce:pos=offset+lengths-np.abs(signed%(lengths*2)-lengths)
    else:pos=offset+np.clip(signed,0,lengths)
    error=np.abs(forecast[:,:,1-axis,None]-units[:,1])-(extents[None,:,1-axis,None]+units[:,3])
    approach=np.maximum(units[:,3]*.34,1.5)
    ii,jj,kk=np.where((error<approach[None,None,:])&(np.arange(dt)[:,None,None]>=4))
    if not len(ii):return 0,{'contacts':0}
    limit=widths[kk]+extents[jj,axis]
    d=np.abs(pos[:,ii,kk]-forecast[ii,jj,axis])-limit
    margin=d/np.maximum(1.,.32*limit)
    discount=np.maximum(.14,1.-(ii-4)/(dt+1))
    duration=.028*np.abs(spans)
    if polarity<0:
        pressure=(np.maximum(0.,1.-margin).clip(0,5)+3.*(d<=0))*discount
        values=-pressure.max(1)-.19*pressure.mean(1)-duration
    else:
        values=(np.clip(1.-margin,0.,2.)*discount).max(1)-duration
    j=int(values.argmax())
    return int(spans[j]),dict(contacts=len(ii),eta=int(ii.min()+1),clear=round(float(d[j].min()),1),
        idle=round(float(d[0].min()),1),gain=round(float(values[j]-values[0]),2))
