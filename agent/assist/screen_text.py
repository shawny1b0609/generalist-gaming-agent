"""Read horizontal text from a JPEG or a BGR image with public PaddleOCR
models. No screenshot, OCR cache, or measurements are shared across games.
"""
import cv2
import numpy as np
from pathlib import Path
import time

DETECTORS=('PP-OCRv6_det_tiny','ch_PP-OCRv5_det_mobile','PP-OCRv6_det_small')
READERS=('en_PP-OCRv5_rec_mobile','PP-OCRv6_rec_tiny')

def image(data):
    if isinstance(data,np.ndarray):return data
    return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)

class ScreenText:
    def __init__(self,path,detect=0,read=0,threads=1):
        import onnxruntime as rt
        config=rt.SessionOptions()
        config.intra_op_num_threads=int(threads)
        config.inter_op_num_threads=1
        config.add_session_config_entry('session.intra_op.allow_spinning','0')
        config.add_session_config_entry('session.inter_op.allow_spinning','0')
        config.log_severity_level=3
        def net(name):
            path1=str(Path(path)/(name+'.onnx'))
            return rt.InferenceSession(path1,config,providers=['CPUExecutionProvider'])
        self.det=net(DETECTORS[detect]) if detect is not None else None
        self.rec=net(READERS[read])
        self.alphabet=['']+self.rec.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']
        assert len(self.alphabet)==self.rec.get_outputs()[0].shape[-1]
        self.det_time=self.rec_time=0.

    def locate(self,frame,side=1280,max_lines=26,limit=.29):
        start=time.monotonic()
        oh,ow=frame.shape[:2]
        ratio=min(2.,side/max(ow,oh))
        h,w=(max(64,32*round(sz*ratio/32))for sz in (oh,ow))
        bgr=cv2.resize(frame,(w,h),interpolation=cv2.INTER_LINEAR)
        arr=cv2.dnn.blobFromImage(bgr,1/255.,(w,h),(123.675,116.28,103.53),swapRB=False)
        arr/=np.asarray([.229,.224,.225],np.float32)[None,:,None,None]
        probability=self.det.run(None,{self.det.get_inputs()[0].name:arr})[0][0,0]
        mask=cv2.compare(probability,limit,cv2.CMP_GT)
        contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        results=[]
        for cnt in contours:
            x,y,a,b=cv2.boundingRect(cnt)
            if min(a,b)<3 or a<b*.25:continue
            block=probability[y:y+b,x:x+a]
            conf=float(cv2.mean(block,mask[y:y+b,x:x+a])[0])
            if conf<.458:continue
            pad=max(1.9,min(a,b)*.75*(max(a,b)/(a+b)))
            x0,y0=max(0,int((x-pad)*ow/w)),max(0,int((y-pad)*oh/h))
            x1,y1=min(ow,int((x+a+pad)*ow/w+1)),min(oh,int((y+b+pad)*oh/h+1))
            if x1-x0<3 or y1-y0<5:continue
            results.append((conf,[x0,y0,x1,y1]))
        self.det_time=time.monotonic()-start
        return sorted([p for c,p in sorted(results,reverse=True)[:max_lines]],key=lambda p:(p[1],p[0]))

    def read(self,frame,boxes,batch=8):
        if not boxes:
            self.rec_time=0.
            return []
        start=time.monotonic()
        crop=[]
        for i,(x1,y1,x2,y2) in enumerate(boxes):
            width=max(8,min(960,round(48*(x2-x1)/max(1,y2-y1))))
            crop.append((width,i,cv2.resize(frame[y1:y2,x1:x2],(width,48),interpolation=cv2.INTER_LINEAR)))
        crop.sort()
        results=[None]*len(crop)
        for j in range(0,len(crop),batch):
            part=crop[j:j+batch]
            width=max(64,(part[-1][0]+7)//8*8)
            buf=np.zeros((len(part),3,48,width),np.float32)
            for r,(n,i,v) in enumerate(part):
                buf[r,:,:,:n]=v.transpose(2,0,1).astype(np.float32)*(1/127.5)-1
            pred=self.rec.run(None,{self.rec.get_inputs()[0].name:buf})[0]
            for prob,(n,i,v)in zip(pred,part):
                labels=prob.argmax(1)
                good=np.flatnonzero((labels!=0)&(labels!=np.r_[-1,labels[:-1]]))
                text=''.join(self.alphabet[labels[r]]for r in good).strip()
                conf=float(np.mean(prob[good,labels[good]])) if len(good)else 0.
                results[i]=(text,round(conf,4))
        self.rec_time=time.monotonic()-start
        return results

    def scan(self,frame,side=1280,max_lines=26):
        bgr=image(frame)
        rect=self.locate(bgr,side,max_lines)
        result=self.read(bgr,rect)
        return [dict(text=s,conf=c,xyxy=r)for r,(s,c)in zip(rect,result)if s]
