from pathlib import Path
import threading
import math
import cv2
import numpy as np
import yaml
import pyclipper
import paddle.inference as paddle_infer

ROOT = Path(__file__).resolve().parent

class OCREngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.det = self._load('detection')
        self.rec = self._load('recognition')
        cfg = yaml.safe_load((ROOT/'recognition/inference.yml').read_text(encoding='utf-8'))
        self.chars = [''] + cfg['PostProcess']['character_dict']
        if ' ' not in self.chars:
            self.chars.append(' ')

    @staticmethod
    def _load(folder):
        path = ROOT/folder
        cfg = paddle_infer.Config(str(path/'inference.json'), str(path/'inference.pdiparams'))
        cfg.disable_gpu()
        cfg.set_cpu_math_library_num_threads(2)
        cfg.disable_glog_info()
        return paddle_infer.create_predictor(cfg)

    @staticmethod
    def _run(model, x):
        handle = model.get_input_handle(model.get_input_names()[0])
        handle.reshape(x.shape)
        handle.copy_from_cpu(np.ascontiguousarray(x, dtype=np.float32))
        model.run()
        return [model.get_output_handle(n).copy_to_cpu() for n in model.get_output_names()]

    @staticmethod
    def _order(points):
        p = np.asarray(points, dtype=np.float32)
        p = p[np.argsort(p[:,0])]
        left = p[:2][np.argsort(p[:2,1])]
        right = p[2:][np.argsort(p[2:,1])]
        return np.array([left[0],right[0],right[1],left[1]],dtype=np.float32)

    def detect(self, image):
        h,w = image.shape[:2]
        ratio = 960/max(h,w)
        nh,nw = max(32,math.ceil(h*ratio/32)*32),max(32,math.ceil(w*ratio/32)*32)
        x = cv2.resize(image,(nw,nh)).astype(np.float32)/255
        x = (x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        outputs = self._run(self.det,x.transpose(2,0,1)[None])
        maps = [a[0,0] for a in outputs if a.ndim==4 and a.shape[1]==1]
        if len(maps)!=1: raise RuntimeError(f'Unexpected detection outputs: {[a.shape for a in outputs]}')
        prob=maps[0]; mh,mw=prob.shape
        contours,_=cv2.findContours((prob>.3).astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        boxes=[]
        for contour in contours[:1000]:
            if len(contour)<3: continue
            rect=cv2.minAreaRect(contour)
            if min(rect[1])<3: continue
            poly=cv2.boxPoints(rect)
            mask=np.zeros(prob.shape,np.uint8)
            cv2.fillPoly(mask,[np.round(poly).astype(np.int32)],1)
            if not mask.any() or float(prob[mask>0].mean())<.6: continue
            area=abs(cv2.contourArea(poly)); perimeter=cv2.arcLength(poly,True)
            if perimeter<=0: continue
            offset=pyclipper.PyclipperOffset()
            offset.AddPath(np.round(poly).astype(int).tolist(),pyclipper.JT_ROUND,pyclipper.ET_CLOSEDPOLYGON)
            expanded=offset.Execute(area*1.5/perimeter)
            if len(expanded)!=1: continue
            rect=cv2.minAreaRect(np.asarray(expanded[0],np.float32))
            if min(rect[1])<5: continue
            box=self._order(cv2.boxPoints(rect))
            box[:,0]=np.clip(box[:,0]*w/mw,0,w-1)
            box[:,1]=np.clip(box[:,1]*h/mh,0,h-1)
            boxes.append(box)
        boxes.sort(key=lambda b:(float(b[:,1].mean()),float(b[:,0].min())))
        # Group nearby vertical centers, then order each row left to right.
        rows=[]
        for box in boxes:
            y=float(box[:,1].mean()); height=max(1,float(np.ptp(box[:,1])))
            if rows and abs(y-rows[-1][0])<=.5*min(height,rows[-1][1]):
                rows[-1][2].append(box)
            else: rows.append((y,height,[box]))
        return [b for _,_,row in rows for b in sorted(row,key=lambda b:float(b[:,0].min()))]

    @staticmethod
    def crop(image,b):
        w=max(1,int(max(np.linalg.norm(b[1]-b[0]),np.linalg.norm(b[2]-b[3]))))
        h=max(1,int(max(np.linalg.norm(b[3]-b[0]),np.linalg.norm(b[2]-b[1]))))
        if min(w,h)<2: return None
        dst=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],np.float32)
        crop=cv2.warpPerspective(image,cv2.getPerspectiveTransform(b,dst),(w,h),borderMode=cv2.BORDER_REPLICATE)
        return np.rot90(crop).copy() if h/w>=1.5 else crop

    def recognize(self,image):
        h,w=image.shape[:2]
        width=min(320,max(1,math.ceil(48*w/h)))
        x=cv2.resize(image,(width,48)).astype(np.float32).transpose(2,0,1)/255
        padded=np.zeros((3,48,320),np.float32); padded[:,:,:width]=(x-.5)/.5
        outputs=self._run(self.rec,padded[None])
        matches=[a for a in outputs if a.ndim==3 and a.shape[-1] in (len(self.chars),len(self.chars)-1)]
        if len(matches)!=1: raise RuntimeError(f'Unexpected recognition outputs: {[a.shape for a in outputs]}')
        p=matches[0][0]
        if not (np.all(p>=0) and np.allclose(p.sum(axis=-1),1,atol=.01)):
            p=np.exp(p-p.max(axis=-1,keepdims=True)); p/=p.sum(axis=-1,keepdims=True)
        ids=p.argmax(axis=-1); text=[]; scores=[]; prev=-1
        for i,k in enumerate(ids):
            if k!=0 and k!=prev:
                text.append(self.chars[k]); scores.append(float(p[i,k]))
            prev=k
        return ''.join(text),round(100*float(np.mean(scores)),2) if scores else 0.0

    def recognize_page(self,image):
        if image is None or image.size==0: raise ValueError('Invalid image')
        if image.ndim==2: image=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
        with self.lock:
            lines=[]
            for box in self.detect(image):
                crop=self.crop(image,box)
                if crop is None: continue
                text,conf=self.recognize(crop)
                if text.strip(): lines.append({'text':text,'confidence':conf,'box':box.tolist()})
        return {'text':'\n'.join(l['text'] for l in lines),'confidence':round(float(np.mean([l['confidence'] for l in lines])),2) if lines else 0.0,'lines':lines}

if __name__=='__main__':
    import sys,json,time
    if len(sys.argv)!=2: raise SystemExit('Usage: python ocr_engine.py image.png')
    engine=OCREngine()
    image=cv2.imdecode(np.fromfile(sys.argv[1],dtype=np.uint8),cv2.IMREAD_COLOR)
    start=time.perf_counter(); result=engine.recognize_page(image)
    result['elapsed_seconds']=round(time.perf_counter()-start,2)
    sys.stdout.reconfigure(encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
