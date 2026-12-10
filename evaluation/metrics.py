"""Single-class detection metrics with independent GT matching and size-stratified AP.

Input predictions: list of dicts {'boxes': Nx4 cxcywh normalized, 'scores': N}.
Ground truths: list of arrays Nx4 normalized cxcywh.
Size bins are *manuscript-specific* normalized area thresholds, NOT official COCO bins.
"""
import numpy as np

THRESHOLDS = np.round(np.arange(.50, .951, .05), 2)

def _boxes(a):
    a=np.asarray(a,dtype=float).reshape(-1,4)
    if np.any(~np.isfinite(a)) or np.any(a[:,2:]<0): raise ValueError('invalid boxes')
    x,y,w,h=a.T
    return np.column_stack((x-w/2,y-h/2,x+w/2,y+h/2))

def iou_matrix(a,b):
    a=_boxes(a);b=_boxes(b)
    if len(a)==0 or len(b)==0:return np.zeros((len(a),len(b)))
    lt=np.maximum(a[:,None,:2],b[None,:,:2]);rb=np.minimum(a[:,None,2:],b[None,:,2:])
    inter=np.maximum(rb-lt,0).prod(-1);area_a=(a[:,2:]-a[:,:2]).prod(1);area_b=(b[:,2:]-b[:,:2]).prod(1)
    return inter/np.maximum(area_a[:,None]+area_b[None,:]-inter,1e-12)

def size_mask(boxes,category):
    area=np.asarray(boxes).reshape(-1,4)[:,2:].prod(-1)
    if category=='small':return area < .0025
    if category=='medium':return (area >= .0025)&(area < .0225)
    if category=='large':return area >= .0225
    if category=='all':return np.ones(len(area),dtype=bool)
    raise ValueError(category)

def ap_at(preds,gts,threshold=.5,category='all'):
    if len(preds)!=len(gts):raise ValueError('prediction/target image count mismatch')
    total=sum(int(size_mask(g,category).sum()) for g in gts)
    if not total:return float('nan')
    ranked=[]; matrices=[];valid=[]
    for i,(p,g) in enumerate(zip(preds,gts)):
        boxes=np.asarray(p['boxes']).reshape(-1,4);scores=np.asarray(p['scores']).reshape(-1)
        if len(boxes)!=len(scores): raise ValueError('box-score mismatch')
        ranked += [(float(s),i,j) for j,s in enumerate(scores)]
        matrices.append(iou_matrix(boxes,g));valid.append(size_mask(g,category))
    tp=[];fp=[];used=[set() for _ in gts]
    for _,i,j in sorted(ranked,key=lambda a:(-a[0],a[1],a[2])):
        mat=matrices[i]; candidates=np.where(valid[i])[0];hit=False;ignored=False
        # When evaluating one size bin, overlapping detections on other sizes are ignored
        # rather than counted as false positives.
        for k in np.argsort(-mat[j],kind='stable') if mat.shape[1] else []:
            if mat[j,k] < threshold:break
            if valid[i][k] and k not in used[i]:used[i].add(int(k));hit=True;break
            if not valid[i][k]:ignored=True;break
        if ignored and not hit:continue
        tp.append(int(hit));fp.append(int(not hit))
    if not tp:return 0.
    rec=np.cumsum(tp)/total;prec=np.cumsum(tp)/np.maximum(np.cumsum(tp)+np.cumsum(fp),1)
    return float(np.mean([max(prec[rec>=r],default=0.) for r in np.linspace(0,1,101)]))

def summarize(preds,gts,confidence=.25):
    out={}
    for category in ('all','small','medium','large'):
        values=[ap_at(preds,gts,t,category) for t in THRESHOLDS]
        prefix={'all':'','small':'S_','medium':'M_','large':'L_'}[category]
        out[prefix+'AP50']=values[0];out[prefix+'AP75']=values[5];out[prefix+'AP50_95']=float(np.nanmean(values)) if np.isfinite(values).any() else float('nan')
    tp=fp=fn=0;ious=[];center_errors=[]
    for p,g in zip(preds,gts):
        box=np.asarray(p['boxes']).reshape(-1,4); score=np.asarray(p['scores']).reshape(-1);g=np.asarray(g).reshape(-1,4)
        idx=np.where(score>=confidence)[0];idx=idx[np.argsort(-score[idx],kind='stable')];mat=iou_matrix(box,g);used=set()
        for j in idx:
            matches=[k for k in np.argsort(-mat[j],kind='stable') if k not in used and mat[j,k]>=.5]
            if matches:
                k=int(matches[0]);used.add(k);tp+=1;ious.append(mat[j,k]);center_errors.append(np.linalg.norm(box[j,:2]-g[k,:2])/max(np.linalg.norm(g[k,2:]),1e-12))
            else:fp+=1
        fn+=len(g)-len(used)
    out.update(TP=tp,FP=fp,FN=fn,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),F1=2*tp/max(2*tp+fp+fn,1),FNR=fn/max(tp+fn,1),mean_IoU=float(np.mean(ious)) if ious else None,mean_normalized_center_error=float(np.mean(center_errors)) if center_errors else None,confidence=confidence)
    return out
