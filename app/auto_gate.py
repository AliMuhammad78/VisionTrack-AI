"""Experimental gate suggestion for a fixed camera with an entrance near an image edge.
Not a doorway detector: a person must confirm the proposed gate before it is saved.
"""
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
if __package__:
    from .calibrate_gate import valid_gate
else:
    from calibrate_gate import valid_gate

ROOT=Path(__file__).resolve().parents[1]


def suggest_gate(video, model_path, tracker_path, seconds=30, device=0):
    from ultralytics import YOLO
    cap=cv2.VideoCapture(str(video))
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w<2 or h<2:
        cap.release(); return None
    size=min(w,h)
    tracks=defaultdict(list)
    model=YOLO(str(model_path))
    try:
        for i in range(max(1,int(fps*seconds))):
            ok,frame=cap.read()
            if not ok: break
            result=model.track(frame,tracker=str(tracker_path),classes=[0],device=device,persist=True,verbose=False,conf=0.1)[0]
            if result.boxes is None or result.boxes.id is None: continue
            for box,tid in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.id.int().cpu().tolist()):
                tracks[tid].append(((box[0]+box[2])/2,box[3]))
    finally:
        cap.release()
    candidates=[]
    for tid,pts in tracks.items():
        if len(pts)<8: continue
        pts=np.asarray(pts,dtype=float)
        # Evaluate both ends of a trajectory; orient from frame edge towards interior.
        for path in (pts,pts[::-1]):
            p=path[0]
            if min(p[0],p[1],w-1-p[0],h-1-p[1])>0.12*size: continue
            # Use the first sufficiently long displacement, not a distant turn.
            d=path-p
            idx=np.flatnonzero(np.linalg.norm(d,axis=1)>0.18*size)
            if not len(idx): continue
            u=d[idx[0]]/np.linalg.norm(d[idx[0]])
            candidates.append((tid,p,u))
    if not candidates: return None
    clusters=[]
    for _,p,u in candidates:
        group={}
        for tid,q,v in candidates:
            if np.linalg.norm(q-p)<0.20*size and np.dot(u,v)>0.65:
                group.setdefault(tid,(q,v))
        clusters.append(list(group.values()))
    best=max(clusters,key=len)
    if len(best)<3: return None
    center=np.median([p for p,u in best],axis=0)
    axis=np.mean([u for p,u in best],axis=0)
    norm=np.linalg.norm(axis)
    if norm<0.5: return None
    axis/=norm
    perp=np.array([-axis[1],axis[0]])
    offsets=[np.dot(p-center,perp) for p,u in best]
    half_width=max(0.10*size, max(abs(x) for x in offsets)+0.07*size)
    lines=[]
    for depth in (0.055*size,0.15*size):
        c=center+axis*depth
        p1,p2=c-perp*half_width,c+perp*half_width
        ok,a,b=cv2.clipLine((0,0,w,h),tuple(np.rint(p1).astype(int)),tuple(np.rint(p2).astype(int)))
        if not ok: return None
        lines.append([a,b])
    lines=np.array(lines,dtype=int)
    return lines if valid_gate(lines) else None
