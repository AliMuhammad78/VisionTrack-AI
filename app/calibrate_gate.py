"""Select or confirm a gate and save normalized coordinates per fixed camera."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'config/gate_config.json'


def read_frame(video):
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f'Cannot read video: {video}')
    return frame


def valid_gate(lines):
    a, b = np.asarray(lines, dtype=float)
    if min(np.linalg.norm(a[1] - a[0]), np.linalg.norm(b[1] - b[0])) < 5:
        return False
    def sides(line, other):
        d = line[1] - line[0]
        return [d[0]*(p[1]-line[0,1])-d[1]*(p[0]-line[0,0]) for p in other]
    sa, sb = sides(a, b), sides(b, a)
    return (sa[0]*sa[1] > 0 and sb[0]*sb[1] > 0)


def read_config():
    if not CONFIG.exists() or not CONFIG.read_text().strip():
        return {}
    return json.loads(CONFIG.read_text())


def load_gate(camera, width, height):
    entry = read_config().get(camera)
    if entry is None:
        return None
    if abs((width/height)/entry['aspect_ratio'] - 1) > 0.02:
        return None  # Different aspect ratio: recalibrate, don't stretch blindly.
    scale = np.array([width-1, height-1])
    lines = np.rint(np.asarray(entry['lines']) * scale).astype(int)
    return lines if valid_gate(lines) else None


def save_gate(camera, frame, lines):
    h, w = frame.shape[:2]
    data = read_config()
    data[camera] = {
        'aspect_ratio': w/h,
        'lines': (np.asarray(lines, dtype=float)/[w-1,h-1]).tolist(),
    }
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    temp = CONFIG.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(CONFIG)


def calibrate(frame, camera, suggested=None):
    """Four clicks: A endpoints, then B endpoints. Enter saves; R resets; F swaps."""
    h,w = frame.shape[:2]
    scale = min(1.0, 1100/w, 650/h)
    dw,dh = max(1,round(w*scale)), max(1,round(h*scale))
    sx,sy = dw/w,dh/h
    points = [] if suggested is None else [tuple(map(int,p)) for line in suggested for p in line]
    name = 'VisionTrack gate calibration'
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    def click(event,x,y,flags,param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points)<4:
            points.append((min(w-1,max(0,round(x/sx))), min(h-1,max(0,round(y/sy)))))
    cv2.setMouseCallback(name,click)
    try:
        while True:
            view = cv2.resize(frame,(dw,dh))
            scaled = [(round(x*sx),round(y*sy)) for x,y in points]
            for i,p in enumerate(scaled):
                color = (0,0,255) if i<2 else (0,255,0)
                cv2.circle(view,p,5,color,-1)
                cv2.putText(view, f'{"A" if i<2 else "B"}{i%2+1}',p,cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
            for i,color in [(0,(0,0,255)),(2,(0,255,0))]:
                if len(scaled)>i+1:
                    cv2.line(view,scaled[i],scaled[i+1],color,2)
            message = ['Click A1 (outer)', 'Click A2 (outer)', 'Click B1 (inner)', 'Click B2 (inner)', 'Enter: save | R: redraw | F: swap A/B'][len(points)]
            cv2.rectangle(view,(0,0),(dw,34),(0,0,0),-1)
            cv2.putText(view,message,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(name,view)
            key=cv2.waitKey(25)&0xff
            if key in (27,ord('q')):
                return None
            if key==ord('r'):
                points.clear()
            if key==ord('f') and len(points)==4:
                points[:]=points[2:]+points[:2]
            if key in (10,13) and len(points)==4:
                lines=np.array(points,dtype=int).reshape(2,2,2)
                if not valid_gate(lines):
                    print('Invalid gate: draw two distinct non-crossing lines.')
                    continue
                save_gate(camera,frame,lines)
                print(f'Gate saved for camera {camera}: {CONFIG}')
                return lines
    finally:
        cv2.destroyAllWindows()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--video',default=str(ROOT/'data/videos/retail-video.mp4'))
    parser.add_argument('--camera',default=None)
    args=parser.parse_args()
    calibrate(read_frame(args.video),args.camera or Path(args.video).stem)

if __name__=='__main__':
    main()
