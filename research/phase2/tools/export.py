import shutil,sys
from ultralytics import YOLO
for h,w in ((160,256),(192,320),(256,416),(384,640)):
    shutil.copy('bundle/seok/weights/yolov8n-seg.pt','/tmp/v8.pt')
    d=YOLO('/tmp/v8.pt').export(format='ncnn',imgsz=[h,w])
    t=f'bundle/models/v8n_{h}x{w}_ncnn_model'; shutil.rmtree(t,ignore_errors=True); shutil.move(str(d),t)
