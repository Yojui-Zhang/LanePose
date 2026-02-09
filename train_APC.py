from ultralytics import YOLO

# model = YOLO('./ultralytics/cfg/models/Yojui/yolov8_Rep-Pose.yaml') 
model = YOLO('./ultralytics/cfg/models/v8/yolov8s.yaml') 

results = model.train(data='./dataset/APC_person.yaml', 
                      epochs=150,
                      batch=64, 
#                       imgsz=(512, 288), 
                      imgsz=(640, 640), 
                      device=0,
#                       patience=0,
                      
#                       hsv_h = 0.0,
#                       hsv_s = 0.0,
#                       hsv_v = 0.0,
#                       translate = 0.0,
#                       scale = 0.0,
#                       fliplr = 0.0,
#                       flipud=0.1,
                      
                      cos_lr=True,
#                       pose = 32.0,
#                       box = 6.0,
                      name="APC_20251028"
                      )