from ultralytics import YOLO

# model = YOLO('./ultralytics/cfg/models/Yojui/yolov8_Rep.yaml') 
# model = YOLO('./ultralytics/cfg/models/Yojui/yolov8_Rep_auto_label.yaml') 
model = YOLO('./ultralytics/cfg/models/Yojui/yolov8_Rep-Pose.yaml') 


# model = YOLO('./ultralytics/cfg/models/v8/yolov8n.yaml') 
# model = YOLO('./ultralytics/cfg/models/v8/yolov8n-cls.yaml')
# model = YOLO('./ultralytics/cfg/models/v8/yolov8-pose.yaml') 

# model = YOLO("./runs/pose/lanepose20250731_s_model_640_384_6c_v2/weights/best.pt")

results = model.train(data='./dataset/lanepose.yaml', 
# results = model.train(data='./data/6_class.yaml', 
                      epochs=150,
                      batch=8, 
                      imgsz=(512, 288), 
                      device=0,
#                       patience=0,
                      
                      hsv_h = 0.0,
                      hsv_s = 0.0,
                      hsv_v = 0.0,
                      translate = 0.0,
                      scale = 0.0,
                      fliplr = 0.0,
#                       flipud=0.1,
                      
                      cos_lr=True,
#                       pose = 32.0,
#                       box = 6.0,
                      name="test1"
                      )