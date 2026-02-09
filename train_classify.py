from ultralytics import YOLO

# Load a model
# model = YOLO("./ultralytics/cfg/models/Yojui/yolov8_Rep-Classify.yaml")  # build a new model from YAML
model = YOLO("./ultralytics/cfg/models/v8/yolov8-cls.yaml")  # build a new model from YAML

# Train the model
# results = model.train(data="../_Dataset/classify/dataset/enhance_rotate",
results = model.train(data="../../YOLO-dataset/classify/sigh_data",
                      epochs=150,
                      batch=128, 
                      imgsz=(192, 128),     #120 40  /  200 80    /    160  80
                      device=0,
#                       patience=0,
                      
                      hsv_h = 0.0,
                      hsv_s = 0.0,
                      hsv_v = 0.0,
#                       translate = 0.0,
                      scale = 0.0,
                      fliplr = 0.0,
                      flipud = 0.0,
                      
                      erasing = 0.0,    #Classify
                      auto_augment = None,    #Classify ('randaugment', 'autoaugment', 'augmix', None)
                                            
                      cos_lr=True,
#                       pose = 32.0,
#                       box = 6.0,
                      name="classify_car-clsnum18-yolov8s192x128-keypoint_20251217"
                      )