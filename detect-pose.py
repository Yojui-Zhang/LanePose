from ultralytics import YOLO


model = YOLO("./runs/pose/carkeypoint-20251209-Rep-9_4GFlops2/weights/best.pt")
# model = YOLO("./runs/weight/AutoKeypoint-Car/best.pt")



# source="/home/jovyan/datasets/es912/B10913118/_Dataset/KeyPoint/15point_7class_carkeypoint/20240603-nocheck-Error/images"
source="/home/jovyan/datasets/es912/Video_data/narrow_1920_1536_3.mp4"




# results = model(source, save_crop=True, name="predict_classify_20250728_1_", conf = 0.6)
# results = model(source, save = True, name = "pred_car_keypoint",conf = 0.4, iou = 0.9)
results = model(source, save = True, name = "pred_car_keypoint_narrow_3",conf = 0.4, iou = 0.4)

# =============================================================================================================