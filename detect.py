from ultralytics import YOLO


# model = YOLO("./runs/pose/lanepose20250728_s_model_512_288-4c-final_v2/weights/best.pt")
model = YOLO("./runs/pose/#curve_loss/lanepose20250811_s_model_640_640_6c_02curveloss/weights/best.pt")
# model = YOLO("./runs/pose/#6c/lanepose20250809_s_model_640_640_6c_v1/weights/best.pt")
# model = YOLO("./runs/Auto_Label/auto_6_class_20250729/weights/best.pt")

# source="/home/jovyan/datasets/es912/B10913118/_Dataset/KeyPoint/temp/yolov8data2/images4"
# source="/home/jovyan/datasets/es912/Video_data/vecow-demo.mp4"
source="/home/jovyan/datasets/es912/Video_data/FC/WIN_20240321_17_29_02_Pro_Bend.mp4"
# source="/home/jovyan/datasets/es912/B10913118/_Dataset/KeyPoint/15point/acc_datasets/images"



# results = model(source, save_crop=True, name="predict_classify_20250728_1_", conf = 0.6)
results = model(source, save = True, name = "pred_Bend_newloss_02_",conf = 0.4, iou = 0.9)
# results = model(source, save = True, name = "pred_3class_20250801",conf = 0.6, iou = 0.8)

# =============================================================================================================
