from ultralytics import YOLO


model = YOLO("./runs/classify/Classify_20250827_clsnum18_/weights/best.pt")

source="/home/jovyan/datasets/es912/B10913118/_Dataset/classify/dataset/enhance_rotate/train/car_warning/0-2024_01_15_0005_rot10_n000.png"

results = model(source, save = True, name = "classify_test")