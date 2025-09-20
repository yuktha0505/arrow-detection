from ultralytics import YOLO  # for YOLOv8-style usage


model = YOLO(r"C:\Users\yukth\OneDrive\Documents\Desktop\yolo11\runs\detect\train\weights\best.pt")

result=model.predict(r"C:\Users\yukth\OneDrive\Documents\Desktop\yolo11\dataset\images\train\43.jpg",save=True,conf=0.25)