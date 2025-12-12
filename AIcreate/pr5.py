import cv2
from ultralytics import YOLO


model = YOLO('yolov8l.pt')
results = model.predict(source="images/red.jpeg", show=False) 
cv2.waitKey(100000)