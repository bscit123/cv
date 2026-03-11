import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

img = cv2.imread(r"C:\Users\HP\Downloads\input.jpg")

results = model(img)

for r in results:
   annotated_img = r.plot()
   cv2.imshow("YOLOv8 Object Detection", annotated_img)
 
cv2.waitKey(0)
cv2.destroyAllWindows()
