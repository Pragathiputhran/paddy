# ==========================================
# PADDY LEAF DISEASE DETECTION USING YOLOv8
# FINAL TRAINING CODE
# ==========================================

# INSTALL REQUIRED LIBRARIES
# Run this first in terminal:
# pip install ultralytics

from ultralytics import YOLO

# ==========================================
# LOAD PRETRAINED YOLOv8 MODEL
# ==========================================
model = YOLO("yolov8n.pt")

# ==========================================
# TRAIN THE MODEL
# ==========================================
model.train(
    data="dataset.yaml",     # Dataset YAML file
    epochs=50,               # Number of training epochs
    imgsz=640,               # Image size
    batch=8,                 # Batch size
    workers=2,               # CPU workers
    name="paddy_disease",    # Folder name for saving model
    project="runs/detect"    # Save location
)

# ==========================================
# AFTER TRAINING
# BEST MODEL LOCATION:
# runs/detect/paddy_disease/weights/best.pt
# ==========================================

print("Training Completed Successfully!")

# ==========================================
# TEST THE TRAINED MODEL USING WEBCAM
# ==========================================

import cv2

# Load trained model
trained_model = YOLO("runs/detect/paddy_disease/weights/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Predict disease
    results = trained_model.predict(frame, conf=0.25)

    # Draw prediction results
    annotated_frame = results[0].plot()

    # Show output window
    cv2.imshow("Paddy Leaf Disease Detection", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
