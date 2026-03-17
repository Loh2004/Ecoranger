from ultralytics import YOLO
import cv2

# ✅ Step 1: Set the Correct Path to Your Dataset
DATA_YAML_PATH = r"C:\Users\Lenovo\PycharmProjects\mini_project_15\Wild animal detection.v7i.yolov8\data.yaml"

# ✅ Step 2: Load the Pre-trained YOLOv8 Model
model = YOLO("yolov8n.pt")  # Use "yolov8s.pt" for better accuracy

# ✅ Step 3: Train the Model
model.train(data=DATA_YAML_PATH, epochs=50, imgsz=640)

# ✅ Step 4: Load the Best Trained Model
trained_model_path = "runs/detect/train/weights/best.pt"  # Adjust if needed
model = YOLO(trained_model_path)

# ✅ Step 5: Test on a Sample Image
test_image = r"C:\Users\Lenovo\PycharmProjects\mini_project_15\Wild animal detection.v7i.yolov8\test\images\sample.jpg"
results = model(test_image, show=True)  # Show detection results

# ✅ Step 6: Run Real-time Detection with Webcam
cap = cv2.VideoCapture(0)  # Use 0 for webcam, or change to a video file path

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 Inference
    results = model(frame)

    # Draw Bounding Boxes
    for r in results:
        frame = r.plot()

    cv2.imshow("YOLOv8 Wild Animal Detection", frame)

    # Press 'q' to Exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# ✅ Step 7: Evaluate Model Performance
metrics = model.val(data=DATA_YAML_PATH, split="test")
print(metrics)

# ✅ Step 8: Export the Model for Deployment
model.export(format="onnx")  # Convert to ONNX format for deployment
