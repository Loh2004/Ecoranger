import cv2
import torch
import numpy as np
import pandas as pd
import pyttsx3
import threading
import time
from ultralytics import YOLO

# Initialize text-to-speech engine with threading lock
engine = pyttsx3.init()
tts_lock = threading.Lock()  # Lock to prevent speech conflicts

def speak(text):
    with tts_lock:  # Ensures only one speech instance runs at a time
        engine.say(text)
        engine.runAndWait()

# Load trained YOLOv8 Model
model = YOLO("trained_model.pt")  # Load your trained model

# Load Animal Data from CSV
csv_file = "animals2.csv"
animal_data = pd.read_csv(csv_file)

# Convert CSV data to a dictionary (key = lowercase animal name)
animal_details = {row["Name"].lower(): row for _, row in animal_data.iterrows()}

# Open Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Set Camera Resolution
cap.set(3, 640)
cap.set(4, 480)

# Wild Animal classes from your trained model
animal_classes = ["cheetah", "fox", "hyena", "lion", "tiger", "wolf"]

# Detection settings
detected_animals = {}  # Dictionary to track last detection times
confirmed_animals = {}  # Track consecutive frame detections
frame_threshold =  17  # Number of frames an animal must be detected before confirming
speak_delay = 2  # Time in seconds before speaking about the same animal again
min_confidence = 0.60  # Minimum confidence threshold for detection

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Run YOLOv8 object detection
    results = model(frame, verbose=False)
    current_time = time.time()

    # Draw bounding boxes and labels
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coordinates
            class_id = int(box.cls[0])  # Class ID
            confidence = float(box.conf[0])  # Confidence score
            class_name = model.names[class_id].lower()  # Get class label (lowercase to match CSV)

            # Only process detections with confidence >= min_confidence
            if confidence < min_confidence:
                continue  # Skip low-confidence detections

            # Check if detected class is in the wild animal list
            if class_name in animal_classes:
                print(f"Detected: {class_name} ({confidence:.2f})")  # Debugging output

                # Track detections across frames
                if class_name not in confirmed_animals:
                    confirmed_animals[class_name] = 1  # Start tracking this animal
                else:
                    confirmed_animals[class_name] += 1  # Increment if detected again

                # Only confirm detection if seen in multiple frames
                if confirmed_animals[class_name] >= frame_threshold:
                    # Get animal details from CSV
                    details = animal_details.get(class_name, {})
                    species = details.get("Species", "Unknown")
                    life_expectancy = details.get("Life", "Unknown")
                    habitat = details.get("Habitat", "Unknown")
                    diet = details.get("Diet", "Unknown")
                    characteristics = details.get("Characteristics", "Unknown")

                    # Format display text
                    label = f"{class_name} ({confidence:.2f})"
                    info = f"Species: {species} | Life: {life_expectancy} | Habitat: {habitat} | Diet: {diet}"
                    char_text = f"Traits: {characteristics}"

                    # Draw bounding box and text
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    cv2.putText(frame, info, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    cv2.putText(frame, char_text, (x1, y2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # Speak details if enough time has passed since last announcement
                    if class_name not in detected_animals or (current_time - detected_animals[class_name]) > speak_delay:
                        speak(
                            f"This is a {class_name}. It belongs to the species {species}. It typically lives {life_expectancy}. It is commonly found in {habitat} and its diet consists of {diet}."
                        )
                        detected_animals[class_name] = current_time  # Update last spoken time
            else:
                # If details are missing, show only the name
                label = f"{class_name} ({confidence:.2f})"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Display the live video feed
    cv2.imshow("Live Animal Detection", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
