import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'mask_classifier.h5')

print(f"Loading trained model from: {model_path}...")
if not os.path.exists(model_path):
    print(f"Error: Model file not found at {model_path}. Please run train.py first.")
    exit(1)

model = tf.keras.models.load_model(model_path)
class_names = ['Incorrect Mask', 'Mask', 'No Mask']

# Initialize the Haar Cascade face detector natively found via OpenCV
cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(cascade_path)

print("Initializing Webcam...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access the webcam.")
    exit(1)

print("\n--- Displaying Live Video stream! ---")
print("Press 'q' or 'ESC' on the camera window to safely close.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from camera. Exiting...")
        break

    # Haar Cascade requires grayscale for optimal detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    
    for (x, y, w, h) in faces:
        x1, y1 = x, y
        x2, y2 = x + w, y + h
        
        # Crop the face bounding box
        face_img = frame[y1:y2, x1:x2]
        
        # Error handling for invalid boxes against image borders
        if face_img.size == 0:
            continue
            
        # Resize to 224x224 (required by MobileNetV2)
        face_resized = cv2.resize(face_img, (224, 224))
        
        # Convert BGR to RGB (OpenCV uses BGR, but training with tf.keras uses RGB)
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        
        # Expand dims to match batch format: shape (1, 224, 224, 3)
        face_input = np.expand_dims(face_rgb, axis=0)
        face_input = preprocess_input(face_input)
        
        # Make prediction
        pred = model.predict(face_input, verbose=0)[0]
        class_idx = np.argmax(pred)
        label = class_names[class_idx]
        conf = pred[class_idx]
        
        # Design aesthetics for bounding boxes
        if label == 'Mask':
            color = (0, 255, 0)
        elif label == 'No Mask':
            color = (0, 0, 255)
        else:
            color = (0, 165, 255) # Orange for Incorrect Mask
            
        text = f"{label} {conf*100:.1f}%"
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Live Mask Detection", frame)
    
    # Break loop cleanly if q or ESC is pressed
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

# Clean up resources
cap.release()
cv2.destroyAllWindows()
print("Live stream stopped successfully.")
