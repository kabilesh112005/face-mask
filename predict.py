import os
import cv2
import numpy as np
import tensorflow as tf
import subprocess
import json
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def get_faces(img_path):
    # Run RetinaFace in an isolated subprocess to prevent Keras 2 vs 3 clashes
    script = f"""import json, numpy as np; from retinaface import RetinaFace
def default(o):
    if isinstance(o, np.generic): return o.item()
    raise TypeError
faces = RetinaFace.detect_faces(r'{img_path}')
if isinstance(faces, tuple): faces = {{}}
print('__FACE_START__')
print(json.dumps(faces, default=default))
print('__FACE_END__')
"""
    result = subprocess.run(['python', '-c', script], capture_output=True, text=True)
    if result.returncode == 0 and '__FACE_START__' in result.stdout:
        out = result.stdout.split('__FACE_START__')[1].split('__FACE_END__')[0].strip()
        try:
            return json.loads(out)
        except Exception as e:
            print("Dict parse error:", e)
    else:
        print("Face detection subprocess failed:", result.stderr)
    return {}

base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, 'mask_classifier.h5')
img_path = os.path.join(base_dir, 'test.jpg')

print(f"Loading trained model from: {model_path}...")
if not os.path.exists(model_path):
    print(f"Error: Model file not found at {model_path}. Please run train.py first.")
    exit(1)

model = tf.keras.models.load_model(model_path)
class_names = ['Incorrect Mask', 'Mask', 'No Mask']

print(f"Loading test image: {img_path}...")
if not os.path.exists(img_path):
    print(f"Error: Test image not found at {img_path}. Please place a test.jpg in the directory.")
    exit(1)

img = cv2.imread(img_path)
if img is None:
    print(f"Error: Failed to read image {img_path}.")
    exit(1)

print("Detecting faces using RetinaFace...")
faces = get_faces(img_path)

if isinstance(faces, dict) and len(faces) > 0:
    print(f"Success: Found {len(faces)} face(s).")
    
    for key, face_info in faces.items():
        facial_area = face_info['facial_area']
        x1, y1, x2, y2 = facial_area
        
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
        
        if x2 <= x1 or y2 <= y1:
            print("Invalid bounding box detected.")
            continue
            
        print(f"Processing face at [{x1}, {y1}, {x2}, {y2}]...")
        
        face_img = img[y1:y2, x1:x2]
        face_resized = cv2.resize(face_img, (224, 224))
        face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
        face_input = np.expand_dims(face_rgb, axis=0)
        face_input = preprocess_input(face_input)
        
        pred = model.predict(face_input, verbose=0)[0]
        class_idx = np.argmax(pred)
        label = class_names[class_idx]
        conf = pred[class_idx]
        
        print(f"  -> Prediction: {label} (Confidence: {conf*100:.1f}%)")
        
        if label == 'Mask':
            color = (0, 255, 0)
        elif label == 'No Mask':
            color = (0, 0, 255)
        else:
            color = (0, 165, 255) # Orange for Incorrect Mask
        
        text = f"{label} {conf*100:.1f}%"
        
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, text, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
else:
    print("No faces detected in the image.")

output_path = os.path.join(base_dir, 'output.jpg')
print(f"Saving output to {output_path}...")
cv2.imwrite(output_path, img)

print("Displaying output window... (Press any key to close)")
cv2.imshow("Mask Detection - Results", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Done!")
