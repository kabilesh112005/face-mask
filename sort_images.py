import os
import cv2
import xml.etree.ElementTree as ET
import shutil

base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_dir = os.path.join(base_dir, "dataset")
images_dir = os.path.join(dataset_dir, "images")
annotations_dir = os.path.join(dataset_dir, "annotations")
mask_dir = os.path.join(dataset_dir, "mask")
no_mask_dir = os.path.join(dataset_dir, "no_mask")
incorrect_mask_dir = os.path.join(dataset_dir, "incorrect_mask")

# Clear existing folders to start fresh
if os.path.exists(mask_dir): shutil.rmtree(mask_dir)
if os.path.exists(no_mask_dir): shutil.rmtree(no_mask_dir)
if os.path.exists(incorrect_mask_dir): shutil.rmtree(incorrect_mask_dir)
os.makedirs(mask_dir, exist_ok=True)
os.makedirs(no_mask_dir, exist_ok=True)
os.makedirs(incorrect_mask_dir, exist_ok=True)

mask_count = 0
no_mask_count = 0
incorrect_mask_count = 0

if not os.path.exists(annotations_dir):
    print(f"Error: Annotations directory not found at {annotations_dir}")
else:
    print("Extracting cropped faces from images using annotations...")
    for filename in os.listdir(annotations_dir):
        if not filename.endswith('.xml'): continue
            
        xml_path = os.path.join(annotations_dir, filename)
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        image_filename = filename.replace('.xml', '.png')
        src_image_path = os.path.join(images_dir, image_filename)
        
        if not os.path.exists(src_image_path): continue
            
        img = cv2.imread(src_image_path)
        if img is None: continue
        
        for i, obj in enumerate(root.findall('object')):
            name_node = obj.find('name')
            if name_node is None: continue
            name = name_node.text
            
            bndbox = obj.find('bndbox')
            if bndbox is not None:
                xmin = int(bndbox.find('xmin').text)
                ymin = int(bndbox.find('ymin').text)
                xmax = int(bndbox.find('xmax').text)
                ymax = int(bndbox.find('ymax').text)
                
                # Ensure within bounds
                xmin, ymin = max(0, xmin), max(0, ymin)
                xmax, ymax = min(img.shape[1], xmax), min(img.shape[0], ymax)
                
                if xmax <= xmin or ymax <= ymin: continue
                
                face_crop = img[ymin:ymax, xmin:xmax]
                
                # Save crop
                crop_name = f"{filename.replace('.xml', '')}_face_{i}.png"
                if name == 'with_mask':
                    cv2.imwrite(os.path.join(mask_dir, crop_name), face_crop)
                    mask_count += 1
                elif name == 'without_mask':
                    cv2.imwrite(os.path.join(no_mask_dir, crop_name), face_crop)
                    no_mask_count += 1
                elif name == 'mask_weared_incorrect':
                    cv2.imwrite(os.path.join(incorrect_mask_dir, crop_name), face_crop)
                    incorrect_mask_count += 1

print(f"Saved {mask_count} mask faces.")
print(f"Saved {no_mask_count} no_mask faces.")
print(f"Saved {incorrect_mask_count} incorrect_mask faces.")
print("Image sorting completed!")
