# -*- coding: utf-8 -*-
"""
Created on Tue Jun 23 10:35:30 2026

@author: ADMIN
"""

import os
import random
from PIL import Image, ImageEnhance

# -------------------------------
# INPUT / OUTPUT FOLDERS
# -------------------------------
input_folder = r"E:\AI Course\Week - 11 - Deep Learning\Document Quality Assessment System - Project\Dataset\havetocrop"
output_folder = r"E:\AI Course\Week - 11 - Deep Learning\Document Quality Assessment System - Project\Dataset\Clear"

# If you want augmented images in a separate folder, change output_folder path

# -------------------------------
# HOW MANY NEW IMAGES TO CREATE
# -------------------------------
num_augmented_per_image = 3   # 100 original -> about 300 new images

# -------------------------------
# CREATE OUTPUT FOLDER IF NEEDED
# -------------------------------
os.makedirs(output_folder, exist_ok=True)

# -------------------------------
# AUGMENTATION FUNCTION FOR CLEAR IMAGES
# -------------------------------
def augment_clear_image(img):
    # 1. Small rotation only
    angle = random.uniform(-8, 8)
    img = img.rotate(angle, expand=True, fillcolor=(255, 255, 255))

    # 2. Slight brightness change
    brightness_factor = random.uniform(0.9, 1.1)
    img = ImageEnhance.Brightness(img).enhance(brightness_factor)

    # 3. Slight contrast change
    contrast_factor = random.uniform(0.9, 1.1)
    img = ImageEnhance.Contrast(img).enhance(contrast_factor)

    # 4. Optional horizontal flip (documents usually don't need this, so keep low chance)
    if random.random() < 0.2:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    return img

# -------------------------------
# LOOP THROUGH ALL CLEAR IMAGES
# -------------------------------
image_files = [f for f in os.listdir(input_folder)
               if f.lower().endswith((".jpg", ".jpeg", ".png"))]

count = 0

for image_name in image_files:
    image_path = os.path.join(input_folder, image_name)

    try:
        img = Image.open(image_path).convert("RGB")

        # generate multiple augmented versions
        for i in range(num_augmented_per_image):
            aug_img = augment_clear_image(img)

            base_name, ext = os.path.splitext(image_name)
            new_name = f"{base_name}_aug_{i+1}{ext}"
            save_path = os.path.join(output_folder, new_name)

            aug_img.save(save_path)
            count += 1

    except Exception as e:
        print(f"Error processing {image_name}: {e}")

print(f"Augmentation completed. {count} new clear images created.")