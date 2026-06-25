# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 20:20:25 2026

@author: ADMIN
"""

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
import os

source_folder = "Not clear"
output_folder = "Not clear_Augmented"

os.makedirs(output_folder, exist_ok=True)

datagen = ImageDataGenerator(
rotation_range=15,
zoom_range=0.2,
width_shift_range=0.1,
height_shift_range=0.1,
brightness_range=[0.5, 1.2],
shear_range=0.1,
fill_mode='nearest'
)

for filename in os.listdir(source_folder):
    img_path = os.path.join(source_folder, filename)
    
    img = image.load_img(img_path)
    x = image.img_to_array(img)
    x = x.reshape((1,) + x.shape)
    
    count = 0
    
    for batch in datagen.flow(
            x,
            batch_size=1,
            save_to_dir=output_folder,
            save_prefix='aug',
            save_format='jpg'):
        
        count += 1 
        
        
        if count >= 10:
            break
        

print("Augmentation Completed")
