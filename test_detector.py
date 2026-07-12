import torch
import io
from PIL import Image
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from api.predict import detect_human

# Create a random RGB image
img = Image.new('RGB', (224, 224), color = 'red')
img_byte_arr = io.BytesIO()
img.save(img_byte_arr, format='JPEG')
img_byte_arr = img_byte_arr.getvalue()

print("Testing detect_human...")
result = detect_human(img_byte_arr)
print("Detection result:", result)
