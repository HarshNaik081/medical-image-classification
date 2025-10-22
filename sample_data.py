# sample_data.py
# Generates synthetic 64x64 grayscale 'medical' images (normal vs abnormal)
from PIL import Image, ImageDraw, ImageFilter
import random, os
os.makedirs('data', exist_ok=True)

def gen_image(img_size=64, abnormal=False):
    img = Image.new('L', (img_size, img_size), color=0)
    draw = ImageDraw.Draw(img)
    for _ in range(random.randint(3,6)):
        x0 = random.randint(0, img_size//4)
        y0 = random.randint(0, img_size//4)
        x1 = random.randint(img_size//2, img_size-1)
        y1 = random.randint(img_size//2, img_size-1)
        draw.ellipse([x0,y0,x1,y1], fill=random.randint(80,160))
    if abnormal:
        sx = random.randint(img_size//4, 3*img_size//4)
        sy = random.randint(img_size//4, 3*img_size//4)
        draw.ellipse([sx-5, sy-5, sx+5, sy+5], fill=230)
    img = img.filter(ImageFilter.GaussianBlur(radius=1))
    return img

# generate 400 images (200 normal, 200 abnormal)
for i in range(400):
    abnormal = (i % 2 == 0)
    img = gen_image(64, abnormal)
    img.save(f"data/img_{i:03d}.png")
print("Generated 400 synthetic images in data/")
