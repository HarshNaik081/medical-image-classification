# infer.py
# Usage: python infer.py path/to/image.png
import sys, numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

model = load_model("model.h5")

def infer(path):
    img = Image.open(path).convert('L').resize((64,64))
    arr = np.array(img)/255.0
    arr = arr.reshape(1,64,64,1)
    pred = model.predict(arr)
    print("Probabilities:", pred[0])
    label = int(pred.argmax())
    print("Predicted label:", label, "(1=abnormal, 0=normal)")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python infer.py path/to/img.png")
    else:
        infer(sys.argv[1])
