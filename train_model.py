# train_model.py
# Train a small CNN on images in data/
import os, numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from PIL import Image
from sklearn.model_selection import train_test_split

def load_data(folder='data', img_size=64):
    files = sorted([f for f in os.listdir(folder) if f.endswith('.png')])
    X = []
    y = []
    for f in files:
        img = Image.open(os.path.join(folder, f)).convert('L').resize((img_size,img_size))
        arr = np.array(img)/255.0
        X.append(arr)
        # label: even index (img_000, img_002, ...) == abnormal (1), odd == normal (0)
        idx = int(f.split('_')[1].split('.')[0])
        label = 1 if idx % 2 == 0 else 0
        y.append(label)
    X = np.array(X).reshape(-1,img_size,img_size,1)
    y = np.array(y)
    return X, y

X, y = load_data()
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)

model = Sequential([
    Input((64,64,1)),
    Conv2D(16,3,activation='relu',padding='same'),
    MaxPooling2D(),
    Conv2D(32,3,activation='relu',padding='same'),
    MaxPooling2D(),
    Conv2D(64,3,activation='relu',padding='same'),
    MaxPooling2D(),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(2, activation='softmax')
])
model.compile(optimizer=Adam(1e-3), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Train for a few epochs (increase epochs if you have time)
model.fit(X_train, y_train, validation_data=(X_test,y_test), epochs=8, batch_size=32)

# Save model
model.save("model.h5")
print("Model saved to model.h5")
