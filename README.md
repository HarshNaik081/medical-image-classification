# Medical Image Classification (Synthetic)

This project demonstrates a small CNN to classify synthetic medical-style grayscale images.

Quickstart:
1. Create venv & install:
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt

2. Generate data:
   python sample_data.py

3. Train:
   python train_model.py

4. Inference:
   python infer.py path/to/image.png

Files:
- sample_data.py : generate synthetic images
- train_model.py : trains and saves model.h5
- infer.py : run single-image inference
