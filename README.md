# Product Image Classification

## Overview
This project implements a **product image classification system** that classifies images of food products into multiple categories. It uses **pretrained Vision Transformers (ViT)** and other image classification models from Hugging Face Transformers library. The system supports training on a custom dataset and inference using trained models.

---

## Features
- Load and preprocess custom food image dataset.
- Train deep learning models (ViT and ResNet variants) for multi-class classification.
- Save trained models and processors for inference.
- Deploy models via **FastAPI** for serving predictions.
- Support multiple models for experimentation and comparison.

---

## Dataset
- Dataset contains images of different food products.
- Split into **training (80%)** and **test (20%)** sets.
- Images are preprocessed using resizing, normalization, and augmentation.

---

## Requirements
Python 3.8+ with the following libraries:
- torch
- torchvision
- transformers
- datasets
- evaluate
- numpy
- fastapi
- uvicorn
- Pillow

All dependencies can be installed via `pip` using a `requirements.txt` file.

---

## Training
- Models are trained using Hugging Face `Trainer` class.
- Training metrics such as **loss** and **accuracy** are tracked.
- Trained models are saved locally for later use in inference.

---

## Inference
- Pretrained and fine-tuned models can classify new product images.
- Multiple models are supported:
  - `googlebase` (ViT base)
  - `facebook` (ResNet variant)
  - `googlelarge` (Larger ViT model)
- Predictions return **class labels** for input images.

---

## FastAPI Deployment
- The project includes a **FastAPI** application for serving the trained models.
- API endpoints accept image uploads and return predictions.
- Endpoints:
  - `/predict/googlebase`
  - `/predict/facebook`
  - `/predict/googlelarge`

---

## Project Structure
product_classification/
│
├─ datasets/ # Raw and processed datasets
├─ my_model_0/ # Trained model 1
├─ my_model_1/ # Trained model 2
├─ my_model_2/ # Trained model 3
├─ infer.py # Inference functions
├─ train.py # Training scripts
├─ main.py # FastAPI app



---

## Usage
1. Train the model using the `train.py` script.
2. Run FastAPI using:
```bash
uvicorn main:app --host 0.0.0.0 --port 9000 --reload
