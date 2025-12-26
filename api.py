from fastapi import FastAPI, File, UploadFile, HTTPException
import os
import io
from infer import classify_image
import numpy as np
from PIL import Image

app = FastAPI()


@app.post("/predict/googlebase")
async def predict_googlebase(file:UploadFile=File(...)):
    content = await file.read()
    img = Image.open(io.BytesIO(content))
    img.save('image.jpg')
    preds = classify_image('image.jpg','googlebase')
    return {'message':"model 1",'preds':preds}



@app.post("/predict/facebook")
async def predict_facebook(file:UploadFile=File(...)):
    content = await file.read()
    img = Image.open(io.BytesIO(content))
    img.save('image.jpg')
    preds = classify_image('image.jpg','facebook')
    return {'message':"model 2",'preds':preds}



@app.post("/predict/googlelarge")
async def predict_googlelarge(file:UploadFile=File(...)):
    content = await file.read()
    img = Image.open(io.BytesIO(content))
    img.save('image.jpg')
    preds = classify_image('image.jpg','googlelarge')
    return {'message':"model 3",'preds':preds}


