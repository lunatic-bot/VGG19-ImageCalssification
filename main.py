import numpy as np
from tensorflow.keras.applications.imagenet_utils import preprocess_input, decode_predictions
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn
import os
from fastapi.staticfiles import StaticFiles

app = FastAPI()
# Point FastAPI to your templates folder
# templates = Jinja2Templates(directory="templates")
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")


# Get the directory where this current script file resides
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")

# Ensure the uploads directory exists
os.makedirs(UPLOAD_DIR, exist_ok=True)

model_path = "vgg19.h5"

model = load_model(model_path)
print("Model loaded successfully")
# model._make_predict_function()

## Preprocessing function
def model_predict(image_path, model):
    # img = image.load(image_path, target_size=(224, 224))
    img = image.load_img(image_path, target_size=(224, 224))
    ## Preprocessing the image
    x = image.img_to_array(img)
    ## Scaling
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    preds = model.predict(x)
    return preds


# @app.get("/")
# def index():
#     return templates.TemplateResponse("index.html", {"request": None})

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Create the complete file path inside the uploads directory
    # os.path.basename ensures filenames like "folder/image.png" don't break your paths
    safe_filename = os.path.basename(file.filename)
    image_path = os.path.join(UPLOAD_DIR, safe_filename)
    
    ## Save the file safely into the uploads folder
    with open(image_path, "wb") as buffer:
        buffer.write(await file.read())
    ## predict
    preds = model_predict(image_path, model)
    pred_class = decode_predictions(preds, top=1) ## imagenet decode
    result = str(pred_class[0][0][1]) ## convert to string

    print("result in predict : ",result)
    return {"prediction": result}

if __name__ == '__main__':
    uvicorn.run(app, host='localhost', port=8000)