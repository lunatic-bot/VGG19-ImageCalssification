import numpy as np
from tensorflow.keras.applications.imagenet_utils import preprocess_input, decode_predictions
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn

app = FastAPI()
# Point FastAPI to your templates folder
templates = Jinja2Templates(directory="templates")

model_path = "vgg19.h5"

model = load_model(model_path)
print("Model loaded successfully")
model._make_predict_function()

## Preprocessing function
def model_predict(image_path, model):
    img = image.load(image_path, target_size=(224, 224))
    ## Preprocessing the image
    x = image.img_to_array(img)
    ## Scaling
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    preds = model.predict(x)
    return preds


@app.get("/")
def index():
    return templates.TemplateResponse("index.html", {"request": None})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_path = file.filename
    preds = model_predict(image_path, model)
    pred_class = decode_predictions(preds, top=1)
    result = str(pred_class[0][0][1])
    return {"prediction": result}

if __name__ == '__main__':
    uvicorn.run(app, host='localhost', port=8000)