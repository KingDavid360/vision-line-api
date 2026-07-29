from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import uvicorn
import shutil
import os

app = FastAPI()
model = YOLO("model/best.pt")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Step 1 - Save uploaded image temporarily
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Step 2 - Run YOLO model on the image
    results = model(temp_path)

    # Step 3 - Extract predictions
    predictions = []
    for result in results:
        for box in result.boxes:
            predictions.append({
                "class": "crack",
                "confidence": float(box.conf[0]),
                "bbox": box.xyxy[0].tolist()
            })

    # Step 4 - Delete temp image
    os.remove(temp_path)

    # Step 5 - Return JSON
    return {"predictions": predictions}








if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)