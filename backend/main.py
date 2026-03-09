# backend/main.py
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from backend.services.predictor import predict_cancer
import shutil
import os
import uuid

app = FastAPI(title="Medical AI Cancer Detection API")

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app.mount("/outputs", StaticFiles(directory="backend/outputs"), name="outputs")
from fastapi.responses import FileResponse

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite default
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    ext = image.filename.split(".")[-1]
    filename = f"{uuid.uuid4()}.{ext}"
    file_path = os.path.join(UPLOAD_DIR, filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    # 🔥 ALL logic lives inside predictor
    result = predict_cancer(file_path)

    return result

@app.get("/download/gradcam/{filename}")
def download_gradcam(filename: str):
    file_path = os.path.join("backend", "outputs", filename)

    if not os.path.exists(file_path):
        return {"error": "File not found"}

    return FileResponse(
        path=file_path,
        media_type="image/png",
        filename=filename,
        headers={
            "Content-Disposition": f"attachment; filename={filename}"
        }
    )


@app.get("/")
def health():
    return {"status": "API is running"}
