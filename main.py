from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import io
import cv2
import base64
from PIL import Image
from helper import body_clasification
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from dotenv import load_dotenv
from groq import Groq
from breed_classifier import BreedClassifier

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

app = FastAPI()

breed_classifier = BreedClassifier()


# 🔥 Enable CORS so frontend (5173) can talk to backend (8000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:5173"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)





@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read and save uploaded file
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_path = "temp.jpg"
    img.save(img_path)

    # Run classification (already returns JSON-safe types)
    try:
        metrics, scores, predict_img = body_clasification(img_path)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    # Convert predict_img to bytes
    if isinstance(predict_img, Image.Image):
        img_bytes = io.BytesIO()
        predict_img.save(img_bytes, format="JPEG")
        img_bytes = img_bytes.getvalue()
    elif isinstance(predict_img, (bytes, bytearray)):
        img_bytes = predict_img
    else:  # assume OpenCV (numpy array)
        _, buffer = cv2.imencode(".jpg", predict_img)
        img_bytes = buffer.tobytes()

    # Encode image as base64 for JSON
    img_base64 = base64.b64encode(img_bytes).decode("utf-8")

    # Run mock machine learning breed classification
    try:
        breed_info = breed_classifier.infer(img_path)
    except Exception as e:
        breed_info = None

    # Build response
    content = {
        "metrics": metrics,   # pure dict with float/int
        "scores": scores,     # pure dict with int
        "predict_img": img_base64,
        "breed_info": breed_info
    }

    return JSONResponse(content=content)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

class BreedRequest(BaseModel):
    breed: str

@app.post("/breed-info")
async def get_breed_info(req: BreedRequest):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return JSONResponse(status_code=500, content={"error": "Groq API key not found in .env."})
    try:
        groq_client = Groq(api_key=api_key)
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a knowledgeable AI about cattle breeds. Provide a short, concise summary (max 3-4 sentences in plain text) about the requested cow breed, focusing on its origin, primary use (dairy/beef), and key physical traits."
                },
                {
                    "role": "user",
                    "content": f"Tell me about the {req.breed} breed."
                }
            ],
            model="llama-3.3-70b-versatile",
        )
        info = chat_completion.choices[0].message.content
        return {"info": info}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})





"""
@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    # Save uploaded file temporarily
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_path = "temp.jpg"
    img.save(img_path)

    metrics, scores, predict_img = body_clasification(img_path)

    return {
        "metrics": metrics,
        "scores": scores
    }

"""



























