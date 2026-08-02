from FaceRecognitionModel import FaceRecognitionModel
import uvicorn
from exceptiongroup import catch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
app = FastAPI()
model = FaceRecognitionModel()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.get("/models")
def read_models():
    return {"models": FaceRecognitionModel.get_models()}


class SelectModelRequest(BaseModel):
    model_name: str


@app.post("/selectModel")
def load_model(request:SelectModelRequest):
    try:
        model.load_model(request.model_name)
        return {"success": True}
    except Exception as e:
        print(e)
        raise HTTPException(status_code=404, detail="Model not found..")

# to start: activate the venv
# then run: uvicorn main:app