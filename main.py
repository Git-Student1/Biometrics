import uvicorn
from Controller import Controller
from exceptiongroup import catch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import StreamingResponse
import traceback
app = FastAPI()
controller = Controller()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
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
    return {"models": controller.get_models()}


class SelectModelRequest(BaseModel):
    model_name: str


@app.post("/selectModel")
def load_model(request: SelectModelRequest):
    try:
        controller.load_model(request.model_name)
        return {"success": True}
    except Exception as e:
        print(e)
        raise HTTPException(status_code=404, detail="Model not found..")


@app.get("/camera/stream")
def get_camera_stream():
    controller.camera.prepare_cam("Cam")
    status = controller.get_camera_status()

    if not status["active"]:
        print("No camera is active.")
        raise HTTPException(
            status_code=409,
            detail="No camera interaction is active",
        )

    return StreamingResponse(
        controller.camera_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store",
        },
    )


@app.get("/camera/status")
def get_camera_status():
    return controller.get_camera_status()


class CameraKeyRequest(BaseModel):
    key: str

class VerifyRequest(BaseModel):
    person: str

@app.post("/camera/verify")
def run_verify(request: VerifyRequest):
    try:
        result, details = controller.do_verify(request.person)
        return {
            "result": str(result),
            "details": str(details)
        }
    except Exception as error:
        print(error)
        raise HTTPException(
            status_code=409,
            detail=str(error),
        )


@app.post("/camera/identify")
def run_identify():
    try:
        result, details = controller.do_identify()
        return {
            "result": str(result),
            "details": str(details)
        }
    except Exception as error:
        traceback.print_exc()
        raise HTTPException(
            status_code=409,
            detail=str(error),
        )

@app.get("/peopleForVerification")
def get_people_for_verification():
    return ({
            "people": controller.get_people_for_verification()
        })

# to start: activate the venv
# then run: uvicorn main:app
