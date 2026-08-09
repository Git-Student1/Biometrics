import asyncio
import json
from typing import Callable

import uvicorn
from Controller import Controller
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import StreamingResponse
import traceback

from TrainingManager import TrainingManager, TrainingAlreadyRunning, _STREAM_END

app = FastAPI()
controller = Controller()
training_lock = asyncio.Lock()
training_manager = TrainingManager(controller)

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

class CameraKeyRequest(BaseModel):
    key: str

class PersonRequest(BaseModel):
    person: str


# ------------------------- model --------------------------------------------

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


@app.post("/model/training/start", status_code=202)
async def start_training():
    try:
        await training_manager.start()
    except TrainingAlreadyRunning:
        if await training_manager.stop_is_scheduled():
            raise HTTPException(
                status_code=409,
                detail="Model training is still terminating",
            )

        raise HTTPException(
            status_code=409,
            detail="Model training is already/still running",
        )

    return {
        "success": True
    }

@app.get("/model/training/status")
async def training_status():
    running = await training_manager.is_running()

    return {
        "running": running,
        "available": not running,
    }

@app.post("/model/training/stop")
async def stop_training():
    was_running = await training_manager.stop()
    if not was_running:
        return {
            "success": False,
            "details":"Model training is not running"
        }
    return {
        "success": True,
    }
@app.get("/model/training/messages")
async def training_events():

    async def stream():
        async for message in training_manager.messages():
            yield f"data: {json.dumps(message)}\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

# --------------------------------   camera image / status --------------------------------

@app.get("/camera/stream")
def get_camera_stream():
    try:
        status = controller.get_camera_status()

        if not status["active"]:
            print("No camera is active.")
            raise HTTPException(
                status_code=409,
                detail="Server failed to access the camera.",
            )

        return StreamingResponse(
            controller.camera_stream(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={
                "Cache-Control": "no-store",
            },
        )
    except Exception as e:
        print(e)



@app.get("/camera/status")
def camera_status():
    try:
        status = controller.get_camera_status()
        if not status["active"]:
            return {"active": False, "error": "Server failed to access the camera."}
        else:
            return {"active": True, "error": None}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=404, detail="Server failed to access the camera.")
        print(e)

# --------------------------------------  pos/anc recording -------------------------------------------





@app.post("/camera/addTrainingPerson")
def add_training_person(request: PersonRequest):
    controller.add_training_person(request.person)


@app.post("/camera/startRecordingPred")
async def start_recording(request: PersonRequest):
    await controller.start_recording_pred(request.person)

@app.post("/camera/startRecordingPos")
async def start_recording(request: PersonRequest):
    await controller.start_recording_pos(request.person)

@app.post("/camera/startRecordingAnc")
async def start_recording(request: PersonRequest):
    await controller.start_recording_anc(request.person)

@app.post("/camera/stopRecording")
async def stop_recording():
    await controller.stop_recording()

def number_images(func:Callable[[], int]) -> StreamingResponse:
    async def number_images_generator():
        last_value: int | None = None
        while True:
            current_value = func()
            if current_value != last_value:
                last_value = current_value
                yield f"data: {func()}\n\n"
            await asyncio.sleep(0.1)

    return StreamingResponse(
        number_images_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.get("/camera/numberPositives/{person}")
async def count_images_pos(person: str):
     return number_images(lambda:  controller.number_images_person_pos(person))

@app.get("/camera/numberAnchors/{person}")
async def count_images_anc(person: str):
    return  number_images(lambda: controller.number_images_person_anc(person))


@app.get("/camera/numberPredictionImgs/{person}")
async def count_images_anc(person: str):
    return  number_images(lambda: controller.number_images_person_prediction(person))

@app.get("/camera/recordingstatusStream")
async def camera_status_stream():
    async def status():
        while True:
            yield f"data: {json.dumps(controller.get_camera_status())}\n\n"

    return StreamingResponse(
        status(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )



@app.get("/camera/recordingstatus")
async def camera_recording_status():
    print(controller.recording_status())

    return controller.recording_status()

@app.get("/people/training")
def get_people_for_verification():
    return ({
            "people": controller.people_for_training()
        })


#------------------------    verification / identification -------------------------------------


@app.post("/camera/verify")
def run_verify(request: PersonRequest):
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

@app.get("/people/prediction/qualifying")
def get_people_for_verification():
    return ({
            "people": controller.people_for_prediction_qualifying()
        })

@app.get("/people/prediction/all")
def get_people_for_verification():
    return ({
            "people": controller.people_for_prediction_all()
        })

@app.post("/camera/addVerIdentPerson")
def add_ver_ident_person(request: PersonRequest):
    controller.add_ver_ident_person(request.person)





# to start: activate the venv
# then run: uvicorn main:app
