import json
from typing import Callable

from pydantic import BaseModel
from sentry_sdk.integrations import threading
from src.dataClasses.PredictionTypes import PredictionMessage, PersonEvaluationResult, IdentificationResult, \
    PersonProgress, VerificationResult
from src.services.ModelProcessManager import ModelProcessManager
from src.api.schemas import PersonRequest, PersonEvaluationResponse, IdentificationResultResponse, \
    PersonProgressResponse, VerificationResultResponse
from src.dependencies import controller
from fastapi import  HTTPException, APIRouter
from fastapi.responses import StreamingResponse
import traceback


router = APIRouter(
    prefix="/camera",
    tags=["camera"],
)




# --------------------------------   camera image / status --------------------------------

@router.get("/stream")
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


@router.get("/status")
def camera_status():
    try:
        status = controller.get_camera_status()
        if not status["active"]:
            return {"active": False, "error": "Server failed to access the camera. \n Image recording unavailable."}
        else:
            return {"active": True, "error": None}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=404, detail="Server failed to access the camera.")
        print(e)

# -------------------------------------- recording -------------------------------------------



@router.post("/startRecordingPred")
async def start_recording(request: PersonRequest):
    await controller.start_recording_pred(request.person)

@router.post("/startRecordingPos")
async def start_recording(request: PersonRequest):
    await controller.start_recording_pos(request.person)

@router.post("/startRecordingAnc")
async def start_recording(request: PersonRequest):
    await controller.start_recording_anc(request.person)

@router.post("/stopRecording")
async def stop_recording():
    await controller.stop_recording()


@router.get("/recordingstatusStream")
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



@router.get("/recordingstatus")
async def camera_recording_status():
    print(controller.recording_status())

    return controller.recording_status()


#------------------------    verification / identification -------------------------------------
prediction_manager = ModelProcessManager()

@router.post("/verify")
async def run_verify(request: PersonRequest):
    try:
        verify_lambda:Callable[[threading.Event],None] = lambda event:controller.do_verify(request.person, event)
        await prediction_manager.start(verify_lambda)
        running = await prediction_manager.is_running()

        return {
            "success": running
        }

    except Exception as error:
        print(error)
        raise HTTPException(
            status_code=409,
            detail=str(error),
        )

@router.post("/identify")
async def run_identify():
    try:
        await prediction_manager.start(controller.do_identify)
        running = await prediction_manager.is_running()
        return {
            "success": running
        }
    except Exception as error:
        print(error)
        raise HTTPException(
            status_code=409,
            detail=str(error),
        )

async def prediction_gen():
    async for message in prediction_manager.messages():
        response = to_api_response(message)

        yield f"data: {response.model_dump_json()}\n\n"
    yield f"data: done"


@router.get("/verify/messages")
def run_identify():

    return StreamingResponse(
        prediction_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

@router.get("/identify/messages")
def run_identify():

    return StreamingResponse(
        prediction_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def to_api_response(
    message: PredictionMessage,
) -> BaseModel:


    # In pythons match case construct "match message: case PersonEvaluationResult()"  checks if message is of type PersonEvaluationResult. It does not create a new object. That is actually pretty neet.
    match message:
        case PersonEvaluationResult():
            return PersonEvaluationResponse(
                person=message.person,
                matches=message.matches,
                match_ratio=message.match_ratio,
                mean_similarity=message.mean_similarity,
                max_similarity=message.max_similarity,
            )

        case PersonProgress():
            return PersonProgressResponse(
                person=message.person,
                total=message.total,
                analysed=message.analyzed,
            )

        case IdentificationResult():
            return IdentificationResultResponse(
                person=message.person if message.person else "No match found",
            )

        case VerificationResult():
            return VerificationResultResponse(
                isThatPerson=message.isThatPerson, )

        case _:
            raise TypeError(
                f"Unsupported prediction message: {type(message)}"
            )