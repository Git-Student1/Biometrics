import json

from src.services.ModelProcessManager import ModelProcessManager
from src.api.schemas import PersonRequest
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
            return {"active": False, "error": "Server failed to access the camera."}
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
prediction_manager = ModelProcessManager(controller.do_identify)


@router.post("/verify")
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

@router.post("/identify")
async def run_identify():
    try:
        await prediction_manager.start()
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



@router.get("/identify/messages")
def run_identify():
    async def ident_gen():
        async for result in prediction_manager.messages():
            yield f"data: {json.dumps(result)}\n\n"
        yield f"data: done"

    return StreamingResponse(
        ident_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

