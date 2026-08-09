import json
from collections.abc import Callable
import asyncio
from api.schemas import PersonRequest
from dependencies import controller
from fastapi import  HTTPException, APIRouter
from fastapi.responses import StreamingResponse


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

# --------------------------------------  pos/anc recording -------------------------------------------





@router.post("/addTrainingPerson")
def add_training_person(request: PersonRequest):
    controller.add_training_person(request.person)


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


@router.get("/numberPositives/{person}")
async def count_images_pos(person: str):
     return number_images(lambda:  controller.number_images_person_pos(person))

@router.get("/numberAnchors/{person}")
async def count_images_anc(person: str):
    return  number_images(lambda: controller.number_images_person_anc(person))


@router.get("/numberPredictionImgs/{person}")
async def count_images_anc(person: str):
    return  number_images(lambda: controller.number_images_person_prediction(person))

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

@router.post("/addVerIdentPerson")
def add_ver_ident_person(request: PersonRequest):
    controller.add_ver_ident_person(request.person)


