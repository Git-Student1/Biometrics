
import json
from src.dependencies import controller
from fastapi import HTTPException, APIRouter
from pydantic import BaseModel
from fastapi.responses import StreamingResponse



from src.services.ModelProcessManager import ModelProcessManager, ProcessAlreadyRunning

training_manager = ModelProcessManager()


router = APIRouter(
    prefix="/model",
    tags=["model"],
)

@router.get("/models")
def read_models():
    return {"models": controller.get_models()}


class SelectModelRequest(BaseModel):
    model_name: str 


@router.post("/selectModel")
def load_model(request: SelectModelRequest):
    try:
        controller.load_model(request.model_name)
        return {"success": True}
    except Exception as e:
        print(e)
        raise HTTPException(status_code=404, detail="Model not found..")


@router.post("/training/start", status_code=202)
async def start_training():
    try:
        await training_manager.start(controller.train_model_start)
    except ProcessAlreadyRunning:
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

@router.get("/training/status")
async def training_status():
    running = await training_manager.is_running()
    aborting = await training_manager.is_aborting()

    return {
        "isTraining": running,
        "isAborting": aborting,
    }

@router.post("/training/stop")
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
@router.get("/training/messages")
async def training_events():

    async def stream():
        async for message in training_manager.messages():
            print("stream", message)
            yield f"data: {json.dumps(message)}\n\n"
        yield "data: done\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )