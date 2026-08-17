import asyncio
from collections.abc import Callable
from src.api.schemas import PersonRequest
from src.dependencies import controller
from fastapi import APIRouter
from fastapi.responses import StreamingResponse


from src.services.ModelProcessManager import ModelProcessManager
training_manager = ModelProcessManager(controller)


router = APIRouter(
    prefix="/people",
    tags=["people"],
)


# ------------------------- people names ------------------------

@router.get("/training")
def get_people_for_verification():
    return ({
            "people": controller.people_for_training()
        })

@router.get("/prediction/qualifying")
def get_people_for_verification():
    return ({
            "people": controller.people_for_prediction_qualifying()
        })

@router.get("/prediction/all")
def get_people_for_verification():
    return ({
            "people": controller.people_for_prediction_all()
        })


# -------------------- adding people ------------------------

@router.post("/addTrainingPerson")
def add_training_person(request: PersonRequest):
    controller.add_training_person(request.person)


@router.post("/addVerIdentPerson")
def add_ver_ident_person(request: PersonRequest):
    controller.add_ver_ident_person(request.person)


#--------------------- number images streams ------------------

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