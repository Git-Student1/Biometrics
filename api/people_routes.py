
from dependencies import controller
from fastapi import APIRouter


from TrainingManager import TrainingManager
training_manager = TrainingManager(controller)


router = APIRouter(
    prefix="/people",
    tags=["people"],
)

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
