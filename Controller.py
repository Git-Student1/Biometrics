from Camera import Camera
from FaceRecognitionModel import FaceRecognitionModel
from Biometrics import FaceRecognision

class Controller:
    def __init__(self):
        self.camera = Camera()
        self.model = FaceRecognitionModel()


    def get_models(self):
        return self.model.get_models()

    def get_camera_status(self):
        return self.camera.get_camera_status()

    def load_model(self, model:str):
        return self.model.load_model(model)

    def camera_stream(self):
        return self.camera.camera_stream()

    def execute_camera_key(self, key:str):
        self.camera.execute_camera_key(key)


    def prepare_for_verification_identification(self):
        options = {
            "i": lambda frame: FaceRecognision().identify(self.model, detection_threshold=0.5, identification_threshold=0.5, input_img_name="input_image.jpg"),
            "v": lambda frame: FaceRecognision().verify(self.model, detection_threshold=0.5, verification_threshold=0.5, input_img_name="input_image.jpg")
        }
        self.camera.camera_user_interaction(
            "Verification/Identification",
            options,
            key_hints="i: identify, v:verify"
        )