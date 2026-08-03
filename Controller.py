from Camera import Camera
from FaceRecognitionModel import FaceRecognitionModel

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
