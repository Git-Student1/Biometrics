from Camera import Camera
from FaceRecognitionModel import FaceRecognitionModel
from Biometrics import FaceRecognision
from Predictions import Predictions


class Controller:
    def __init__(self):
        self.camera = Camera()
        self.model = FaceRecognitionModel()
        self.b = FaceRecognision()
        self.b.limit_gpu_usage()
        self.b.print_system_info()
        self.b.print_training_device()


    def get_models(self):
        return self.model.get_models()

    def get_camera_status(self):
        return self.camera.get_camera_status()

    def load_model(self, model:str):
        return self.model.load_model(model)

    def camera_stream(self):
        return self.camera.camera_stream()

    def execute_camera_key(self, key:str):
        return self.camera.execute_camera_key(key)

    def do_identify(self):
        image = "input_image.jpg"
        frame = self.camera.get_last_frame()
        self.b.write_captured_ver_ident_image(image, frame)
        result, details =  self.b.identify(self.model.get_model(), detection_threshold=0.5, identification_threshold=0.5,
                               input_img_name=image)
        return result, details


    def do_verify(self, person:str):
        image = "input_image.jpg"
        frame = self.camera.get_last_frame()
        self.b.write_captured_ver_ident_image(image, frame)

        # compiling path for persons comparison images
        self.b.verification_folder = self.b.person_path_ver_ident(person)

        result, details = self.b.verify(self.model.get_model(), detection_threshold=0.5,  verification_threshold=0.5,
                               input_img_name=image)
        return result, details


    def get_people_for_verification(self):
        return self.b.get_existing_people( for_training=False )

