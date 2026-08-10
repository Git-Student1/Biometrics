import traceback
from threading import Event

from Camera import Camera
from FaceRecognitionModel import FaceRecognitionModel
from Biometrics import FaceRecognision
from FileManager import FileManager


class Controller:
    def __init__(self):
        self.camera = Camera()
        try:
            self.camera.prepare_cam("Cam")
        except Exception as e:
            print("\033[31m" + str(e) + "\033[0m")
            traceback.print_exc()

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
        result, details =  self.model.identify( detection_threshold=0.5, identification_threshold=0.5,
                               input_img_name=image)
        return result, details


    def do_verify(self, person:str):
        image = "input_image.jpg"
        frame = self.camera.get_last_frame()
        self.b.write_captured_ver_ident_image(image, frame)

        # compiling path for persons comparison images
        self.b.verification_folder = self.b.person_path_ver_ident(person)

        result, details = self.model.verify( detection_threshold=0.5,  verification_threshold=0.5,
                               input_img_name=image)
        return result, details





    async def start_recording_pos(self, person:str):
        folder = FileManager.person_path_pos(person)
        print(f"start recording for {folder}")
        await self.camera.start_recording(folder)

    async def start_recording_anc(self, person: str):
        folder = FileManager.person_path_anc(person)
        print(f"start recording for {folder}")
        await self.camera.start_recording(folder)

    async def start_recording_pred(self, person:str):
        folder = FileManager.person_path_prediction(person)
        print(f"start recording for {folder}")
        await self.camera.start_recording(folder)



    async def stop_recording(self):
        await self.camera.stop_recording()

    def number_images_person_pos(self, person:str):
        return  FileManager.number_images_person_pos(person)

    def number_images_person_anc(self, person:str):
        return  FileManager.number_images_person_anc(person)

    def number_images_person_prediction(self, person:str):
        return FileManager.number_images_person_prediction(person)

    def recording_status(self):
        return self.camera.recording_status()

    def train_model_start(self, stop_event: Event):
        try:

            train_data, test_data = yield from (self.b.preprocess_training_data_with_status_updates(stop_event))

            yield "- training model -"
            for train_update_text in self.model.train_model(train_data, test_data, self.b.img_preproc_shape):
                if stop_event.is_set():
                    return
                yield train_update_text
        except Exception as e:
            traceback.print_exc()
            print(e)
        finally:
            print("Controller training exited")

    @staticmethod
    def add_training_person(person:str):
        FileManager.add_person_for_training(person)

    @staticmethod
    def add_ver_ident_person(person: str):
        FileManager.add_person_for_ver_ident(person)

    @staticmethod
    def people_for_training():
        return FileManager.existing_people_training()

    @staticmethod
    def people_for_prediction_qualifying():
        return FileManager.existing_people_prediction_qualifying()

    @staticmethod
    def people_for_prediction_all():
        return FileManager.existing_people_prediction_all()




