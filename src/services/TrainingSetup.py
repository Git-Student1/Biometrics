import sys
import threading
print(sys.executable)
from src.services.FileManager import FileManager

# Import dependencies

import os
import sys
import tarfile

from pathlib import Path



import tensorflow as tf

class TrainingSetup:
    def __init__(self, file_manager:type[FileManager]):
        self.file_manager = file_manager
        self.__skip_negative_collection = False


    @staticmethod
    def print_system_info():
        # Check correct dependency setup and if GPU is recognised
        print("TF:", tf.__version__)
        print("Built with CUDA:", tf.test.is_built_with_cuda())
        print("GPUs:", tf.config.list_physical_devices("GPU"))

        print(sys.executable)
        print(tf.test.is_built_with_cuda())
        print(tf.config.list_physical_devices())
        print(tf.config.list_physical_devices("GPU"))


        print("TF version:", tf.__version__)
        print("Physical GPUs:", tf.config.list_physical_devices("GPU"))
        print("Logical GPUs:", tf.config.list_logical_devices("GPU"))

    @staticmethod
    def print_training_device():
        with tf.device("/GPU:0"):
            a = tf.random.normal((8000, 8000))
            b = tf.random.normal((8000, 8000))
            c = tf.matmul(a, b)
        print("Result device:", c.device)


    @staticmethod
    def limit_gpu_usage():
        # Avoid OOM errors by setting GPU Memory Consumption Growth
        gpus = tf.config.experimental.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)


    def __create_image_folders(self):
        if not os.path.isdir(self.file_manager.POS_PATH):
            os.makedirs(self.file_manager.POS_PATH)
        if not os.path.isdir(self.file_manager.NEG_PATH):
            os.makedirs(self.file_manager.NEG_PATH)
        if not os.path.isdir(self.file_manager.ANC_PATH):
            os.makedirs(self.file_manager.ANC_PATH)
        if not os.path.isdir(self.file_manager.IMAGES_TO_CATEGORIZE_PATH):
            os.makedirs(self.file_manager.IMAGES_TO_CATEGORIZE_PATH)


    def __collect_negative_images(self, stop_event:threading.Event):

        # source: https://www.kaggle.com/datasets/atulanandjha/lfwpeople
        # tar file name: lfw-funneled.tgz
        # unpack negative Images
        # Uncompress Tar GZ Labelled Faces in the Wild Dataset

        folder_name = self.file_manager.lfw_folder_name

        with tarfile.open(self.file_manager.lfw_tar_name, "r:gz") as tar:
            tar.extractall(folder_name)

        # Move negative Images to the following repository data/negative
        for directory in os.listdir(folder_name):
            if stop_event is not None and stop_event.is_set():
                return

            sub_directory = os.path.join(folder_name, directory)

            if not os.path.isdir(sub_directory):
                continue

            for file in os.listdir(sub_directory):
                EX_PATH = os.path.join(folder_name, directory, file)
                NEW_PATH = os.path.join(self.file_manager.NEG_PATH, file)
                file_path = Path(NEW_PATH)
                if not file_path.exists():
                    os.replace(EX_PATH, NEW_PATH)


    def __existing_people_training(self):
        return self.file_manager.existing_people_training()


    def __person_path_pos(self, person):
        return self.file_manager.person_path_pos(person)

    def __person_path_anc(self, person):
        return self.file_manager.person_path_anc(person)

    def __contains_previously_taken_images(self):
        people = self.__existing_people_training()
        for person in people:
            pos_path = self.__person_path_pos(person)
            anc_path = self.__person_path_anc(person)
            if pos_path.is_dir() and anc_path.is_dir() and list(pos_path.glob("*.jpg")) and list(anc_path.glob("*.jpg")):
                return True
        return False

    @staticmethod
    def print_error(message: str) -> None:
        print(f"\033[91m{message}\033[0m")


    def __checking_for_pos_anc_images(self):
        has_pre_taken_images = self.__contains_previously_taken_images()
        if has_pre_taken_images:
            print("Taking existing images")
        else:
            err_text = "No positive images for training found."
            self.print_error(err_text)
            raise RuntimeError(err_text)

    def setup(self, stop_event:threading.Event):
        yield "- setup -"
        # 1.2 Prevent GPU overexertion
        self.limit_gpu_usage()

        # 1.3 Manually check dependencies and devices
        # self.print_training_device()
        # self.print_system_info()

        # ## 1.4 Create Folder Structure
        self.__create_image_folders()

        # # 2. Data
        # # 2.1 Check anchor and positive image samples
        yield "- checking positive images -"
        self.__checking_for_pos_anc_images()

        # # 2.2 Collect negative image samples
        yield"- collecting negative images -"
        self.__collect_negative_images(stop_event=stop_event)
        print("finished collecting negative images")

