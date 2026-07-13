
# # 1. Dependencies

# # 1.1 Imports


import sys

from FaceRecognitionModel import FaceRecognitionModel

print(sys.executable)



# Import dependencies
import cv2
import os
import random
import numpy as np
from matplotlib import pyplot as plt
import sys
import tarfile
import uuid

from pathlib import Path
import shutil
import tkinter as tk


import tensorflow as tf
from customtkinter import filedialog


# #

class FaceRecognision:

    POS_PATH = os.path.join('data', 'positive')
    NEG_PATH = os.path.join('data', 'negative')
    ANC_PATH = os.path.join('data', 'anchor')

    POS_EXAMPLE_PATH = os.path.join('data', 'positive_example')
    ANC_EXAMPLE_PATH = os.path.join('data', 'anchor_example')

    IMAGES_TO_CATEGORIZE_PATH = os.path.join('data', 'to_categorize')

    lfw_tar_name = "lfw-funneled.tgz"
    lfw_folder_name = "lfw_funneled"



    img_postproc_width = 100
    img_postproc_height = 100
    img_preproc_shape = (img_postproc_height, img_postproc_width, 3)

    detection_threshold = 0.5
    verification_identification_threshold = 0.5



    def __init__(self):
        self.identification_folder = None
        self.verification_folder = None

    def print_system_info(self):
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

    def print_training_device(self):
        with tf.device("/GPU:0"):
            a = tf.random.normal((8000, 8000))
            b = tf.random.normal((8000, 8000))
            c = tf.matmul(a, b)
        print("Result device:", c.device)


    def limit_gpu_usage(self):
        # Avoid OOM errors by setting GPU Memory Consumption Growth
        gpus = tf.config.experimental.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)


    def create_image_folders(self):
        if not os.path.isdir(self.POS_PATH):
            os.makedirs(not os.path.isdir(self.POS_PATH))
        if not os.path.isdir(self.NEG_PATH):
            os.makedirs(self.NEG_PATH)
        if not os.path.isdir(self.ANC_PATH):
            os.makedirs(self.ANC_PATH)
        if not os.path.isdir(self.IMAGES_TO_CATEGORIZE_PATH):
            os.makedirs(self.IMAGES_TO_CATEGORIZE_PATH)


    def collect_negative_images(self):

        # source: https://www.kaggle.com/datasets/atulanandjha/lfwpeople
        # tar file name: lfw-funneled.tgz
        # unpack negative Images
        # Uncompress Tar GZ Labelled Faces in the Wild Dataset

        folder_name = self.lfw_folder_name

        with tarfile.open(self.lfw_tar_name, "r:gz") as tar:
            tar.extractall(folder_name)

        # Move negative Images to the following repository data/negative
        for directory in os.listdir(folder_name):
            sub_directory = os.path.join(folder_name, directory)

            if not os.path.isdir(sub_directory):
                continue

            for file in os.listdir(sub_directory):
                EX_PATH = os.path.join(folder_name, directory, file)
                NEW_PATH = os.path.join(self.NEG_PATH, file)
                file = Path(NEW_PATH)
                if not file.exists():
                    os.replace(EX_PATH, NEW_PATH)

    def findCap(self):
        for i in range(10):
            cap = cv2.VideoCapture(i, cv2.CAP_V4L2)
            print(i, cap.isOpened())
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                return cap
            cap.release()
        return None

    # Establish a connection to the webcam
    def takeImages(self, cap, person):
        if not cap.isOpened():
            raise RuntimeError("Camera is not opened")
        try:
            print("a:take anchor image, p:take positive image, q:end image collection")
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("Failed to read frame")
                    break
                # Cut down frame to 250x250px
                frame = frame[120:120 + 250, 200:200 + 250, :]
                key_val = cv2.waitKey(1) & 0XFF
                # Collect anchors
                if key_val == ord('a'):
                    # Create the unique file path
                    # UUID v1 is generated by using a combination the host computers MAC address and the current date and time. -> uuid1 is a good idea
                    imgname = os.path.join(self.person_path_anc(person), '{}.jpg'.format(uuid.uuid1()))
                    # Write out anchor image
                    cv2.imwrite(imgname, frame)

                # Collect positives
                if key_val == ord('p'):
                    # Create the unique file path
                    imgname = os.path.join(self.person_path_pos(person), '{}.jpg'.format(uuid.uuid1()))
                    # Write out positive image
                    cv2.imwrite(imgname, frame)
                # Show image back to screen
                cv2.imshow('Image Collection', frame)

                # For jupyternotebkoom this has to suffice as cv2 does not work with Jupyter Notebook that runs in Windows-WSL
                # rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # clear_output(wait=True)
                # display(Image.fromarray(rgb))

                # Breaking gracefully
                if key_val == ord('q'):
                    break

        finally:
            # Release the webcam
            cap.release()
            # Close the image show frame
            cv2.destroyAllWindows()

    def clear_folder_of_jpg(self, folder):
        # stopping accidential deletion of my example anc and pos images
        if "example" in folder:
            return

        for filename in os.listdir(folder):
            if filename.lower().endswith((".jpg", ".jpeg")):
                file_path = os.path.join(folder, filename)
                os.remove(file_path)
        print("Deleted all JPG/JPEG files in:", folder)

    def ask_clear_images(self):
        ask_choice = True
        while (ask_choice):
            choice = input("Chose a number-> 1: keep previous images, 2: clear previous images")
            match choice:
                case "1":
                    ask_choice = False
                case "2":
                    self.clear_folder_of_jpg(self.ANC_PATH)
                    self.clear_folder_of_jpg(self.POS_PATH)

    def get_existing_people_paths_pos(self):
        path = Path(f"{self.POS_PATH}")
        return  self.directories_in_path(path)

    def directories_in_path(self, path):
        return sorted([str(p) for p in path.iterdir() if p.is_dir()])

    def get_existing_people(self):
        return [p.split("/")[len(p.split("/")) - 1] for p in self.get_existing_people_paths_pos()]


    def chose_person(self):
        people = self.get_existing_people()
        person_list_string = "0: add new person\n"
        person_map = dict()
        for i, person in enumerate(people, start=1):
            person_list_string += f"{i}: {person}\n"
            person_map.update({i: person})
        person_index = input(person_list_string)
        if person_index == "0":
            return self.add_person()
        try:

            person_path = person_map.get(int(person_index))
            return person_path
        except:
            print("Invalid input.")
            return None


    def person_path_pos(self, person):
        return f"{self.POS_PATH}/{person}"

    def person_path_anc(self, person):
        return f"{self.ANC_PATH}/{person}"

    def add_person(self):
        name = input("Input the name or id of the person you want to add: ")
        pos_path = self.person_path_pos(name)
        anc_path = self.person_path_anc(name)

        pos_folder = Path(pos_path)
        if not pos_folder.exists():
            pos_folder.mkdir(parents=True)
        else:
            print("pos folder for person already exists")

        anc_folder = Path(anc_path)
        if not anc_folder.exists():
            anc_folder.mkdir(parents=True)
        else:
            print("anc folder for person already exists")

        return name



    def collect_pos_anchor_images(self):
        cap = self.findCap()
        camere_found = cap != None

        options = [("1", "Use example images"), ("2", "Browse explorer"), ("3", "Take new images")]

        if not camere_found:
            print("No camera found, proceeding with example images")
            options.pop()

        ask_choice = True
        while ask_choice:

            display_text = ', '.join([nr + ":" + text for nr, text in options])
            choice = input(display_text)
            match choice:
                case "1":
                    print("Loading example images")
                    self.POS_PATH = self.POS_EXAMPLE_PATH
                    self.ANC_PATH = self.ANC_EXAMPLE_PATH
                    ask_choice = False
                case "2":
                    print("select positive images folder")
                    self.POS_PATH = filedialog.askdirectory()
                    print("select anchor images folder")
                    self.ANC_PATH = filedialog.askdirectory()
                    if self.POS_PATH != () and self.ANC_PATH != ():
                        ask_choice = False
                        print(self.POS_PATH)
                case "3":
                    if camere_found:
                        #self.ask_clear_images()
                        person:str = None
                        while person is None:
                            person = self.chose_person()
                        self.takeImages(cap, person)
                        ask_choice = False


    def test_images(self, anchor, positive):
        dir_test = anchor.as_numpy_iterator()
        print(dir_test.next())

        # test if preprocessing works as intended
        img = self.preprocess_image(positive.as_numpy_iterator().next())
        print(img.numpy().max())
        plt.imshow(img)
        #plt.show()

    def preprocess_training_data(self):
        # ## 3.1 Get Image Directories
        negative = tf.data.Dataset.list_files(self.NEG_PATH + '/*.jpg')
        if input("training-> 1: take only 500 negatives"):
            negative = negative.take(500)
        print(len(negative))

        anchors_arr = []
        positive_pairs_arr = []
        for person in self.get_existing_people():
            anchor_dir = Path(self.person_path_anc(person))
            anchor_files = list(anchor_dir.glob("*.jpg"))
            positive_dir = Path(self.person_path_pos(person))
            positive_files = list(positive_dir.glob("*.jpg"))

            if not anchor_files or not positive_files:
                print(f"Skipping {person}: no anchor or positive images found.")
                continue

            anchor = tf.data.Dataset.list_files(self.person_path_anc(person) + '/*.jpg')
            positive = tf.data.Dataset.list_files(self.person_path_pos(person)+ '/*.jpg')
            #self.test_images()

            # ## 3.3 Create Labelled Dataset

            # (anchor, positive) => 1,1,1,1,1
            # (anchor, negative) => 0,0,0,0,0

            # Dataset zip docu: The number of elements in the resulting dataset is the **same as the size of the smallest dataset** in `datasets`.
            # -> smaller one (positives or anchors) need to be repeated for all of them to be in the resulting dataset
            print(f"{person}: Count of anchor, positive:")
            print(len(anchor), len(positive))
            # TODO zip together different categories/classes with the correct anchor and positive image
            # TODO zip together negatives with different classes
            anchor_rep = anchor.repeat().take(len(positive))
            positives = tf.data.Dataset.zip(
                (anchor_rep, positive, tf.data.Dataset.from_tensor_slices(tf.ones(len(anchor_rep)))))

            positive_pairs_arr.append(positives)
            anchors_arr.append(anchor)

        all_positive_pairs = positive_pairs_arr[0]
        for p in positive_pairs_arr[1:]:
            all_positive_pairs = all_positive_pairs.concatenate(p)

        all_anchors = anchors_arr[0]
        for p in anchors_arr[1:]:

            all_anchors = all_anchors.concatenate(p)
        anchor_rep = anchor.repeat().take(len(negative))
        all_negative_pairs = tf.data.Dataset.zip(
            (anchor_rep, negative, tf.data.Dataset.from_tensor_slices(tf.zeros(len(anchor_rep)))))
        labeled_image_pairs = all_positive_pairs.concatenate(all_negative_pairs)
        preprocessed_image_pairs = labeled_image_pairs.map(self.preprocess_twin)

        print("positives", len(all_positive_pairs))
        print("negatives", len(all_negative_pairs))


        return preprocessed_image_pairs


    def preprocess_image(self, file_path):

        # Read in image from file path
        byte_img = tf.io.read_file(file_path)
        # Load in the image
        img = tf.io.decode_jpeg(byte_img)

        # Preprocessing steps - resizing the image to be 100x100x3
        img = tf.image.resize(img, (self.img_postproc_height,self.img_postproc_width))
        # Scale image to be between 0 and 1
        img = img / 255.0

        return img

    def preprocess_twin(self, input_img, validation_img, label):
        return (self.preprocess_image(input_img), self.preprocess_image(validation_img), label)


    def build_training_and_test_partition(self, preprocessed_image_pairs):
        preprocessed_image_pairs = preprocessed_image_pairs.cache()
        # full-length shuffle super important!
        # why: shuffle only happens in that range and we have first pos, then neg images
        # not full length: incredibly uneven distribution of pos and neg images in train/test split
        # -> would strongly disrupt training
        preprocessed_image_pairs = preprocessed_image_pairs.shuffle(buffer_size=len(preprocessed_image_pairs))

        # Prefetch: We want that so that the **GPU** is **always under full load**. During forward-/backpropagation, we want CPU to process the next batch of data so that it is immediately ready for GPU without break.
        prefetch_size = 8
        # Batch: "The tf.data.Dataset.cache transformation can **cache a dataset, either in memory or on local storage**. This will **save some operations** (like file opening and data reading) from being executed during each epoch. The next epochs will reuse the data cached by the cache transformation." *(https://stackoverflow.com/questions/59228816/what-do-the-tensorflow-datasets-functions-cache-and-prefetch-do)*
        bach_size = 16

        train_percentage = .7
        test_percentage = 1 - train_percentage

        # Training partition
        train_data = preprocessed_image_pairs.take(round(len(preprocessed_image_pairs) * train_percentage))
        train_data = train_data.batch(bach_size)
        train_data = train_data.prefetch(prefetch_size)

        # Testing partition
        test_data = preprocessed_image_pairs.skip(round(len(preprocessed_image_pairs) * train_percentage))
        test_data = test_data.take(round(len(preprocessed_image_pairs) * test_percentage))
        test_data = test_data.batch(bach_size)
        test_data = test_data.prefetch(prefetch_size)

        return train_data, test_data

    def verify(self, model, detection_threshold, verification_threshold, input_img_name):
        # Build results array
        results = []
        input_img = self.preprocess_image(os.path.join('application_data', 'input_image', input_img_name))

        ver_path = os.path.join('application_data', 'verification_images')

        for image in tf.data.Dataset.list_files(ver_path+'/*.jpg'):
            validation_img = self.preprocess_image(image)

            # Make Predictions
            result = model.predict(list(np.expand_dims([input_img, validation_img], axis=1)))
            results.append(result)

        # Detection Threshold: Metric above which a prediciton is considered positive
        detection = np.sum(np.array(results) > detection_threshold)

        # Verification Threshold: Proportion of positive predictions / total positive samples
        verification = detection / len(os.listdir(os.path.join('application_data', 'verification_images')))
        verified = verification > verification_threshold

        return results, verified

    def identify(self,
    model,
    detection_threshold: float,
    identification_threshold: float,
    input_img_name: str,
):

        identification_path = Path(self.identification_folder)
        if not identification_path.is_dir():
            raise FileNotFoundError(f"Lookup directory not found: {identification_path}")

        # path image for identification
        input_path = Path(
            "application_data",
            "input_image",
            input_img_name,
        )
        if not input_path.is_file():
            raise FileNotFoundError(f"Input image not found: {input_path}")
        input_img = self.preprocess_image(str(input_path))
        class_scores = {}
        valid_extensions = {".jpg", ".jpeg", ".png"}
        # Each directory in lookup_path represents one person/class.
        class_directories = sorted(
            directory
            for directory in identification_path.iterdir()
            if directory.is_dir()
        )
        if not class_directories:
            raise ValueError(f"No class directories found in: {identification_path}")

        for class_directory in class_directories:
            ident_image_paths = sorted(
                image_path
                for image_path in class_directory.iterdir()
                if image_path.is_file()
                and image_path.suffix.lower() in valid_extensions
            )

            # Ignore empty class directories.
            if not ident_image_paths:
                continue

            predictions = []

            for ident_image_path in ident_image_paths:
                ident_img = self.preprocess_image(str(ident_image_path))
                # Add a batch dimension to both images.
                prediction = model.predict(list(np.expand_dims([input_img, ident_img], axis=1)))
                # Convert outputs such as [[0.92]] to a Python float.
                similarity = float(np.asarray(prediction).squeeze())
                predictions.append(similarity)

            predictions_array = np.asarray(predictions, dtype=np.float32)

            positive_matches = int(
                np.sum(predictions_array > detection_threshold)
            )

            # Proportion of this class's lookup images that matched.
            match_ratio = positive_matches / len(predictions)

            class_scores[class_directory.name] = {
                "predictions": predictions,
                "positive_matches": positive_matches,
                "total_images": len(predictions),
                "match_ratio": float(match_ratio),
                "mean_similarity": float(np.mean(predictions_array)),
                "max_similarity": float(np.max(predictions_array)),
            }

        if not class_scores:
            raise ValueError(
                f"No matches were found under: {identification_path}"
            )

            # Select the class with the greatest match ratio. Mean similarity acts as
            # a tie-breaker when multiple classes have the same match ratio.
        best_class = max(
            class_scores,
            key=lambda class_name: (
                class_scores[class_name]["match_ratio"],
                class_scores[class_name]["mean_similarity"],
            ),
        )

        best_score = class_scores[best_class]["match_ratio"]

        predicted_class = (
            best_class
            if best_score > identification_threshold
            else None
        )

        return predicted_class, class_scores

    def __write_captured_ver_ident_image(self, input_img_name, frame):
        cv2.imwrite(os.path.join('application_data', 'input_image', input_img_name), frame)

    def __do_identification(self, siamese_model, input_img_name, frame):
        while self.identification_folder is None:
            self.identification_folder = self.choose_folder(
                "Identification Folder: Choose a folder that contains folders with images of different people for identification ")
        self.__write_captured_ver_ident_image(input_img_name, frame)
        person, all_result_params  = self.identify(siamese_model, self.detection_threshold,
                                          self.verification_identification_threshold, input_img_name)
        print(person)
        print(all_result_params)

    def __do_verification(self, siamese_model, input_img_name, frame):
        while self.verification_folder is None:
            self.verification_folder = self.choose_folder(
                "VerificationFolder: Choose a folder with images of that person")

        # Save input image to application_data/input_image folder
        self.__write_captured_ver_ident_image(input_img_name, frame)
        # Run verification
        results, verified = self.verify(siamese_model, self.detection_threshold,
                                        self.verification_identification_threshold, input_img_name)
        print(results)
        print(verified)

    def verification_process(self, siamese_model):
        input_img_name = "input_image.jpg"
        options={
            "i": lambda frame:self.__do_identification(siamese_model, input_img_name, frame),
            "v": lambda frame:self.__do_verification(siamese_model, input_img_name, frame)
        }
        self.camera_user_interaction("Verification/Identification", options)


    def camera_user_interaction(self, text:str, options:dict):
        cap = self.findCap()

        if cap is None:
            raise RuntimeError("Could not find camera, check access of the system to the camera")
        while cap.isOpened():

            ret, frame = cap.read()
            frame = frame[120:120 + 250, 200:200 + 250, :]

            cv2.imshow(text, frame)
            key_val = cv2.waitKey(10) & 0XFF
            # Verification trigger

            for key, process in options.items():
                if key_val == ord(key):
                    process(frame)

            if key_val == ord('q'):
                break
        cap.release()
        cv2.destroyAllWindows()


    def start(self):
        # 1.2 Prevent GPU overexertion
        self.limit_gpu_usage()

        # 1.3 Manually check dependencies and devices
        #self.print_training_device()
        self.print_system_info()

        # ## 1.4 Create Folder Structure
        self.create_image_folders()

        face_rec_model = FaceRecognitionModel()
        load_model = "1"==input("press 1 to load model")
        if not load_model:
            print("creating new model")
            # # 2. Data
            # # 2.1 Collect negative image samples
            print("- collecting images -")
            self.collect_negative_images()

            # # 2.2 Collect ancor and positive image samples
            self.collect_pos_anchor_images()

            # # 3. Data preprocessing
            # TODO: optional feature -> background removal
            # ## 3.2 Preprocessing - Scale and Resize
            print("3- preprocessing -")
            img_preproc_shape = self.img_preproc_shape
            preprocessed_image_pairs = self.preprocess_training_data()

            # ## 3.4 Build Train and Test Partition
            # Build dataloader pipeline
            train_data, test_data = self.build_training_and_test_partition(preprocessed_image_pairs)

            # # 4. Model Engineering
            # ![image.png](attachment:c3f507d9-4ca4-4f6e-8283-ecef9973bcbf.png)
            # ## 4.1 Build Embedding Layer
            # This layer contains the logic for extracting features
            face_rec_model.train_model(train_data, test_data, img_preproc_shape)

        else:
            face_rec_model.load_model()
        siamese_model = face_rec_model.get_model()


        # # 8. Real Time Test

        # ## 8.1 Verification Function

        # ## 8.2 OpenCV Real Time Verification
        self.verification_process(siamese_model)

    def choose_folder(self, text:str) -> str:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        folder_path = filedialog.askdirectory(
            title=text
        )
        root.destroy()
        return folder_path






if __name__ == '__main__':
    FaceRecognision().start()