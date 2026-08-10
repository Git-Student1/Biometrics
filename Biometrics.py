
# # 1. Dependencies

# # 1.1 Imports


import sys
import threading

from tensorflow.python.data.experimental.ops.testing import sleep
from tensorflow.python.keras.saving.save import load_model

from FaceRecognitionModel import FaceRecognitionModel

print(sys.executable)



# Import dependencies
import cv2
import os
import sys
import tarfile

from pathlib import Path



import tensorflow as tf


# #

class FaceRecognision:


    POS_PATH = os.path.join('data', 'positive')
    NEG_PATH = os.path.join('data', 'negative')
    ANC_PATH = os.path.join('data', 'anchor')

    VER_IDENT_PATH = os.path.join('data', 'people')

    POS_EXAMPLE_PATH = os.path.join('data', 'positive_example')
    ANC_EXAMPLE_PATH = os.path.join('data', 'anchor_example')
    TO_CATEGORIZE_PATH = os.path.join('data', 'to_categorize')

    IMAGES_TO_CATEGORIZE_PATH = os.path.join('data', 'to_categorize')

    lfw_tar_name = "lfw-funneled.tgz"
    lfw_folder_name = "lfw_funneled"


    img_postproc_width = 100
    img_postproc_height = 100
    img_preproc_shape = (img_postproc_height, img_postproc_width, 3)

    detection_threshold = 0.5
    verification_identification_threshold = 0.5
    limited_negatives = 1000



    def __init__(self):
        self.identification_folder =  self.VER_IDENT_PATH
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
            os.makedirs(self.POS_PATH)
        if not os.path.isdir(self.NEG_PATH):
            os.makedirs(self.NEG_PATH)
        if not os.path.isdir(self.ANC_PATH):
            os.makedirs(self.ANC_PATH)
        if not os.path.isdir(self.IMAGES_TO_CATEGORIZE_PATH):
            os.makedirs(self.IMAGES_TO_CATEGORIZE_PATH)


    def collect_negative_images(self, stop_event:threading.Event=None):

        # source: https://www.kaggle.com/datasets/atulanandjha/lfwpeople
        # tar file name: lfw-funneled.tgz
        # unpack negative Images
        # Uncompress Tar GZ Labelled Faces in the Wild Dataset

        folder_name = self.lfw_folder_name

        with tarfile.open(self.lfw_tar_name, "r:gz") as tar:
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
                NEW_PATH = os.path.join(self.NEG_PATH, file)
                file = Path(NEW_PATH)
                if not file.exists():
                    os.replace(EX_PATH, NEW_PATH)



    # Establish a connection to the webcam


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

    def get_existing_people_paths_ver_ident(self):
        path = Path(f"{self.VER_IDENT_PATH}")
        if not path.exists():
            path.mkdir(parents=True)
        return  self.directories_in_path(path)



    def directories_in_path(self, path):
        return sorted([str(p) for p in path.iterdir() if p.is_dir()])

    def existing_people(self, for_training=True):
        if for_training:
            paths = self.get_existing_people_paths_pos()
        else:
            paths = self.get_existing_people_paths_ver_ident()
        return [p.split("/")[len(p.split("/")) - 1] for p in paths]




    def person_path_pos(self, person):
        return f"{self.POS_PATH}/{person}"

    def person_path_ver_ident(self, person):
        return f"{self.VER_IDENT_PATH}/{person}"

    def person_path_anc(self, person):
        return f"{self.ANC_PATH}/{person}"


    def add_person_for_ver_ident(self):
        name = input("Input the name or id of the person you want to add: ")
        folder = self.person_path_ver_ident(name)
        path = Path(folder)
        if not path.exists():
            path.mkdir(parents=True)
        return name

    def add_person_for_training(self):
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


    def __contains_previously_taken_images(self):
        people = self.existing_people()
        for person in people:
            pos_path = Path(self.person_path_pos(person))
            anc_path = Path(self.person_path_anc(person))
            if pos_path.is_dir() and anc_path.is_dir() and list(pos_path.glob("*.jpg")) and list(anc_path.glob("*.jpg")):
                return True
        return False

    def print_error(self, message: str) -> None:
        print(f"\033[91m{message}\033[0m")



    def checking_for_pos_anc_images(self):
        has_pre_taken_images = self.__contains_previously_taken_images()
        if has_pre_taken_images:
            print("Taking existing images")
        else:
            err_text = "No positive images for training found."
            self.print_error(err_text)
            raise RuntimeError(err_text)


    def preprocess_training_data(self, take_limited:bool=True):
        # ## 3.1 Get Image Directories
        negative = tf.data.Dataset.list_files(self.NEG_PATH + '/*/*.jpg')

        if take_limited:
            negative = negative.take(self.limited_negatives)


        print(len(negative))

        import random

        NEGATIVES_PER_ANCHOR = 3

        people = self.existing_people()

        anchors_arr = []
        positive_pairs_arr = []
        negative_pairs_arr = []

        person_positives = {}
        person_anchors = {}

        for person in people:
            person_anchors[person] = list(Path(self.person_path_anc(person)).glob("*.jpg"))
            person_positives[person] = list(Path(self.person_path_pos(person)).glob("*.jpg"))
            negative_pairs_arr = []

        for anchor_person in people:
            anchors = person_anchors[anchor_person]

            # Collect all positives from other people
            other_positives = []
            for other in people:
                if other != anchor_person:
                    other_positives.extend(person_positives[other])

            if not anchors or not other_positives:
                continue

            anchor_paths = []
            negative_paths = []
            labels = []

            for anchor in anchors:
                sampled = random.sample(
                    other_positives,
                    min(NEGATIVES_PER_ANCHOR, len(other_positives))
                )

                for neg in sampled:
                    anchor_paths.append(str(anchor))
                    negative_paths.append(str(neg))
                    labels.append(0.0)

            negatives = tf.data.Dataset.from_tensor_slices((
                anchor_paths,
                negative_paths,
                labels
            ))

            negative_pairs_arr.append(negatives)

        print("- Creating positive image pairs - ")
        print("-- Name, number of positives, number of anchors  -- ")
        for person in self.existing_people():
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
            print(person, len(anchor), len(positive))
            # TODO zip together different categories/classes with the correct anchor and positive image
            # TODO zip together negatives with different classes
            anchor_rep = anchor.repeat().take(len(positive))
            positives = tf.data.Dataset.zip(
                (anchor_rep, positive, tf.data.Dataset.from_tensor_slices(tf.ones(len(anchor_rep)))))

            positive_pairs_arr.append(positives)
            anchors_arr.append(anchor)

        if len(positive_pairs_arr)==0:
            raise Exception("No positive images where found. Aborting training. Please try again and make sure to add positive images through one of the provided ways")
        if len(anchors_arr)==0:
            raise Exception("No anchor images where found. Aborting training. Please try again and make sure to add anchor images through one of the provided ways")

        all_positive_pairs = positive_pairs_arr[0]
        for p in positive_pairs_arr[1:]:
            all_positive_pairs = all_positive_pairs.concatenate(p)


        all_anchors = anchors_arr[0]
        for p in anchors_arr[1:]:

            all_anchors = all_anchors.concatenate(p)
        anchor_rep = anchor.repeat().take(len(negative))
        all_negative_pairs = tf.data.Dataset.zip(
            (anchor_rep, negative, tf.data.Dataset.from_tensor_slices(tf.zeros(len(anchor_rep)))))
        print("positives", len(all_positive_pairs))
        print("negatives (only from dataset)", len(all_negative_pairs))

        for n in negative_pairs_arr[1:]:
            all_negative_pairs = all_negative_pairs.concatenate(n)
        print("negatives (with cross combining of positives)", len(all_negative_pairs))

        print("NEGATIVE SPEC:")
        print(all_negative_pairs.element_spec)

        print("POSITIVE SPEC:")
        print(all_positive_pairs.element_spec)

        preprocessed_image_pairs_neg = all_negative_pairs.map(self.preprocess_twin)
        preprocessed_image_pairs_pos = all_positive_pairs.map(self.preprocess_twin)

        preprocessed_image_pairs_pos = preprocessed_image_pairs_pos.repeat().take(round(len(preprocessed_image_pairs_neg)/2))
        return preprocessed_image_pairs_pos, preprocessed_image_pairs_neg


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


    def build_training_and_test_partition(self, preprocessed_image_pairs_pos, preprocessed_image_pairs_neg):
        def shuffle_and_cache(preprocessed_image_pairs):
            preprocessed_image_pairs = preprocessed_image_pairs.cache()
            # full-length shuffle super important!
            # why: shuffle only happens in that range and we have first pos, then neg images
            # not full length: incredibly uneven distribution of pos and neg images in train/test split
            # -> would strongly disrupt training
            return  preprocessed_image_pairs.shuffle(buffer_size=len(preprocessed_image_pairs), reshuffle_each_iteration=False)


        preprocessed_image_pairs_pos = shuffle_and_cache(preprocessed_image_pairs_pos)
        preprocessed_image_pairs_neg = shuffle_and_cache(preprocessed_image_pairs_neg)


        # Prefetch: We want that so that the **GPU** is **always under full load**. During forward-/backpropagation, we want CPU to process the next batch of data so that it is immediately ready for GPU without break.
        prefetch_size = 8
        # Batch: "The tf.data.Dataset.cache transformation can **cache a dataset, either in memory or on local storage**. This will **save some operations** (like file opening and data reading) from being executed during each epoch. The next epochs will reuse the data cached by the cache transformation." *(https://stackoverflow.com/questions/59228816/what-do-the-tensorflow-datasets-functions-cache-and-prefetch-do)*
        bach_size = 16

        train_percentage = .7
        test_percentage = 1 - train_percentage

        def take_training_data(preprocessed_image_pairs):
            return preprocessed_image_pairs.take(round(len(preprocessed_image_pairs) * train_percentage))

        def take_test_data(preprocessed_image_pairs):
            return preprocessed_image_pairs.skip(round(len(preprocessed_image_pairs) * train_percentage))

        # Training partition
        train_data = take_training_data(preprocessed_image_pairs_pos).concatenate(take_test_data(preprocessed_image_pairs_neg))
        train_data = train_data.batch(bach_size)
        train_data = train_data.prefetch(prefetch_size)

        # Testing partition
        test_data = take_test_data(preprocessed_image_pairs_pos).concatenate(take_test_data(preprocessed_image_pairs_neg))
        test_data = test_data.batch(bach_size)
        test_data = test_data.prefetch(prefetch_size)

        return train_data, test_data



    def write_captured_ver_ident_image(self, input_img_name, frame):
        cv2.imwrite(os.path.join(self.TO_CATEGORIZE_PATH, input_img_name), frame)






    def preprocess_training_data_with_status_updates(self, stop_event:threading.Event=None, status_callback=None):
        """Does all required setup and then trains a new model using the current data. Also, this is a generator that once started yields the commanline outputs for another process to read."""

        def update_status(message):
            if status_callback is not None:
                status_callback(message)


        # 1.2 Prevent GPU overexertion
        self.limit_gpu_usage()

        # 1.3 Manually check dependencies and devices
        # self.print_training_device()
        # self.print_system_info()

        # ## 1.4 Create Folder Structure
        self.create_image_folders()

        face_rec_model = FaceRecognitionModel()

        yield "creating new model"
        # # 2. Data

        # # 2.1 Collect ancor and positive image samples
        yield "- collecting positive images -"
        self.checking_for_pos_anc_images()

        # # 2.2 Collect negative image samples
        yield"- collecting negative images -"
        self.collect_negative_images(stop_event=stop_event)
        print("finished collecting negative images")
        yield"- finished collecting negative images -"

        # # 3. Data preprocessing
        # TODO: optional feature -> background removal
        # ## 3.2 Preprocessing - Scale and Resize
        yield "- preprocessing -"
        img_preproc_shape = self.img_preproc_shape
        preprocessed_image_pairs_pos, preprocessed_image_pairs_neg = self.preprocess_training_data()

        # ## 3.4 Build Train and Test Partition
        # Build dataloader pipeline
        train_data, test_data = self.build_training_and_test_partition(preprocessed_image_pairs_pos,
                                                                       preprocessed_image_pairs_neg)

        return train_data, test_data
        # # 4. Model Engineering
        # ![image.png](attachment:c3f507d9-4ca4-4f6e-8283-ecef9973bcbf.png)
        # ## 4.1 Build Embedding Layer
        # This layer contains the logic for extracting features
