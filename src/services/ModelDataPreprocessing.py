
# # 1. Dependencies

# # 1.1 Imports


import sys
import threading


from tensorflow.python.data.experimental.ops.testing import sleep
from tensorflow.python.keras.saving.save import load_model
print(sys.executable)

from src.services.FileManager import FileManager

# Import dependencies
import cv2
import os
import sys
import tarfile

from pathlib import Path



import tensorflow as tf


# #

class ModelDataPreprocessing:

    img_postproc_width = 100
    img_postproc_height = 100
    img_preproc_shape = (img_postproc_height, img_postproc_width, 3)

    detection_threshold = 0.5
    verification_identification_threshold = 0.5
    limited_negatives = 1000



    def __init__(self, file_manager:type[FileManager]):
        self.file_manager = file_manager

    def __existing_people_training(self):
        return self.file_manager.existing_people_training()

    def __person_path_pos(self, person):
        return self.file_manager.person_path_pos(person)

    def __person_path_anc(self, person):
        return self.file_manager.person_path_anc(person)

    def __preprocess_training_data(self, take_limited:bool=True):
        # ## 3.1 Get Image Directories
        negative = tf.data.Dataset.list_files(self.file_manager.NEG_PATH + '/*/*.jpg')

        if take_limited:
            negative = negative.take(self.limited_negatives)


        print(len(negative))

        import random

        NEGATIVES_PER_ANCHOR = 3

        people = self.__existing_people_training()

        anchors_arr = []
        positive_pairs_arr = []
        negative_pairs_arr = []

        person_positives = {}
        person_anchors = {}

        for person in people:
            person_anchors[person] = list(self.__person_path_anc(person).glob("*.jpg"))
            person_positives[person] = list(self.__person_path_pos(person).glob("*.jpg"))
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
        for person in self.__existing_people_training():
            anchor_dir = self.__person_path_anc(person)
            anchor_files = list(anchor_dir.glob("*.jpg"))
            positive_dir = self.__person_path_pos(person)
            positive_files = list(positive_dir.glob("*.jpg"))

            if not anchor_files or not positive_files:
                print(f"Skipping {person}: no anchor or positive images found.")
                continue

            anchor = tf.data.Dataset.list_files(str(self.__person_path_anc(person)) + '/*.jpg')
            positive = tf.data.Dataset.list_files(str(self.__person_path_pos(person)) + '/*.jpg')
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

        preprocessed_image_pairs_neg = all_negative_pairs.map(self.__preprocess_twin)
        preprocessed_image_pairs_pos = all_positive_pairs.map(self.__preprocess_twin)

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

    def __preprocess_twin(self, input_img, validation_img, label):
        return (self.preprocess_image(input_img), self.preprocess_image(validation_img), label)


    def __build_training_and_test_partition(self, preprocessed_image_pairs_pos, preprocessed_image_pairs_neg):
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

        def __take_training_data(preprocessed_image_pairs):
            return preprocessed_image_pairs.take(round(len(preprocessed_image_pairs) * train_percentage))

        def __take_test_data(preprocessed_image_pairs):
            return preprocessed_image_pairs.skip(round(len(preprocessed_image_pairs) * train_percentage))

        # Training partition
        train_data = __take_training_data(preprocessed_image_pairs_pos).concatenate(__take_test_data(preprocessed_image_pairs_neg))
        train_data = train_data.batch(bach_size)
        train_data = train_data.prefetch(prefetch_size)

        # Testing partition
        test_data = __take_test_data(preprocessed_image_pairs_pos).concatenate(__take_test_data(preprocessed_image_pairs_neg))
        test_data = test_data.batch(bach_size)
        test_data = test_data.prefetch(prefetch_size)

        return train_data, test_data



    def write_captured_ver_ident_image(self, frame):
        cv2.imwrite(self.file_manager.to_categorize_image(), frame)



    def preprocess_training_data(self):
        """Does all required setup and then trains a new model using the current data. Also, this is a generator that once started yields the commanline outputs for another process to read."""

        # # 3. Data preprocessing
        # TODO: optional feature -> background removal
        # ## 3.2 Preprocessing - Scale and Resize
        yield "- preprocessing -"
        img_preproc_shape = self.img_preproc_shape
        preprocessed_image_pairs_pos, preprocessed_image_pairs_neg = self.__preprocess_training_data()

        # ## 3.4 Build Train and Test Partition
        # Build dataloader pipeline
        train_data, test_data = self.__build_training_and_test_partition(preprocessed_image_pairs_pos,
                                                                         preprocessed_image_pairs_neg)

        return train_data, test_data
        # # 4. Model Engineering
        # ![image.png](attachment:c3f507d9-4ca4-4f6e-8283-ecef9973bcbf.png)
        # ## 4.1 Build Embedding Layer
        # This layer contains the logic for extracting features
