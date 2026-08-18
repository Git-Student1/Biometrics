import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from src.dataClasses.PredictionTypes import PersonEvaluationResult, IdentificationResult, PersonProgress, \
    VerificationResult
from src.services.ModelDataPreprocessing import ModelDataPreprocessing
from src.services.FileManager import FileManager








class Predictions:
    def __init__(self, model, file_manager: type[FileManager], preprocessor:ModelDataPreprocessing):
        self.model = model
        self.file_manager = file_manager
        self.preprocessor = preprocessor


    def verify(self, model, person:str, detection_threshold, verification_threshold) -> tuple[str, [str]]:
        # Build results array

        results = []
        input_img = self.preprocessor.preprocess_image(str(self.file_manager.to_categorize_image()))

        person_folder_str = self.file_manager.person_path_prediction(person)
        files = tf.data.Dataset.list_files(os.path.join(person_folder_str, '*.jpg'))

        for index, image in enumerate(files):
            validation_img = self.preprocessor.preprocess_image(image)

            # Make Predictions
            result = model.predict(list(np.expand_dims([input_img, validation_img], axis=1)))
            results.append(result)
            yield PersonProgress(
                person=person,
                total=len(files),
                analyzed=index,
            )

        # Detection Threshold: Metric above which a prediciton is considered positive
        detection = np.sum(np.array(results) > detection_threshold)

        # Verification Threshold: Proportion of positive predictions / total positive samples
        verification = detection / len(os.listdir(person_folder_str))
        verified = verification > verification_threshold

        yield PersonEvaluationResult(
            person=person,
            matches=f"{int(detection)}/{len(results)}",
            match_ratio=len(results)/int(detection),
            mean_similarity=float(np.mean(results)),
            max_similarity=float(np.max(results)))

        yield VerificationResult(
            isThatPerson=verified
        )

    def identify(self, model,
                 detection_threshold: float,
                 identification_threshold: float
                 ) -> tuple[str, dict]:

        identification_path = Path(self.file_manager.PREDICTION_PATH)
        if not identification_path.is_dir():
            raise FileNotFoundError(f"Lookup directory not found: {identification_path}")

        # path image for identification
        input_path = self.file_manager.to_categorize_image()

        if not input_path.is_file():
            raise FileNotFoundError(f"Input image not found: {input_path}")
        input_img = self.preprocessor.preprocess_image(str(input_path))
        class_scores = {}
        valid_extensions = {".jpg", ".jpeg", ".png"}
        # Each directory in lookup_path represents one person/class.
        class_directories = sorted(
            directory
            for directory in identification_path.iterdir()
            if directory.is_dir()
        )
        if not class_directories:
            raise ValueError(f"No class directories found in folder: {identification_path}")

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

            for index, ident_image_path in enumerate(ident_image_paths):
                ident_img = self.preprocessor.preprocess_image(str(ident_image_path))
                # Add a batch dimension to both images.
                prediction = model.predict(list(np.expand_dims([input_img, ident_img], axis=1)))
                # Convert outputs such as [[0.92]] to a Python float.
                similarity = float(np.asarray(prediction).squeeze())
                predictions.append(similarity)

                yield PersonProgress(
                    person=class_directory.name,
                    total=len(ident_image_paths),
                    analyzed=index
                )

            predictions_array = np.asarray(predictions, dtype=np.float32)

            positive_matches = int(
                np.sum(predictions_array > detection_threshold)
            )

            # Proportion of this class's lookup images that matched.
            match_ratio = positive_matches / len(predictions)

            class_scores[class_directory.name] = PersonEvaluationResult(
                person=class_directory.name,
                matches= f"{positive_matches}/{len(predictions)}",
                match_ratio= float(match_ratio),
                mean_similarity= float(np.mean(predictions_array)),
                max_similarity=float(np.max(predictions_array)),
            )
            yield class_scores[class_directory.name]

        if not class_scores:
            raise ValueError(
                f"No matches were found under: {identification_path}"
            )

            # Select the class with the greatest match ratio. Mean similarity acts as
            # a tie-breaker when multiple classes have the same match ratio.
        best_class = max(
            class_scores,
            key=lambda class_name: (
                class_scores[class_name].match_ratio,
                class_scores[class_name].mean_similarity,
            ),
        )

        best_score = class_scores[best_class].match_ratio

        predicted_class = (
            best_class
            if best_score > identification_threshold
            else None
        )

        yield IdentificationResult(
            person=predicted_class
        )
