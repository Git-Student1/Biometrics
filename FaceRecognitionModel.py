# Import tensorflow dependencies - Functional API
import threading

import numpy as np
from FileManager import FileManager
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Layer, Conv2D, Dense, MaxPooling2D, Input, Flatten, Dropout
import tensorflow as tf
import os
import re
from pathlib import Path

class FaceRecognitionModel:
    siamese_model = None
    model_path = "model"
    def __init__(self):
        pass

    def train_model(self,  train_data, test_data, img_preproc_shape, stop_event:threading.Event=None):
        def make_embedding():
            inp = Input(shape=img_preproc_shape, name='input_image')

            # Understanding Layerparams  Conv2D(64, (10,10)...
            # - 64: number of filters/kernels for this layer
            # - (10,10) -> dimensions of filter/kernel

            activation = "relu"
            # First block
            c1 = Conv2D(64, (10, 10), activation=activation)(inp)
            m1 = MaxPooling2D( (2, 2), padding='same')(c1)

            # Second block
            c2 = Conv2D(128, (7, 7), activation=activation)(m1)
            m2 = MaxPooling2D((2, 2), padding='same')(c2)

            # Third block
            c3 = Conv2D(128, (4, 4), activation=activation)(m2)
            m3 = MaxPooling2D( (2, 2), padding='same')(c3)

            # Final embedding block
            c4 = Conv2D(256, (4, 4), activation=activation)(m3)
            f1 = Flatten()(c4)
            dout1 = Dropout(0.3)(f1)
            d1 = Dense(4096, activation='sigmoid')(dout1)

            return Model(inputs=[inp], outputs=[d1], name='embedding')

        embedding = make_embedding()
        embedding.summary()

        # ## 4.2 Build Distance Layer
        # This layer compares the results of the last layer to see how close the anchor and the other image (positive or negative) are.

        # In[30]:



        # ## 4.3 Make Siamese Model
        # Model uses the Distance-Layer to evaluate how different two iamge are.

        # In[31]:

        def make_siamese_model():

            # Anchor image input in the network
            input_image = Input(name='input_img', shape=img_preproc_shape)

            # Validation image in the network
            validation_image = Input(name='validation_img', shape=img_preproc_shape)

            # Combine siamese distance components
            siamese_layer = L1Dist()
            siamese_layer._name = 'distance'
            distances = siamese_layer(embedding(input_image), embedding(validation_image))

            # Classification layer
            classifier = Dense(1, activation='sigmoid')(distances)

            return Model(inputs=[input_image, validation_image], outputs=classifier, name='SiameseNetwork')

        self.siamese_model = make_siamese_model()
        self.siamese_model.summary()

        # # 5. Training
        # ## 5.1 Setup Loss and Optimizer
        # The Optimizer's role is to arrive more efficiently and securely at the loss function's global minimum. It prevents getting stuck in local minima and adjusts the learning rate during training.
        #
        # ***Adam (Adaptive Moment Estimation)***: **combines the advantages of Momentum**(faster at slope, slows down at lighter slopes) **and RMSprop** (prevents the learning rate from decreasing too quickly during trainin)**
        # Advantages: works well with large datasets and complex models because it uses memory efficiently and adapts the learning rate for each parameter automatically.
        #
        # ***AdamW***: decouples weight decay (regularization) from the gradient update process
        # Advantages: Better Generalization & Improved Convergence
        #

        # In[32]:

        binary_cross_loss = tf.losses.BinaryCrossentropy()
        # TODO: try out different optimizers like Adam, AdamW etc
        opt = tf.keras.optimizers.AdamW(1e-4)  # 0.0001

        # In[33]:

        ## 5.2 Establish Checkpoints

        # In[34]:

        checkpoint_dir = './training_checkpoints'
        checkpoint_prefix = os.path.join(checkpoint_dir, 'ckpt')
        checkpoint = tf.train.Checkpoint(opt=opt, siamese_model=self.siamese_model)

        def setup_checkpoint_folder():
            checkpoint_dir_as_path = Path(checkpoint_dir)
            if not checkpoint_dir_as_path.is_dir():
                checkpoint_dir_as_path.mkdir(parents=True)

        def remove_checkpoints():
            for item in Path(checkpoint_dir).iterdir():
                if item.is_file():
                    item.unlink()

        def load_checkpoint_as_model():
            checkpoint_path = tf.train.latest_checkpoint(checkpoint_dir)
            checkpoint.restore(checkpoint_path).expect_partial()

        setup_checkpoint_folder()

        # ## 5.3 Build Train Step Function

        # In[35]:

        @tf.function
        def train_step(batch):

            # Record all of our operations
            with tf.GradientTape() as tape:
                # Get anchor and positive/negative image
                X = batch[:2]
                # Get label
                y = batch[2]

                # Forward pass
                y_pred = self.siamese_model(X, training=True)
                # TODO: check if the line below is a good idea
                y_pred = tf.squeeze(y_pred, axis=[0, -1])  # shape: (16,)

                # print(y_pred)
                # Calculate loss
                loss = binary_cross_loss(y, y_pred)
                # print(loss)

                # Calculate gradients
                grad = tape.gradient(loss, self.siamese_model.trainable_variables)

                # Calculate updated weights and apply to siamese model
                opt.apply_gradients(zip(grad, self.siamese_model.trainable_variables))

            # Return loss
            return loss, y_pred

        # ## 5.4 Build Training Loop

        # In[36]:

        def create_roc_curve(test_data):
            import matplotlib.pyplot as plt
            from sklearn.metrics import roc_curve, roc_auc_score
            y_true = []
            y_score = []

            for anchor_images, comparison_images, labels in test_data:
                predictions = self.siamese_model(
                    [anchor_images, comparison_images],
                    training=False
                )

                y_true.extend(
                    tf.reshape(labels, [-1]).numpy()
                )

                y_score.extend(
                    tf.reshape(predictions, [-1]).numpy()
                )

            fpr, tpr, thresholds = roc_curve(
                y_true,
                y_score
            )

            auc = roc_auc_score(
                y_true,
                y_score
            )

            plt.figure(figsize=(8, 6))

            plt.plot(
                fpr,
                tpr,
                label=f"ROC Curve (AUC = {auc:.4f})"
            )

            plt.plot(
                [0, 1],
                [0, 1],
                linestyle="--",
                label="Random classifier"
            )

            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title("ROC Curve")
            plt.legend()
            plt.grid()

            plt.savefig("model/roc_curve.png")

        def plot_training_success(train_precision_history, train_recall_history, test_precision_history, test_recall_history, test_epochs):
            import matplotlib.pyplot as plt

            train_epochs = range(1, len(train_precision_history) + 1)

            plt.figure(figsize=(10, 6))

            # Training metrics
            plt.plot(
                train_epochs,
                train_precision_history,
                label="Train Precision"
            )

            plt.plot(
                train_epochs,
                train_recall_history,
                label="Train Recall"
            )

            # Test metrics
            plt.plot(
                test_epochs,
                test_precision_history,
                marker="o",
                label="Test Precision"
            )

            plt.plot(
                test_epochs,
                test_recall_history,
                marker="o",
                label="Test Recall"
            )

            plt.xlabel("Epoch")
            plt.ylabel("Score")
            plt.title("Precision and Recall During Training")
            plt.ylim(0, 1)
            plt.legend()
            plt.grid(True)
            plt.savefig("model/training_history.png")

        # Import metric calculations
        from tensorflow.keras.metrics import Precision, Recall

        def train(data, EPOCHS):
            # Loop through epochs
            best_epoch = 0
            best_precision = 0
            best_checkpoint = None
            last_checkpoint_recall = 0
            checkpoint_patience =3
            checkpoint_without_improvement =0

            train_precision_history = []
            train_recall_history = []

            test_precision_history = []
            test_recall_history = []
            test_epochs = []

            setup_checkpoint_folder()

            for epoch in range(1, EPOCHS + 1):
                epoch_info = f'Epoch {epoch}/{EPOCHS}'
                yield epoch_info
                progbar = tf.keras.utils.Progbar(len(data))

                # Creating metric objects
                train_recall = Recall()
                train_precision = Precision()
                loss = tf.keras.metrics.Mean()
                # Loop through each batch
                for idx, batch in enumerate(data):

                    if stop_event is not None and stop_event.is_set():
                        return

                    # Run train step here
                    loss, y_pred = train_step(batch);
                    # print(y_pred)

                    train_recall.update_state(batch[2], y_pred)
                    train_precision.update_state(batch[2], y_pred)
                    progbar.update(idx + 1)
                #print training metrics
                print(loss.numpy(), train_recall.result().numpy(), train_precision.result().numpy())
                #save training metrics
                train_recall_history.append(train_recall.result().numpy())
                train_precision_history.append(train_precision.result().numpy())



                # Save checkpoints
                if epoch % 2 == 1:
                    yield "- evaluating model -"
                    #evaluate and get test metrics
                    precision, recall =  self.__evaluate_model_precision(test_data)
                    #save test metrics
                    test_epochs.append(epoch)
                    test_precision_history.append(precision)
                    test_recall_history.append(recall)

                    # early stopping: prefer precision but also take recall into account
                    if best_precision < precision or (best_precision== precision and last_checkpoint_recall<recall):
                        last_checkpoint_recall = recall
                        best_precision = precision
                        best_epoch = epoch
                        remove_checkpoints()
                        checkpoint.save(file_prefix=checkpoint_prefix)
                        print("-- saving checkpoint --")
                        checkpoint_without_improvement=0
                    # when there is no improvement over specific time stop training -> only leads to more overfitting
                    else:
                        checkpoint_without_improvement+=1
                        if  checkpoint_without_improvement == checkpoint_patience and best_precision>0.7 and last_checkpoint_recall>0.3:
                            early_stopping_text = f"Stopping training early at epoch {epoch} as there where no further improvements" +"\n" + f"-- Best Epoch: {best_epoch}. Epoch will be loaded. --"

                            yield early_stopping_text
                            load_checkpoint_as_model()
                            break
                    if precision == 1 and recall == 1:
                        early_stopping_text = f"Stopping training early at epoch {epoch} as there where no further improvements" + "\n" + f"-- Best Epoch: {best_epoch}. Epoch will be loaded. --"

                        yield early_stopping_text
                        load_checkpoint_as_model()
                        break
            plot_training_success(train_precision_history, train_recall_history, test_precision_history, test_recall_history,  test_epochs)


        # ## 5.5 Train the model

        # In[ ]:

        EPOCHS = 5
        for train_update_text in train(train_data, EPOCHS):
            yield train_update_text

        # # 7. Save Model
        yield self.save_model()

        create_roc_curve(test_data)




        # In[ ]:
    def __evaluate_model_precision(self, test_data):
        # Import metric calculations
        from tensorflow.keras.metrics import Precision, Recall, CategoricalAccuracy, FalseNegatives, FalsePositives, \
            TrueNegatives, TruePositives

        # ## 6.2 Make Predictions

        # ## 6.3 Calculate Metrics

        # In[ ]:

        r = Recall()
        p = Precision()
        fn = FalseNegatives()
        fp = FalsePositives()
        tn = TrueNegatives()
        tp = TruePositives()

        ca = CategoricalAccuracy()

        for test_input, test_val, y_true in test_data.as_numpy_iterator():
            y_pred = self.siamese_model.predict([test_input, test_val],  verbose=0)
            ca.update_state(y_true, y_pred)
            r.update_state(y_true, y_pred)
            p.update_state(y_true, y_pred)
            fn.update_state(y_true, y_pred)
            fp.update_state(y_true, y_pred)
            tn.update_state(y_true, y_pred)
            tp.update_state(y_true, y_pred)

        print("Recall:", r.result().numpy(), "Precision:", p.result().numpy())
        print("FalseNegatives:", fn.result().numpy(), " FalsePositives:", fp.result().numpy())
        print("TrueNegatives:", tn.result().numpy(), " TruePositives:", tp.result().numpy())
        return p.result().numpy(),r.result().numpy()




        # Reload model3



    def save_model(self):
        if not os.path.isdir(self.model_path):
            os.makedirs(self.model_path)

        for i in range(1,100):
            model_path =Path(self.model_path, self.__create_model_name(i))
            if not model_path.exists():
                save_location = os.path.join(self.model_path, self.__create_model_name(i))
                self.siamese_model.save(save_location)
                return f"saved model as {model_path}"

        return "failed to save model name, too many models"

    def __create_model_name(self, version):
        return f'siamesemodelv{version}.keras'

    def has_saved_model(self):
        return any(Path(self.model_path).glob("*.keras"))

    @classmethod
    def get_models(cls):
        models = [str(path).split("/")[1] for path in Path(cls.model_path).glob("*.keras")]
        models.sort(
            key=lambda path: int(re.search(r"v(\d+)\.keras$", path).group(1))
        )
        return models


    def load_model(self, model:str):
        print(f"loading model {model}")
        self.siamese_model = tf.keras.models.load_model(Path(self.model_path, model),
                                                        custom_objects={'L1Dist': L1Dist,
                                                                        'BinaryCrossentropy': tf.losses.BinaryCrossentropy})
        print("loading model completed")


    def select_model(self):
        models = tf.data.Dataset.list_files(self.model_path + '/*.keras', shuffle=False)
        model_list_string = ""
        model_map = dict()
        for i, file in enumerate(models, start=1):
            filename = str(file.numpy().decode("utf-8")).split("/")[1]
            model_list_string += f"{i}: {filename}\n"
            model_map.update({i: filename})

        model_choice = input(model_list_string)
        try:
            choice = int(model_choice)
            model_name = model_map.get(choice)
            self.load_model(model_name)

        except ValueError as e:
            print(e)
            raise RuntimeError(f"Invalid model selection. Choose one of the given numbers only. You gave: '{model_choice}'")
    def get_model(self):
        return self.siamese_model



    def verify(self, detection_threshold, verification_threshold, input_img_name) -> tuple[str, [str]]:
        # Build results array

        results = []
        input_img = self.preprocess_image(os.path.join(self.TO_CATEGORIZE_PATH, input_img_name))

        for image in tf.data.Dataset.list_files(os.path.join(self.verification_folder,'*.jpg')):
            validation_img = self.preprocess_image(image)

            # Make Predictions
            result = self.model.predict(list(np.expand_dims([input_img, validation_img], axis=1)))
            results.append(result)

        # Detection Threshold: Metric above which a prediciton is considered positive
        detection = np.sum(np.array(results) > detection_threshold)

        # Verification Threshold: Proportion of positive predictions / total positive samples
        verification = detection / len(os.listdir(self.verification_folder))
        verified = verification > verification_threshold
        return verified, results

    def identify(self,
    detection_threshold: float,
    identification_threshold: float,
    input_img_name: str,
    ) -> tuple[str, dict]:

        identification_path = Path(FileManager.PREDICTION_PATH)
        if not identification_path.is_dir():
            raise FileNotFoundError(f"Lookup directory not found: {identification_path}")

        # path image for identification
        input_path = Path(
            self.TO_CATEGORIZE_PATH,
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

            for ident_image_path in ident_image_paths:
                ident_img = self.preprocess_image(str(ident_image_path))
                # Add a batch dimension to both images.
                prediction = self.model.predict(list(np.expand_dims([input_img, ident_img], axis=1)))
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



# Siamese L1 Distance class
class L1Dist(Layer):

    # Init method - inheritance
    def __init__(self, **kwargs):
        super().__init__()

    # Magic happens here - similarity calculation
    def call(self, input_embedding, validation_embedding):
        return tf.math.abs(tf.subtract(input_embedding, validation_embedding))