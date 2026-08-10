import os
from pathlib import Path

class FileManager:
    POS_PATH = os.path.join('data', 'positive')
    NEG_PATH = os.path.join('data', 'negative')
    ANC_PATH = os.path.join('data', 'anchor')

    PREDICTION_PATH = os.path.join('data', 'people')

    POS_EXAMPLE_PATH = os.path.join('data', 'positive_example')
    ANC_EXAMPLE_PATH = os.path.join('data', 'anchor_example')
    TO_CATEGORIZE_PATH = os.path.join('data', 'to_categorize')
    TO_CATEGORIZE_IMAGE_NAME = "input_image.jpg"

    IMAGES_TO_CATEGORIZE_PATH = os.path.join('data', 'to_categorize')

    lfw_tar_name = "lfw-funneled.tgz"
    lfw_folder_name = "lfw_funneled"


    #------------------------- base paths --------------------------------

    @classmethod
    def person_path_pos(cls, person:str):
        return Path(cls.POS_PATH, person)

    @classmethod
    def person_path_anc(cls, person:str):
        return Path(cls.ANC_PATH, person)

    @classmethod
    def person_path_prediction(cls, person:str):
        return Path(cls.PREDICTION_PATH, person)


    #------------------------ adding people ------------------------------

    @classmethod
    def  add_person_for_training(cls, person_name:str):
        pos_folder_path = cls.person_path_pos(person_name)
        anc_folder_path = cls.person_path_anc(person_name)
        print(f"creating folders for new training person {person_name}")

        if not pos_folder_path.exists():
            pos_folder_path.mkdir(parents=True)
        else:
            print("pos folder for person already exists")

        if not anc_folder_path.exists():
            anc_folder_path.mkdir(parents=True)
        else:
            print("anc folder for person already exists")


    @classmethod
    def add_person_for_ver_ident(cls, person_name:str):
        print(f"creating folders for new verification/identification person {person_name}")
        folder = cls.person_path_prediction(person_name)
        path = Path(folder)
        if not path.exists():
            path.mkdir(parents=True)
        else:
            print("folder for person already exists")



    # ---------------- existing people? -----------------------------

    @classmethod
    def existing_people_training(cls, ):
        paths = cls.__people_paths_training()
        return cls.__extract_people_names(paths)


    @classmethod
    def existing_people_prediction_qualifying(cls):
        paths = cls.__people_paths_prediction_qualifying()
        return cls.__extract_people_names(paths)

    @classmethod
    def existing_people_prediction_all(cls):
        paths = cls.__people_paths_prediction_all()
        return cls.__extract_people_names(paths)


    @staticmethod
    def __extract_people_names(paths:[str]):
        return [p.split("/")[len(p.split("/")) - 1] for p in paths]


    @staticmethod
    def __directories_in_path(path):
        return sorted([str(p) for p in path.iterdir() if p.is_dir()])

    @classmethod
    def __people_paths_training(cls):
        path = Path(f"{cls.POS_PATH}")
        return  cls.__directories_in_path(path)

    @classmethod
    def __people_paths_prediction_all(cls):
        path = Path(f"{cls.PREDICTION_PATH}")
        if not path.exists():
            path.mkdir(parents=True)
        return  cls.__directories_in_path(path)

    @classmethod
    def __people_paths_prediction_qualifying(cls):
        path = Path(f"{cls.PREDICTION_PATH}")
        if not path.exists():
            path.mkdir(parents=True)
        paths = cls.__directories_in_path(path)
        qual_people = []
        for p in paths:
            if len(list(Path(p).glob("*.jpg")))> 0:
                qual_people.append(p)
        return  qual_people


    # ------ Number images -------------------

    @classmethod
    def number_images_folder(cls, path:str):
        return  sum(1 for _ in Path(path).glob("*.jpg"))

    @classmethod
    def number_images_person_anc(cls, person:str):
        return  cls.number_images_folder(cls.person_path_anc(person))

    @classmethod
    def number_images_person_pos(cls, person:str):
        return  cls.number_images_folder(cls.person_path_pos(person))
    @classmethod
    def number_images_person_prediction(cls, person:str):
        return  cls.number_images_folder(cls.person_path_prediction(person))


    @staticmethod
    def clear_folder_of_jpg(folder):
        for filename in os.listdir(folder):
            if filename.lower().endswith((".jpg", ".jpeg")):
                file_path = os.path.join(folder, filename)
                os.remove(file_path)
        print("Deleted all JPG/JPEG files in:", folder)

    @classmethod
    def to_categorize_image(cls):
        return Path(cls.TO_CATEGORIZE_PATH, cls.TO_CATEGORIZE_IMAGE_NAME)