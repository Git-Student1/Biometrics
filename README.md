(optional TODO: Access to recorded images / export function) 

TODO: Add description how identification worked with multiple people. 

TODO: Add how WSL integration worked

TODO: add references to original paper, add description of model structure

TODO: Add description how program works in detail, add visualisation

TODO: Add curve visualization for precision with training data and with test data to see when overfitting occurs



# System Requirements
- Linux OS (preferably Ubuntu)
- Having a camera connected to the device 
- python version: 3.10-3.13



# About
This project was set up using nicknocknacks face verification (https://github.com/nicknochnack/FaceRecognition/tree/main) as a reference.

The code lets you train a face-recognition model and use it for verification and identification. You can use a trained model for verification and identification of cases not seen by the model during training making it exceptionally flexible. 

The program is optimized for computers with an nvidea graphics card but it can also be run without, using the cpu (although much lower).

Depending on the use-cases false-positives or false-negatives can be worse. In the case of a unlocking a screen you face id false positives would be worse. The accommodate that example the programs favors precision over recall. 

I switched from a jupyter-notebook to python files as the python-opencv imshow does not work in WSL together with a jupyter kernal, causing the program to crash without error.   

# Getting started
## As a Docker container
Pull the container maehl/face_recognition from docker hub. 

Then run this in the console to start a docker container.
```bash
devices=()

for dev in /dev/video{0..10}; do
  [ -e "$dev" ] && devices+=(--device="$dev:$dev")
done

docker run --rm -it --gpus all \
  "${devices[@]}" \
  -e DISPLAY="$DISPLAY" \
  -e WAYLAND_DISPLAY="$WAYLAND_DISPLAY" \
  -e XDG_RUNTIME_DIR="$XDG_RUNTIME_DIR" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /mnt/wslg:/mnt/wslg \
  maehl/face_recognition
```

HINT: In case you want to copy the trained model somewhere else you will need to extract it manually, 
as there is currently no export function provided by the program. 
In that case it might be better to run the code further below. 

## As source code

### Setup Git Repo
Clone git repo to the desired location.

### Create venv with dependencies
In the console navigate into the Biometrics folder and run:
```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements/local.txt
sudo apt-get install python3-tk 
```

### Add training images
1. Download the training dataset from here: https://www.kaggle.com/datasets/atulanandjha/lfwpeople, or download a similary structured one.
2. Extract/Unzip the zip into the Biometrics folder. 
3. Afterwards convert the tar into a folder that should be called "lfw_funneled". In that folder should be more folders with images of different people.

![img_1.png](img_1.png)

- For the mentioned unzipped dataset you can use the following:
```bash
tar -xf lfw-funneled.tgz
```



### Start program
```bash
python3 Biometrics.py
```
HINT: If you see an iamge like that during verification or identification, ignore it, it will disappear on its own, when the program is ready.

![img.png](img.png)

## How the program works

Load negative images
Choose a way to add positive images :
- e.g. create some using a camera (read the console for possible inputs whenyou see the caemra screen)
Process the images
Crete model
Use model for identification or verification
- If you want to do identification or verification with a trained model, 
- prepare a folder called application_data.during verification or identification 


## Create docker image 
HINT: not required if you already have the image, also requires setup as described in "Running code files"
```bash 
docker build -t face_recognition .
```


# Code Design
The code consists of two files:
- Biometrics.py - containing the code for data loading, preprocessing and user interaction. Important parameters can be found at the top of the file for easy adjustment. 
- FaceRecognitionModel.py - containing the model, its training and evaluation, and the model saving and loading. 

# Architecture
I mostly followed the architecture specified in the paper -  I added an additional dropout layer before the dense layer to prevent overfitting. I use the ADAM optimizer because of its popularity. 

# Stopping Criteria
To prevent overfitting I added early-stopping by evaluating the model every 3 epochs using the test dataset and the precision and recall metric and stops if there was no improvement 3 times in a row. Important to note here is that I do not use the training dataset for evaluation as that might not detect when overfitting occours.

# Full Experimental Setup
- Batch sizes - 16
- Epochs - 50  (A number that is too big does not matter because of early-stopping.)
- Stopping criteria - 9 epochs without improvement.
- Learning rate: 0.0005

# Experimental Results


# Full List of code differences to @nicknocknack's version

This program is also much less linear compared to the original version as many user interactions where added (for example loading images from specific folders), making the program much more dynamic and more user-friendly.

1. The program was changed from jupyter-notebook to a regular python project to enable execution under windows wsl (more about it under ...).
2. I added versioning of saved models and option to load specific model
3. As checkpoints where not used I reoved them to heavily reduce the growth of required storage during model training.
4.  User interaction was added:
  - An option to load model
  - An option to either load existing images from a folder of the users choice or take new ones  
5. Identification was added (previouly it only had verification)
6. Added docker file for building a docker image
7. To improve code quality I did some refactorings:
  - removal of multiple code dublications for better maintainablility and extendability (like camera-user interaction: pos/anc image creation & image taking for verification)
  - moved constants to top of the file as field values so that they are ersier to find and modify
8.  I upgraded the project from python3.7 to python 3.10-13 for maintainability
9.  I added a workflow that allows the user to load an existing model before prior training, to remove unnessasary code execution and waiting time
10.  Handling for different scenarios was added to let the user know what the problem might be:
    - when camera is not available
    - when the user does invalid inputs during selection of models, or other interaction options 
11. I also tried to use CTKFileDialog to improve user experience while selecting folders compared to tk.filedialog (also not i´n the original), but as it required system/userspecific configuration files on host machine, which is not guaranteed to exist, I did not keep that change.
  -added requirements file
12. Furthermore, a custom requirements folder and requirements file was created to  accomondate for different requirements in the local and the docker variant (original also did not have any kind of requirements.txt)
13. Lastly, overfitting will be prevented by checking performance at checkpoints and using the best one in case it performs better  (better precision) than the final model. The data are split in train and test data and the evaluation is obviously done with the test data every few epochs. 

Besides the code differences a lot of additional setup was required to get the program to work in windows wsl. 

# Running on Windows (using WSL)
The main issue concerning the use of tensorflow on a windows operating system is, that tensorflow only supports gpu usage for fast training in windows until version 2.10 as described here https://www.tensorflow.org/install/pip#windows-native. To circumvent that, I used Windows WSL2 (´Linux subsystem in windows) as it supports the newest tensorflow version. 
As GPU usage can speed up model training by a major degree this guide explains the entire process of setting the project up in windows WSL. 

## What is Windows WSL
Windows WSL is a Linux subsystem that also allows you to access those files from the windows operating system, depending on the situation a major advantage. 

## Dependencies
For the Installation of the dependencies I largely followed the official guide: https://www.tensorflow.org/install/pip#windows-wsl2

## Installing on Windows WSL
### Installing WSL if not already there
see options: ```wsl --list --online```
install desired version ```wsl --install -d <DistroName>``` (best chose Ubuntu 22 for Python3.10 or Ubuntu 24 for python3.12) 

