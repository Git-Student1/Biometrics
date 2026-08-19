# Siamese Face Recognition Project


<!-- TOC -->
* [Siamese Face Recognition Project](#siamese-face-recognition-project)
  * [System Requirements](#system-requirements)
  * [About](#about)
  * [Getting started](#getting-started)
    * [As a Docker container](#as-a-docker-container)
    * [As source code](#as-source-code)
      * [1. Setup Git Repo](#1-setup-git-repo)
      * [2. Create venv with dependencies](#2-create-venv-with-dependencies)
      * [3. Add training images](#3-add-training-images)
      * [4. If you want to use an NVIDEA GPU for training](#4-if-you-want-to-use-an-nvidea-gpu-for-training)
        * [4.1 Check of the GPU is recognized:](#41-check-of-the-gpu-is-recognized)
        * [4.2 When GPU is not recognized:](#42-when-gpu-is-not-recognized)
      * [Start program](#start-program)
    * [How the program works](#how-the-program-works)
    * [Create docker image](#create-docker-image-)
  * [Running on Windows (using WSL)](#running-on-windows-using-wsl)
    * [What is Windows WSL](#what-is-windows-wsl)
    * [Dependencies](#dependencies)
    * [Installing on Windows WSL](#installing-on-windows-wsl)
      * [Installing WSL if not already there](#installing-wsl-if-not-already-there)
      * [Expose camera to wsl](#expose-camera-to-wsl)
      * [Check if WSL2 kernel includes webcam/V4L2/UVC drivers](#check-if-wsl2-kernel-includes-webcamv4l2uvc-drivers)
      * [Compose Kernel in Linux Subsystem (so that the kamera cannot just be seen but also used)](#compose-kernel-in-linux-subsystem-so-that-the-kamera-cannot-just-be-seen-but-also-used)
        * [1. in WSL - compose kernal with correct config](#1-in-wsl---compose-kernal-with-correct-config-)
          * [change config:](#change-config-)
        * [2. in windows - say that the new wsl-kernel should be used :](#2-in-windows---say-that-the-new-wsl-kernel-should-be-used-)
    * [Once camera is available](#once-camera-is-available)
    * [Docker Problems](#docker-problems)
  * [Full List of code differences to @nicknocknack's version](#full-list-of-code-differences-to-nicknocknacks-version)
    * [Setup changes](#setup-changes)
    * [New Features](#new-features)
    * [Improvements to Existing Code and Features](#improvements-to-existing-code-and-features)
    * [Refactorings](#refactorings)
    * [Attempts](#attempts)
    * [Docker](#docker)
  * [Code Design](#code-design)
  * [Architecture](#architecture)
  * [Stopping Criteria](#stopping-criteria)
  * [Full Experimental Setup](#full-experimental-setup)
  * [Experimental Results](#experimental-results)
    * [With dropout 0.3, learning rate 0.0001 (siamesemodelv7.keras):](#with-dropout-03-learning-rate-00001-siamesemodelv7keras)
    * [With dropout 0.5, learning rate 0.0001(siamesemodelv8.keras)](#with-dropout-05-learning-rate-00001siamesemodelv8keras)
    * [Verification and identification (using model siamesemodelv7.keras)](#verification-and-identification-using-model-siamesemodelv7keras)
    * [Learnings](#learnings)
<!-- TOC -->


## System Requirements
- Linux OS (preferably Ubuntu)
- (Or Windows 11 OS, although much harder to set up. A description for windows is further below)
- Having a camera connected to the device 
- python version: 3.10-3.13



## About
This is the backend part of the program. You can find the frontend for this project here: https://github.com/Git-Student1/Biometrics_Frontend


The code lets you train a face-recognition model and use it for verification and identification. You can use a trained model for verification and identification of cases not seen by the model during training making it exceptionally flexible. 

The program is optimized for computers with an nvidea graphics card but it can also be run without, using the cpu (although much lower).

Depending on the use-cases false-positives or false-negatives can be worse. In the case of a unlocking a screen you face id false positives would be worse. The accommodate that example the programs favors precision over recall. 

This project was set up using the paper "Siamese Neural Networks for One-shot Image Recognition"(by Gregory Koch, Richard Zemel and Ruslan Salakhutdinov) and nicknocknacks face verification project and tutorial (https://github.com/nicknochnack/FaceRecognition/tree/main) as a reference.

I switched from a jupyter-notebook to python files as the python-opencv imshow does not work in WSL together with a jupyter kernal, causing the program to crash without error.   
I also changed this part to be a server used by a fronted to improve usability and visualizations for the user. 



## Getting started
### As a Docker container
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
  -e XAUTHORITY=/tmp/.Xauthority \
  -v "${XAUTHORITY:-$HOME/.Xauthority}:/tmp/.Xauthority:ro" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /mnt/wslg:/mnt/wslg \
  maehl/face_recognition
```

HINT: In case you want to copy the trained model somewhere else you will need to extract it manually, 
as there is currently no export function provided by the program. 
In that case it might be better to run the code further below. 

### As source code

#### 1. Setup Git Repo
Clone git repo to the desired location.

#### 2. Create venv with dependencies
In the console navigate into the Biometrics folder and run:
```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
#in case pip install does not work try this first: sudo apt install python3-pip
pip install -r requirements/local.txt
sudo apt-get install python3-tk 
```

#### 3. Add training images
1. Download the training dataset from here: https://www.kaggle.com/datasets/atulanandjha/lfwpeople (contains 13233 images), or download a similary structured one.
2. Extract/Unzip the zip into the Biometrics folder. 
3. Afterwards convert the tar into a folder that should be called "lfw_funneled". In that folder should be more folders with images of different people.

![img_1.png](assets/img_1.png)

- For the mentioned unzipped dataset you can use the following:
```bash
tar -xf lfw-funneled.tgz
```

#### 4. If you want to use an NVIDEA GPU for training
##### 4.1 Check of the GPU is recognized:

**Inside wsl and with venv activated**
```bash 
source  venv/bin/activate
python3 -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

##### 4.2 When GPU is not recognized:
```bash 
source  venv/bin/activate
echo $LD_LIBRARY_PATH
``` 
This gave me nothing -> So we need to tell Linux's dynamic linker where to find the CUDA/cuDNN .so libraries that TensorFlow needs by running the following:

```bash 
source  venv/bin/activate
cat >> "$VIRTUAL_ENV/bin/activate" <<'EOF'
# TensorFlow CUDA libraries from pip-installed nvidia packages
python_version="$(
  "$VIRTUAL_ENV/bin/python" -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")'
)"
nvidia_path="${VIRTUAL_ENV}/lib/${python_version}/site-packages/nvidia"

export LD_LIBRARY_PATH="${nvidia_path}/cublas/lib:${nvidia_path}/cuda_runtime/lib:${nvidia_path}/cudnn/lib:${nvidia_path}/cufft/lib:${nvidia_path}/curand/lib:${nvidia_path}/cusolver/lib:${nvidia_path}/cusparse/lib:${nvidia_path}/nccl/lib:${nvidia_path}/nvjitlink/lib:${LD_LIBRARY_PATH}"
EOF
```


#### Start program
```bash
uvicorn src.main:app
```
HINT: If you see an iamge like that during verification or identification, ignore it, it will disappear on its own, when the program is ready.

![img.png](assets/img.png)

### How the program works

This program acts as a backend. After you successfully started the program you also need to start the frontend which you can find here https://github.com/Git-Student1/Biometrics_Frontend

**Usage Hints:**

The negative images are loaded from the ```lfw-funneled.tgz```.

If you select a folder of images during positive image collection OR verification/identification they already need to be the correct size (250x250). 
You can also try images with other formats but it might not work as intended.


### Create docker image 
HINT: not required if you already have the image, also requires setup as described in "Running code files"
```bash 
docker build -t face_recognition .
```




## Running on Windows (using WSL)
The main issue concerning the use of tensorflow on a windows operating system is, that tensorflow only supports gpu usage for fast training in windows until version 2.10 as described here https://www.tensorflow.org/install/pip#windows-native. 
To circumvent that, I used Windows WSL2 (´Linux subsystem in windows) as it supports the newest tensorflow version. 
As GPU usage can speed up model training by a major degree this guide explains the entire process of setting the project up in windows WSL. 

This process was very difficult and time intensive to set up. Even this documentation proceed at your own (time-)risk. This guide should make it much more manageable though.

### What is Windows WSL
Windows WSL is a Linux subsystem that also allows you to access those files from the windows operating system, depending on the situation a major advantage. 
So you can for example open PyCharm in windows to change the files in the wsl distributions file system and execute the code directly inside of that linux OS.  That way you do not have to setup pycharm and other development tools in another operating system
(To prevent the libraries in Pycharm to be marked red and link the venv you may need the pro version for wsl support though. You could also switch to another IDE)

### Dependencies
For the Installation of the dependencies I largely followed the official guide: https://www.tensorflow.org/install/pip#windows-wsl2

### Installing on Windows WSL
#### Installing WSL if not already there
1. see wsl operating system options: ```wsl --list --online```
2. install desired distribution ```wsl --install -d <DistroName>``` (best chose Ubuntu 22 for Python3.10 or Ubuntu 24 for python3.12) 

#### Expose camera to wsl

install usbipd if it in not already installed
follow this guide: https://devblogs.microsoft.com/commandline/connecting-usb-devices-to-wsl/?utm_source=chatgpt.com In the powershell console:
```powershell
# install usbipd using
winget install --interactive --exact dorssel.usbipd-win
```

Open powershell in a new window:
```powershell
# look for BUSID of camera 
usbipd list
```

```powershell
# expose caemra to wsl
usbipd bind --busid <BUSID>
usbipd attach --wsl  --busid <BUSID>
```

#### Check if WSL2 kernel includes webcam/V4L2/UVC drivers
in wsl console:
```bash
lsusb
ls /dev/video*
```
If lsusb shows the camera but /dev/video* still does not exist, then the camera is attached, but the WSL kernel does not expose it as a V4L2 camera.

You may also check the wsl version in powershell to verify that there is no V4L2 integration. 



#### Compose Kernel in Linux Subsystem (so that the kamera cannot just be seen but also used)
First we need to compose a new wsl kernel in the wsl OS (or another linux system).
Then we need to make Windows use our new kernel istead of the old one. 

##### 1. in WSL - compose kernal with correct config 

IMPORTANT: check current wsl version in windows. You need to create a differently configurated kernel with the SAME wsl kernel version. If you don't, you  will have trouble with docker later on as it uses the same kernel.
```powershell 
wsl uname -r
```

```bash
sudo apt update
sudo apt install build-essential flex bison dwarves libssl-dev libelf-dev bc git
git clone https://github.com/microsoft/WSL2-Linux-Kernel.git
cd WSL2-Linux-Kernel
git checkout <version of current wsl>
cp Microsoft/config-wsl .config
```
Now we want to make the kernel allow the use easy use of USB Kamreas
###### change config: 
**Goal:** 

You can see the config like this:  ```make menuconfig```
In same folder you can use "make menuconfig" to view the config.
(Don't manually change anything, as that might take far too long. We will do that quicker with code commands in a second.)

We need the config to have:

Device Drivers → Multimedia support → Media drivers → Media USB Adapters → USB Video Class (UVC) **<- this should have a star (meaning built-in ->  makes camera usage easier)** 

**Process:** 
```bash
scripts/config --enable USB_SUPPORT
scripts/config --enable USB_COMMON
scripts/config --enable USB
scripts/config --enable USBIP_CORE
scripts/config --enable USBIP_VHCI_HCD
scripts/config --enable USBIP_VHCI_HC_PORTS
scripts/config --enable MEDIA_SUPPORT
scripts/config --enable MEDIA_SUPPORT_FILTER
scripts/config --enable MEDIA_CAMERA_SUPPORT
scripts/config --enable MEDIA_USB_SUPPORT
scripts/config --enable VIDEO_DEV
scripts/config --enable VIDEO_V4L2
scripts/config --enable USB_VIDEO_CLASS
scripts/config --enable USB_VIDEO_CLASS_INPUT_EVDEV
scripts/config --enable VIDEOBUF2_CORE
scripts/config --enable VIDEOBUF2_V4L2
scripts/config --enable VIDEOBUF2_MEMOPS
scripts/config --enable VIDEOBUF2_VMALLOC

#update config
make olddefconfig

#check success
grep -E "CONFIG_MEDIA_SUPPORT|CONFIG_MEDIA_CAMERA_SUPPORT|CONFIG_VIDEO_DEV|CONFIG_VIDEO_V4L2|CONFIG_MEDIA_USB_SUPPORT|CONFIG_USB_VIDEO_CLASS|CONFIG_VIDEOBUF2" .config

#compose
make -j$(nproc)


#copy to windows
cp arch/x86/boot/bzImage /mnt/c/Users/YOUR_WINDOWS_USERNAME/wsl-kernel-uvc
```

##### 2. in windows - say that the new wsl-kernel should be used :
add or modify .wslconfig:
```notepad
[wsl2]
kernel=C:\\Users\\<YourWindowsUsername>\\wsl-kernel-uvc
```

```powershell
wsl --shutdown
usbipd list
```

Allow user access to camera:

```bash
sudo apt install v4l-utils
v4l2-ctl --list-devices
sudo usermod -aG video $USER
```
Install other dependencies for open-cv (for camera usage)
```bash
sudo apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    python-is-python3 \
    python3-tk \
    libxcb-xinerama0 \
    libxcb-cursor0 \
    libxkbcommon-x11-0 \
    libxrender1 \
    libxi6 \
    libxext6 \
    libsm6 \
    libgl1 \
    libglib2.0-0 \
    v4l-utils
```

Finally check if it worked:

1. [Expose camera to wsl](#Expose-camera-to-wsl)
2. [Check if WSL2 kernel includes webcam/V4L2/UVC drivers](#Check-if-WSL2-kernel-includes-webcamV4L2UVC-drivers)



### Once camera is available

Look at how to run the code further up.


### Docker Problems
**1. When docker is crashing after installing new wsl kernel...**

...make sure you have the same version as the previous default wsl kernel. See above explanation of how to check it and set it up correctly. 

Why this happens: Docker uses the wsl kernel in windows. 

**2. When docker commands do not work after kernel switch** 

In the wsl distribution check ```docker context ls```.
First try to use default: ```docker context use default```, if docker commands do not work, use the other one



## Full List of code differences to @nicknocknack's version

This program is also much less linear compared to the original version as many user interactions were added (for example loading images from specific folders), making the program much more dynamic and more user-friendly.
### Setup changes
1. The project was converted from a Jupyter Notebook into a regular Python project.
This was necessary to support execution under WSL on Windows, because OpenCV's imshow() function does not work reliably when used with a Jupyter kernel under WSL and may cause the kernel to crash without displaying an error.
1. The project was upgraded from Python 3.7 to newer Python versions, including Python 3.10–3.13, to improve maintainability and compatibility with current dependencies.

### Problems the new project solves (compared to nicknocknack's version)
1. How to train the model with positive images of different people?
2. How to prevent learning of background as true, when training with images of different people with the same background? (e.g. for a model always used in same setting like in a lab or with a stationary computer)
3. How to do verification for multiple people without needing to change all the images in a specific folder? 
4. How to prevent overfitting during model training? -> early stopping
5. How to use images from a different source without having to copy-paste them in a specific folder?
6. How to save multiple models without having to change their name to prevent overwriting?
7. How to load a model from a list of previously trained ones without having to edit the code?

The specific changes made for these changes are contained in "New features" and "Improvements to Existing Code and Features"

### New Features
1. Added versioning for saved models, including the option to select and load a specific previously trained model.
1. Added additional user interaction:
- Users can select and load a previously saved model without toughing the code or the folder structure.
- Users can either load existing images from a folder of their choice or capture new images using a camera.
3. Added identification functionality. The original implementation only supported verification.
1. Added an option to install or load all required libraries and dependencies.
1. Created a custom requirements structure with separate requirements files to accommodate differences between the local and Docker environments. The original project did not include a requirements.txt file or an equivalent dependency-management setup.
1. Added a model performance report after over the training course after completion

### Improvements to Existing Code and Features
1. Added a workflow that allows users to load an existing trained model before starting a new training process. 
This avoids unnecessary code execution and reduces waiting time when retraining is not required.
1. Improved protection against overfitting by evaluating model performance at checkpoints during training. 
Training and test data are separated, and the model is evaluated on the test dataset every few epochs. 
If a checkpoint performs better than the final model according to the selected evaluation metric, the better-performing checkpoint is used.
1. Added cross-referencing between positive and anchor images to reduce the risk of the model overfitting to similar backgrounds instead of learning the relevant facial features.
1. Added error handling and user feedback for several scenarios, including:
- The camera is unavailable or cannot be accessed.
- The user enters invalid input while selecting models or other interaction options.
- Required files, folders, or resources are unavailable.
5. Added dropout layers to the model to help reduce overfitting, based on a suggestion from Igor.
1. Adjusted convolutional-layer parameters to match the intended architecture and improve training efficiency, based on a suggestion from Justin.


### Refactorings
Several refactorings were performed to improve code quality, maintainability, and extensibility:
- Removal of multiple code dublications for better maintainability and extendability (like camera-user interaction: pos/anc image creation & image taking for verification).
- Moved constants to top of the file as field values so that they are easier to find and modify.

### Attempts
I also tried to use CTKFileDialog to improve user experience, while selecting folders, compared to tk.filedialog (also not in the original project), 
but as it required system/userspecific configuration files on host machine, which is not guaranteed to exist, I did not keep that change.


### Docker
1. Added docker file for building a docker image from the source code and uploaded a built face recognition docker image to docker hub. 

Besides the code differences a lot of additional setup was required to get the program to work in windows wsl. 



## Code Design
The code consists of two files:
- Biometrics.py - containing the code for data loading, preprocessing and user interaction. Important parameters can be found at the top of the file for easy adjustment. 
- FaceRecognitionModel.py - containing the model, its training and evaluation, and the model saving and loading. 

## Architecture
I mostly followed the architecture specified in the paper -  I added an additional dropout layer before the dense layer to prevent overfitting. I use the ADAM optimizer because of its popularity. 

**Dimensions or the embedding layer** (the CNN part of the model):

| Layer | Input Size                                             | Filters | Kernel | Maxpooling                | Activation Function |
|-------|--------------------------------------------------------|---------|--------|---------------------------|---------------------|
| 1     | 100x100. Reshaped from 250x250 to adhere to the paper. | 64      | 10x10  | Yes, Stride of 2 per axis | ReLU                |
| 2     | 64 channels of 46x46                                   | 128     | 7x7    | Yes, Stride of 2 per axis | ReLU                |
| 3     | 128 channels of 20x20                                  | 128     | 4x4    | Yes, Stride of 2 per axis | ReLU                |
| 4     | 128 channels of 9x9                                    | 256     | 4x4    | No                        | ReLU                |
| 5     | Flattening Layer                                       | -       | -      | No                        | -                   |
| 6     | Dropout Layer with a dropout rate of 0.3               | -       | -      | No                        | -                   |
| 7     | 4096x1 Fully connected feature layer                   | -       | -      | No                        | Sigmoid             |

The ReLU activation function is used as it is computationally efficient activation function reducing the training time to a minimum. 
Total params: 38,960,448 (148.62 MB)
Trainable params: 38,960,448 (148.62 MB)
Non-trainable params: 0 (0.00 B)

**Dimensions of the entire model:**

| Layer (type)                  | Output Shape              |         Param # | Connected to             |
|-------------------------------|---------------------------|-----------------|--------------------------|
| input_img (InputLayer)        | (None, 100, 100, 3)       |               0 | -                        |
| embedding (Functional)        | (None, 4096)              |      38,960,448 | input_img[0][0]          |
| l1_dist (L1Dist)              | (1, None, 4096)           |               0 | embedding[0][0]          |
| dense_1 (Dense)               | (1, None, 1)              |           4,097 | l1_dist[0][0]            |
 
Total params: 38,964,545 (148.64 MB)
 Trainable params: 38,964,545 (148.64 MB)
 Non-trainable params: 0 (0.00 B)



## Stopping Criteria
To prevent overfitting I added early-stopping by evaluating the model every 2 epochs using the test dataset and the precision and recall metric and stops if there was no improvement for 6 epochs. 
Important to note here is that I do not use the training dataset for evaluation as that might not detect when overfitting occurs.

## Full Experimental Setup
- Batch size: 16
- Epochs: 50  (A number that is too big does not matter because of early-stopping.)
- Stopping criteria: 6 epochs without improvement.
- Optimiser: ADAM
- Learning rate:  0.0001

## Experimental Results
With the following amount of pairs:
- positives (of three people):  1108
- negatives (only from dataset (lfw_funneled)): 13233
- negatives (with cross combining of positives): 15552


### With dropout 0.3, learning rate 0.0001 (siamesemodelv7.keras):

While is is the best training run I do not have a metric for that. I added the model to the git repo and the docker container. It seems that it was lick that the model tured outlike this. Maybe with enough repetitions of the training it will happen again. 

- Epoch 2/50 - 18/50
- Recall: 0.0,  Precision: 0.0
- FalseNegatives: 332.0,   FalsePositives: 0.0
- TrueNegatives: 4666.0,   TruePositives: 0.0


- Convergence at Epoch 44/50
- Recall: 0.99698794,  Precision: 1.0
- FalseNegatives: 1.0,   FalsePositives: 0.0
- TrueNegatives: 4666.0,   TruePositives: 331.0

### With dropout 0.5, learning rate 0.0001(siamesemodelv8.keras)
Epoch:50
Recall: 0.0 Precision: 0.0
FalseNegatives: 332.0  FalsePositives: 0.0
TrueNegatives: 4666.0  TruePositives: 0.0

![img_4.png](assets/img_4.png)


### Verification and identification (using model siamesemodelv7.keras)
Testing under new setting/background with 3 different people:

- Identification Person 1: 1/3 correct, 2/3 None
- Verification Person 1: 3/3 correct with person, 3/3 correctly identified as not the person
- Identification Person 2: 1/3 correct, 2/3 None
- Verrification Person 2: 2/3 correct with person, 3/3 correctly identified as not the person
- Identification Person 3:  3/3 false
- Verrification Person 3: 3/3 correct with person, 3/3 correctly identified as not the person

**Summary:**

identification
- False positives: 3/9
- None: 4/9
- Correct: 2/9

verification:
- False Positives: 0/9
- False Negatives: 1/9
- True Positives: 8/9
- True Negatives 9/9


For identification the thresholds might have to be adjusted. 

However, verifications to work pretty well with that model.

### Learnings
The imbalanced classes cause problems and prevent the system to converge towards predictions. Instead it simply guesses that everything is not a match. 
So I added .repeat() to the positive dataset, taking the same about of the positive pairs as there are negative pairs. 


A balanced dataset caused a much higher recall and precision as the model was not only just rejecting the comparison:

![img_5.png](assets/img_5.png)
![img_6.png](assets/img_6.png)

Still even this cannot compare to model `siamesemodelv7.keras`, the best run so far. 



