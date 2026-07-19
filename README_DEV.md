# Installing Dependencies 
The main issue concerning the dependencies is, that tensorflow only supports gpu usage for fast training in windows until version 2.10 as described here https://www.tensorflow.org/install/pip#windows-native. To circumvent that, I used Windows WSL2 (´Linux subsystem in windows) as it supports the newest tensorflow version. 

For the Installation of the dependencies I largely followed the official guide: https://www.tensorflow.org/install/pip#windows-wsl2


## Installing on Windows WSL
### Installing WSL if not already there
see options: ```wsl --list --online```
install desired version ```wsl --install -d <DistroName>``` (I chose Ubuntu 22.04, this Ubuntu version comes with Python 3.10) 

### Open WSL---
1 option: open powershell and open a new tab and select the chosen Linux subsystem

### In WSL
#### Setup jupyter
```bash
sudu apt install jupyter-notebook
sudo apt install jupyter-core
```

#### Setup venv
```bash
python3 -m venv ~/projects/Biometrics/py310_biometrics
source ~/projects/Biometrics/py310_biometrics/bin/activate

python3 -m pip install --upgrade pip
python3 -m pip install --upgrade pip setuptools wheel ipykernel opencv-python matplotlib
python3 -m pip install tensorflow[and-cuda]
```


### Following Nvideas CUDA-Linux-WSL Installatation
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/wsl-ubuntu/x86_64/cuda-wsl-ubuntu.pin
sudo mv cuda-wsl-ubuntu.pin /etc/apt/preferences.d/cuda-repository-pin-600
wget https://developer.download.nvidia.com/compute/cuda/13.3.0/local_installers/cuda-repo-wsl-ubuntu-13-3-local_13.3.0-1_amd64.deb
sudo dpkg -i cuda-repo-wsl-ubuntu-13-3-local_13.3.0-1_amd64.deb
sudo cp /var/cuda-repo-wsl-ubuntu-13-3-local/cuda-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update
sudo apt-get -y install cuda-toolkit-13-3
```

### Using code to see if GPU is recognised: 
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"

#### When GPU not recognised:
```bash 
echo $LD_LIBRARY_PATH
``` 
gave me nothing -> 

So we need to tell Linux's dynamic linker where to find the CUDA/cuDNN .so libraries that TensorFlow needs

Temporary Fix:
```bash 
export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cublas/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cudnn/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cufft/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/curand/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusolver/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusparse/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
```
Permanent Fix (requires temporary fix first)
```bash 
cat >> ./py310_biometrics/bin/activate <<'EOF'

# TensorFlow CUDA libraries from pip-installed nvidia packages
export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cublas/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cudnn/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cufft/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/curand/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusolver/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusparse/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
EOF
```

now check again

## Adding venv as jupyter-kernal 
```bash 
python -m ipykernel install --user --name py310_biometrics --display-name "Python 3.10 - Biometrics GPU"
```

## Installing other dependencies
```bash 
sudo apt-get install python3-tk
```

## Add WSL Kernel that can use Kamera (if current cannot)
In WSL check : ```ls -l /dev/video*```
No directory -> reason it cannot find camera

### check if camera is available in WSL: 
in _wsl_ console run ```lsusb``` 

if you do not see it: follow this guide: https://devblogs.microsoft.com/commandline/connecting-usb-devices-to-wsl/?utm_source=chatgpt.com
In the _powershell_ console: 
- install usbipd using``` winget install --interactive --exact dorssel.usbipd-win```
- Afterwards you can find the busid of the camera using ```usbipd list``` and attach the camera to wsl using ```usbipd attach --wsl --busid <busid>```


### Compose Kernel in Linux Subsystem (so that the kamera cannot just be seen but used)
1. in WSL (compose kernal with correct config):

IMPORTANT: check current wsl version in windows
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
### change config: 
**Goal:** 

config edditable by "make menuconfig" should have this: 
Device Drivers
  Multimedia support
    Media drivers
      Media USB Adapters
        USB Video Class (UVC) <- this should have a star (=means built-in ->  makes camera usage easier) 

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
scripts/config --enable VI8DEO_DEV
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

2. in windows (say that the new wsl-kernel should be used) :
add or modify .wslconfig:
```notepad
[wsl2]
kernel=C:\\Users\\<YourWindowsUsername>\\wsl-kernel-uvc
```

```powershell
wsl --shutdown
usbipd list
```
```powershell
usbipd bind --busid <BUSID>
usbipd attach --wsl  --busid <BUSID>
```

3. in wsl (check if wsl-kernel is used and accepted)
```bash
uname -r
lsusb
ls -l /dev/video*
v4l2-ctl --list-devices
```

# Switch to pycharm for development

## Convert to py file
jupyter nbconvert --to script [YOUR_NOTEBOOK].ipynb


## Transfer from root to user directory (so that python interpreter in wsl venv can be used)
```bash
mkdir -p /home/<user>/projects
cp -r /root/projects/Biometrics /home/<user>/projects/
chown -R eh:eh /home/<user>/projects/Biometrics
```

### Setup new venv
```powershell
wsl -d Ubuntu-22.04 -u eh
```

```bash
cd ~/projects/Biometrics
rm -rf py310_biometrics
```
now steps to create venv again

## In pycharm (requires pro version)
1. select: add new interpreter -> WSL (<- this WSL selection requires Pycharm Pro which is free for students)
2. select the env folder and click on ok/apply
3. red section should appear -> select the already existing interpreter in the env folder



# Docker
## Problems
**1. When docker is crashing after installing new wsl kernel...**

...make sure you have the same version as the previous default wsl kernel. See above explanation of how to check it and set it up correctly. 

**2. When docker commands do not work after kernel switch** 

In the wsl distribution check ```docker context ls```.
First try to use default: ```docker context use default```, if docker commands do not work, use the other one


## create docker image
```docker built -t face_recognition .```



## run docker image 

``` bash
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
  face_recognition
```
