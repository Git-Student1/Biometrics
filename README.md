# Installing Dependencies 
The main issue concerning the dependencies is, that tensorflow only supports gpu usage for fast training in windows until version 2.10 as described here https://www.tensorflow.org/install/pip#windows-native. To circumvent that, I used Windows WSL2 (´Linux subsystem in windows) as it supports the newest tensorflow version. 

For the Installation of the dependencies I largely followed the official guide: https://www.tensorflow.org/install/pip#windows-wsl2


## Installing on Windows WSL
### Installing WSL if not already there
see options: ```wsl --list --online```
install desired version ```wsl --install -d <DistroName>``` (I chose Ubuntu 22.04, this Ubuntu version comes with Python 3.10) 

### Open WSL
1 option: open powershell and open a new tab and select the chosen Linux subsystem

### In WSL
python3 -m venv ~/py310_biometrics
source ~/py310_biometrics/bin/activate
python -m pip install --upgrade pip setuptools wheel
python3 -m pip install tensorflow[and-cuda]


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

#### When GPU was not recognised:
```bash 
echo $LD_LIBRARY_PATH
``` 
gave me nothing -> 

So we need to tell Linux's dynamic linker where to find the CUDA/cuDNN .so libraries that TensorFlow needs

Temporary Fix:
```bash 
export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cublas/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cudnn/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cufft/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/curand/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusolver/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusparse/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
```
Permanent Fix
```bash 
cat >> ~/py310_biometrics/bin/activate <<'EOF'

# TensorFlow CUDA libraries from pip-installed nvidia packages
export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cublas/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cudnn/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cufft/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/curand/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusolver/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusparse/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
EOF
```

## Adding venv as jupyter-kernal 
```bash 
python -m ipykernel install --user --name py310_biometrics --display-name "Python 3.10 - Biometrics GPU"
```

## Installing other dependencies
```bash 
sudo apt-get install python3-tk
```