#https://stackoverflow.com/questions/59681129/setting-specific-python-version-in-docker-file-with-specfic-non-python-base-imag

#FROM ubuntu:latest
FROM nvidia/cuda:13.3.0-cudnn-runtime-ubuntu22.04
LABEL authors="Maximilian"


# Install the application dependencies
RUN apt update
RUN apt-get update
RUN apt install  -y  \
    python3 \
    python3-pip \
    python3-venv \
    python-is-python3\
    python3-tk\
    build-essential  \
    flex  \
    bison  \
    dwarves  \
    libssl-dev  \
    libelf-dev bc  \
    libgl1 \
    libglib2.0-0 \
    v4l-utils
RUN rm -rf /var/lib/apt/lists/* # cleans up apt installs list

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy in the source code
#COPY src ./src
COPY data ./data
COPY model ./model
COPY Biometrics.py ./
COPY FaceRecognitionModel.py ./


#RUN echo $LD_LIBRARY_PATH
#RUN export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cublas/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cudnn/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cufft/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/curand/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusolver/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusparse/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
#RUN echo $LD_LIBRARY_PATH

CMD [ "python", "Biometrics.py"]