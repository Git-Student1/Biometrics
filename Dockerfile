#https://stackoverflow.com/questions/59681129/setting-specific-python-version-in-docker-file-with-specfic-non-python-base-imag

#FROM ubuntu:latest
FROM nvidia/cuda:12.5.1-cudnn-runtime-ubuntu22.04
LABEL authors="Maximilian"


# Install the application dependencies
RUN apt-get update
RUN apt-get install -y --no-install-recommends \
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
RUN rm -rf /var/lib/apt/lists/* # cleans up apt installs list


COPY requirements ./requirements
RUN pip install --no-cache-dir -r requirements/docker.txt

# Copy in the source code
#COPY src ./src

COPY data ./data
COPY model ./model
COPY application_data ./application_data
COPY Biometrics.py ./
COPY FaceRecognitionModel.py ./
COPY lfw-funneled.tgz ./


#RUN echo $LD_LIBRARY_PATH
#RUN export LD_LIBRARY_PATH=$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cublas/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cudnn/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cufft/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/curand/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusolver/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/cusparse/lib:$VIRTUAL_ENV/lib/python3.10/site-packages/nvidia/nccl/lib:$LD_LIBRARY_PATH
#RUN echo $LD_LIBRARY_PATH
CMD ["nvidia-smi"]
CMD [ "python3", "Biometrics.py"]