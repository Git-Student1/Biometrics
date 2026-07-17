#https://stackoverflow.com/questions/59681129/setting-specific-python-version-in-docker-file-with-specfic-non-python-base-imag

#Using nvidia/cuda:12.5.1-cudnn-runtime-ubuntu22.04 + tensorflow (11.67GB) is smaller compared to python:3.13-slim-bookworm + tensorflow[and-cuda] (13.75GB)
# but using python:3.13-slim-bookworm does not require you to accept any licence agreements
# -> The real problem here is the size of cuda which apparently cannot really be circumvented by my knowledge
FROM python:3.13-slim-bookworm
LABEL authors="maehl"

#only important when using FROM python<version> + tensorflow[and-cuda]
ARG python_version="python3.13"
ARG nvidia_path="/usr/local/lib/${python_version}/site-packages/nvidia"
ENV LD_LIBRARY_PATH="${nvidia_path}/cublas/lib:${nvidia_path}/cuda_runtime/lib:${nvidia_path}/cudnn/lib:${nvidia_path}/cufft/lib:${nvidia_path}/curand/lib:${nvidia_path}/cusolver/lib:${nvidia_path}/cusparse/lib:${nvidia_path}/nccl/lib:${nvidia_path}/nvjitlink/lib:${LD_LIBRARY_PATH}"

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
#using caching to improve docker iamge creation time for unchanged dependencies by a large abount
RUN  --mount=type=cache,target=/root/.cache/pip pip install -r requirements/docker.txt

# Copy in the source code
COPY data ./data
COPY model ./model
COPY application_data ./application_data
COPY Biometrics.py ./
COPY FaceRecognitionModel.py ./
COPY lfw-funneled.tgz ./

CMD ["python3", "Biometrics.py"]