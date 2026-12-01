# image based on [pytorch: 2.0, cuda: 11.7, cudnn: 8.0]
FROM pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime

# install system dependencies
RUN apt-get update \
 && apt-get install -y wget tar nano vim git tree g++ \
 && rm -rf /var/lib/apt/lists/*

# install python dependencies
# (NVIDIA DALI is only needed for the GPU ImageNet dataloader, data-gpu=true)
RUN pip install --upgrade pip
RUN pip install --no-cache-dir \
    notebook \
    jupyterlab \
    tqdm \
    requests \
    pyyaml \
    tensorboard \
    matplotlib \
    seaborn \
    pandas \
    scikit-learn
RUN pip install --no-cache-dir --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda110

CMD ["/bin/bash"]
