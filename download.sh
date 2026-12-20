#!/bin/bash
# raw datasets + pretrained weights (not included in this folder). Run once from the folder root.
set -e; cd "$(dirname "$0")"; mkdir -p raw data weights
wget -nc -P weights https://download.pytorch.org/models/resnet18-5c106cde.pth   # CUB end-to-end encoder
wget -nc -P weights https://download.pytorch.org/models/resnet50-11ad3fa6.pth   # frozen R50 features (*lf datasets)
cd raw
wget -nc https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz && tar xzf cifar-10-python.tar.gz
wget -nc https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz && tar xzf cifar-100-python.tar.gz
wget -nc https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz && tar xzf CUB_200_2011.tgz
