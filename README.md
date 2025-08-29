# ADDR: ADDR Network

## Introduction

This is implementation of ADDR——Anomaly Detection and Distortion Restoration net in pytorch. 

## Environment

* Ubuntu 18.04 LTS
* Python 3.7.9
* PyTorch 1.7.0
* CUDA 10.1.243

**Hint**: Don't compile on Windows platform.

As for other modules, please install by:

```shell
pip install -r requirements.txt
```

## Training

In order to train the model, please use script:

```shell
python train.py --exp_name DPCR --lr 0.0001 --epochs 400 --batch_size 32 --coarse_loss cd --num_workers 8
```


## Pretrained Model

The pretrained model is in `checkpoint/`.

## Results

I trained the model on Nvidia GPU RTX TITAN with L1 Chamfer Distance for 400 epochs with initial learning rate 0.0001.

