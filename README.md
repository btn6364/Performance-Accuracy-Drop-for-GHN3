# Studying Image Classification Degradation in Transfer Learning Settings

## Introduction
This research aims to predict the accuracy drop when training GHN3 on different variations of the ImageNet dataset. The setup involves creating three different datasets:

1. Cutting half the number of images in ImageNet.
2. Cutting half the number of classes in ImageNet.
3. Reducing each image resolution by half in ImageNet.

## Installation

To set up the environment, install the required dependencies using the following commands:

```bash
pip install git+https://github.com/facebookresearch/ppuda.git

pip install git+https://github.com/facebookresearch/ppuda.git --no-deps --upgrade --force-reinstall

pip install torch>=1.12.1 torchvision>=0.13.1  # [optional] update torch in case it's old

pip install huggingface_hub joblib  # to load pretrained GHNs

pip install timm  # [optional] to use fancy optimizers like LAMB
```

## ImageNet Setup
For training and evaluation on ImageNet, you need to set up the dataset as described in the script [scripts/imagenet_setup.sh](scripts/imagenet_setup.sh).

## Experiments

The experiments involve creating and evaluating the following three variations of the ImageNet dataset:
1. Cutting half the number of images in ImageNet. (scripts/reduce_dataset_size.py)
2. Cutting half the number of classes in ImageNet. (scripts/reduce_classes_imagenet.py)
3. Reducing each image resolution by half in ImageNet. (scripts/reduce_image_size.py)

- Training GHN3 using [text](jobs/train_ghn_script_four_gpus_tiny.sh)
- Training ResNet-50 using GHN3 predictions using [text](ghn3/jobs/train_pytorch_four_gpus_tiny.sh)
- Evaluating ResNet-50 using [text](jobs/eval_pytorch_tiny.sh)

## Citation

If you use this work, please cite the following paper:

```bibtex
@inproceedings{knyazev2023canwescale,
  title={Can We Scale Transformers to Predict Parameters of Diverse ImageNet Models?},
  author={Knyazev, Boris and Hwang, Doha and Lacoste-Julien, Simon},
  booktitle={International Conference on Machine Learning},
  year={2023}
}
```



