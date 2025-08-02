# Fire Detection with Detectron2
This is a compilation of scripts to train and evaluate Mask R-CNN model with detectron2 in detecting fire. There's two scripts that can be used to train and see the model predictions.

## ```train_net.py```
This script is used to train Mask R-CNN model using detectron2. To use this script, you need to provide two command line arguments: ```config-file``` and ```dataset-dir```.

```config-file``` argument contain path to one of the config file in [configs](configs) folder. Currently there's 2 configs for 2 different model, [Mask R-CNN ResNet 50 + FPN](configs/mask_rcnn_R_50_FPN_3x.yaml) and [Mask R-CNN ResNet 101 + FPN](configs/mask_rcnn_R_101_FPN_3x.yaml). You can choose one of these configs for your model or create your own config for detectron2 model. You can see instruction to create your own config in [detectron2](https://github.com/facebookresearch/detectron2) github page.

```dataset-dir``` argument contain path to dataset folder. The dataset folder must have ```train``` folder that have train images and ```valid``` folder that have validation images. In both of ```train``` and ```valid``` folder, there's must be images and ```annotation.json``` that contain annotations for each image in COCO format. For more information about dataset format, you can see [here](https://cocodataset.org/#home).

## ```predictions.py```
You can use this script to see model predictions from webcam or images and video inputs. There's several command line arguments in this script, which is:

1. ```config-file```: path to config file.
2. ```weights```: path to weights file.
3. ```confidence-threshold```: confidence threshold for model prediction.
4. ```webcam```: model takes inputs from webcam.
5. ```video-input```: path to video input.
6. ```inputs```: path to image inputs folder.
7. ```output```: path to output folder.

You can only choose one of ```webcam```, ```video-input```. and ```inputs``` at one time. If you use ```video-input``` or ```inputs```, you must provide ```output``` argument too.

## ```validation_loss_hook.py```
Containing validation utilities for ```train_net.py```.

## ```runtime.py```
Containing various utilities for ```predictions.py```.
