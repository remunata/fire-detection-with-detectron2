#!/usr/bin/env python3

import argparse
import glob
import os
import time

import cv2
import numpy as np
import tqdm
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.data.detection_utils import read_image
from detectron2.utils.logger import setup_logger

from runtime import PredictionRuntime

# Cheat code for numpy version newer than 1.23.5
np.bool = np.bool_

WINDOW_NAME = "Fire Detection"

setup_logger(name="fvcore")
logger = setup_logger()


def setup_cfg(args):
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.MODEL.WEIGHTS = args.weights
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = args.confidence_threshold
    cfg.freeze()

    MetadataCatalog.get(cfg.DATASETS.TEST[0]).thing_classes = ["fire", "non-fire"]
    return cfg


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-file",
        default=(
            os.environ["CONFIG_FILE"]
            if "CONFIG_FILE" in os.environ
            else "configs/mask_rcnn_R_50_FPN_3x.yaml"
        ),
        metavar="FILE",
        help="Path to config file",
    )
    parser.add_argument(
        "--webcam",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Take inputs from webcam",
    )
    parser.add_argument("--video-input", help="Path to video input")
    parser.add_argument("--inputs", help="Path to image input directory")
    parser.add_argument(
        "--output",
        help="A file or directory to save output visualization",
        default=os.environ["OUTPUT_DIR"] if "OUTPUT_DIR" in os.environ else None,
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Score threshold for predictions",
    )
    parser.add_argument(
        "--weights",
        default=(
            os.environ["WEIGHTS"]
            if "WEIGHTS" in os.environ
            else "outputs/r50_fpn/model_final.pth"
        ),
        metavar="FILE",
        help="Path to model weights",
    )
    return parser


def webcam_predictions(args, runtime):
    cam = cv2.VideoCapture(0)
    for vis in tqdm.tqdm(runtime.run_on_video(cam)):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.imshow(WINDOW_NAME, vis)
        if cv2.waitKey(1) == 27:
            break
    cam.release()
    cv2.destroyAllWindows()


def images_predictions(args, runtime):
    images = glob.glob("{}/*.jpg".format(args.inputs))
    for image in images:
        img = read_image(image, format="BGR")
        start_time = time.time()
        predictions, visualized_output = runtime.run_on_image(img)
        logger.info(
            "{}: {} in {:.2f}s".format(
                image,
                (
                    "detected {} instances".format(len(predictions["instances"]))
                    if "instances" in predictions
                    else "finished"
                ),
                time.time() - start_time,
            )
        )

        if os.path.exists(args.output):
            assert os.path.isdir(args.output), "output must be a directory"
        else:
            os.makedirs(args.output)
        output_fname = os.path.join(args.output, os.path.basename(image))
        visualized_output.save(output_fname)


def video_predictions(args, runtime):
    video = cv2.VideoCapture(args.video_input)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames_per_second = video.get(cv2.CAP_PROP_FPS)
    num_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    basename = os.path.basename(args.video_input)
    codec, file_ext = ("x264", ".mkv")

    if args.output:
        if os.path.isdir(args.output):
            output_fname = os.path.join(args.output, basename)
            output_fname = os.path.splitext(output_fname)[0] + file_ext
        else:
            output_fname = args.output
        assert not os.path.isfile(output_fname), output_fname
        output_file = cv2.VideoWriter(
            filename=output_fname,
            fourcc=cv2.VideoWriter_fourcc(*codec),
            fps=float(frames_per_second),
            frameSize=(width, height),
            isColor=True,
        )
    assert os.path.isfile(args.video_input)
    for vis_frame in tqdm.tqdm(runtime.run_on_video(video), total=num_frames):
        if args.output:
            output_file.write(vis_frame)
        else:
            window_name = "Fire Detection"
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.imshow(basename, vis_frame)
            if cv2.waitKey(1) == 27:
                break
    video.release()
    if args.output:
        output_file.release()
    else:
        cv2.destroyAllWindows()


def main():
    args = get_parser().parse_args()
    logger.info("Arguments: " + str(args))

    cfg = setup_cfg(args)
    runtime = PredictionRuntime(cfg)

    if args.webcam:
        assert args.inputs is None, "Cannot have both --inputs and --webcam"
        assert args.output is None, "--output not supported in --webcam"
        webcam_predictions(args, runtime)
    elif args.inputs:
        assert os.path.isdir(args.inputs), "--inputs is not a directory"
        assert args.output is not None, "--output cannot be None in images mode"
        images_predictions(args, runtime)
    elif args.video_input:
        video_predictions(args, runtime)


if __name__ == "__main__":
    main()
