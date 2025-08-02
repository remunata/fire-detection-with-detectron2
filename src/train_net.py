#!/usr/bin/env python3

import argparse
import os

import numpy as np
from detectron2.config import get_cfg
from detectron2.data import DatasetMapper, build_detection_test_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import (
    DefaultTrainer,
    default_argument_parser,
    default_setup,
    launch,
)
from detectron2.evaluation import COCOEvaluator, DatasetEvaluators

from validation_loss_hook import ValidationLossHook

# Cheat code for numpy version newer than 1.23.5
np.bool = np.bool_


def register_dataset(dataset_dir):
    """
    Register custom fire dataset.
    """
    register_coco_instances(
        "fire_train",
        {},
        os.path.join(dataset_dir, "train/annotation.json"),
        os.path.join(dataset_dir, "train"),
    )
    register_coco_instances(
        "fire_valid",
        {},
        os.path.join(dataset_dir, "valid/annotation.json"),
        os.path.join(dataset_dir, "valid"),
    )


def build_evaluator(cfg, dataset_name, output_folder=None):
    """
    Create evaluator.
    """
    if output_folder is None:
        output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")

    evaluator_list = [COCOEvaluator(dataset_name, output_dir=output_folder)]
    return DatasetEvaluators(evaluator_list)


class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return build_evaluator(cfg, dataset_name, output_folder)

    def build_hooks(self):
        hooks = super().build_hooks()
        hooks.insert(
            -1,
            ValidationLossHook(
                self.model,
                build_detection_test_loader(
                    self.cfg,
                    self.cfg.DATASETS.TEST[0],
                    DatasetMapper(self.cfg, is_train=True),
                ),
            ),
        )
        return hooks


def setup(args):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def main(args):
    cfg = setup(args)
    register_dataset(args.dataset_dir)

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


def invoke_main() -> None:
    parser = default_argument_parser()
    parser.add_argument("--dataset-dir", help="Dataset directory", default="./dataset/")
    args = parser.parse_args()

    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )


if __name__ == "__main__":
    invoke_main()  # pragma: no cover
