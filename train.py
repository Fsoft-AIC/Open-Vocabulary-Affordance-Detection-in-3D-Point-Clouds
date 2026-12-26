import argparse
import os
from os.path import join as opj

import torch
from gorilla.config import Config

from utils import IOStream, Trainer, build_dataset, build_model, build_optimizer, set_random_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--config", required=True, help="train config file path")
    parser.add_argument("--work_dir", help="the dir to save logs and models, instead of the one in the config")
    parser.add_argument("--checkpoint", help="the checkpoint to start from")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    os.makedirs(cfg.work_dir, exist_ok=True)
    logger = IOStream(opj(cfg.work_dir, 'run.log'))
    logger.cprint(f'Set seed to {cfg.seed}')
    set_random_seed(cfg.seed)

    model = build_model(cfg, args.checkpoint)
    optimizer, scheduler = build_optimizer(cfg, model)
    torch.compiler.config.recompile_limit = 64     # the schedule of the batch norm momentum needs more than the default of 8
    model.point_features = torch.compile(model.point_features)
    Trainer(cfg, model, build_dataset(cfg, 'train'), build_dataset(cfg, 'val'), optimizer, scheduler, logger).run()
