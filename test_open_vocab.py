import argparse

from gorilla.config import Config

from utils import build_dataset, build_model, evaluation, set_random_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Test a model on the affordance texts of the training and on new texts")
    parser.add_argument("--config", required=True, help="config file path")
    parser.add_argument("--checkpoint", required=True, help="path to the trained model")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = Config.fromfile(args.config)
    model = build_model(cfg, args.checkpoint)
    dataset = build_dataset(cfg, 'val')
    for name in ['train_affordance', 'open_vocab_affordance']:
        print(f'------- {name} -------')
        set_random_seed(cfg.seed)
        evaluation(model, dataset, cfg.training_cfg[name])
