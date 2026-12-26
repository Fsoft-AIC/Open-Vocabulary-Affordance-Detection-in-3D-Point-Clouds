import torch
from torch.optim import SGD, Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, MultiStepLR, StepLR

from dataset import AffordNetDataset
from models import OpenAD_DGCNN, OpenAD_PN2

model_pool = {
    'openad_pn2': OpenAD_PN2,
    'openad_dgcnn': OpenAD_DGCNN,
}

optimizer_pool = {
    'sgd': SGD,
    'adam': Adam,
}

scheduler_pool = {
    'step': StepLR,
    'cos': CosineAnnealingLR,
    'lr_lambda': LambdaLR,
    'multi_step': MultiStepLR,
}


def build_model(cfg, checkpoint=None):
    """Build the model from the configuration, and load the weights of a checkpoint if it is given."""
    model_info = dict(cfg.model)
    model = model_pool[model_info.pop('type')](**model_info).cuda()
    if checkpoint is not None:
        print("Loading checkpoint....")
        model.load_state_dict(torch.load(checkpoint))
    return model


def build_dataset(cfg, split):
    """Build the "train" or "val" split of the dataset."""
    return AffordNetDataset(split=split, **cfg.data)


def build_optimizer(cfg, model):
    """Build the optimizer and the learning rate scheduler."""
    optimizer_info = dict(cfg.optimizer)
    optimizer = optimizer_pool[optimizer_info.pop('type')](model.parameters(), fused=True, **optimizer_info)
    scheduler_info = dict(cfg.scheduler)
    scheduler = scheduler_pool[scheduler_info.pop('type')](optimizer, **scheduler_info)
    return optimizer, scheduler
