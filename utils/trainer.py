from os.path import join as opj
from time import time

import torch
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from tqdm import tqdm

from .eval import evaluation


class Trainer:
    """Training loop, with an evaluation after each epoch."""
    def __init__(self, cfg, model, train_set, val_set, optimizer, scheduler, logger):
        self.cfg = cfg.training_cfg
        self.work_dir = cfg.work_dir
        self.model = model
        self.train_set = train_set
        self.val_set = val_set
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.logger = logger
        self.weights = train_set.class_weights(len(self.cfg.train_affordance))
        self.best_mIoU = 0.0

    def train_epoch(self, epoch):
        self.model.train()
        if self.cfg.get('bn_momentum'):
            for m in self.model.modules():
                if isinstance(m, _BatchNorm):
                    m.momentum = self.cfg.bn_momentum(epoch)

        start = time()
        total_loss, num_batches = 0.0, len(self.train_set) // self.cfg.batch_size
        batches = self.train_set.batches(self.cfg.batch_size, self.model.sample_points, shuffle=True, drop_last=True)
        for xyz, labels, samples in tqdm(batches, total=num_batches, desc=f'Epoch {epoch}', leave=False):
            self.optimizer.zero_grad()
            loss = F.nll_loss(self.model(xyz, self.cfg.train_affordance, samples), labels, weight=self.weights)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.detach()
        self.scheduler.step()
        self.logger.cprint(f'Epoch {epoch}, loss: {total_loss.item() / num_batches:.4f}, time: {time() - start:.0f} s')

    def evaluate(self, affordances):
        return evaluation(self.model, self.val_set, affordances, self.cfg.batch_size, self.logger.cprint)

    def run(self):
        for epoch in range(self.cfg.epoch):
            self.train_epoch(epoch)
            mIoU = self.evaluate(self.cfg.train_affordance)
            self.evaluate(self.cfg.open_vocab_affordance)   # only to monitor it
            if mIoU >= self.best_mIoU:
                self.best_mIoU = mIoU
                self.logger.cprint(f'Saving model...... Best mIoU: {mIoU:.4f}')
                torch.save(self.model.state_dict(), opj(self.work_dir, 'best_model.t7'))
            torch.save(self.model.state_dict(), opj(self.work_dir, 'current_model.t7'))
