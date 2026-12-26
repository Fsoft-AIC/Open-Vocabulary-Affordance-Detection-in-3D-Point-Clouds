import random

import numpy as np
import torch


class IOStream:
    """Print to the screen and to a file."""
    def __init__(self, path):
        self.f = open(path, 'a')

    def cprint(self, text):
        print(text)
        self.f.write(text + '\n')
        self.f.flush()


class StepDecay:
    """Multiply a value by `decay_rate` every `step` epochs, but keep it at least `min_value`."""
    def __init__(self, value, decay_rate, step, min_value):
        self.value = value
        self.decay_rate = decay_rate
        self.step = step
        self.min_value = min_value

    def __call__(self, epoch):
        return max(self.value * self.decay_rate ** (epoch // self.step), self.min_value)


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
