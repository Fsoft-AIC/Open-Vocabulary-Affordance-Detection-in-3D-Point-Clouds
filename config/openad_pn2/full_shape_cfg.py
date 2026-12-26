from utils import StepDecay

_base_ = '../base.py'

work_dir = './log/openad_pn2/full_shape'

model = dict(type='openad_pn2')

optimizer = dict(
    type='adam',
    lr=1e-3,
    betas=(0.9, 0.999),
    eps=1e-08,
    weight_decay=1e-4,
)

scheduler = dict(
    type='lr_lambda',
    lr_lambda=StepDecay(1.0, decay_rate=0.5, step=20, min_value=1e-2),  # factor of the learning rate
)

training_cfg = dict(
    bn_momentum=StepDecay(0.1, decay_rate=0.5, step=20, min_value=1e-2),
)
