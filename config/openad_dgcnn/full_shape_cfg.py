_base_ = '../base.py'

work_dir = './log/openad_dgcnn/full_shape'

model = dict(
    type='openad_dgcnn',
    k=40,                   # number of neighbors
    emb_dims=1024,
)

optimizer = dict(
    type='sgd',
    lr=0.1,
    momentum=0.9,
    weight_decay=1e-4,
)

scheduler = dict(
    type='cos',
    T_max=200,
    eta_min=1e-3,
)
