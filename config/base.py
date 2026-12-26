# settings shared by all configurations
seed = 1

data = dict(
    data_root='./data',
    partial=False,      # True for the partial views, False for the full shapes
)

training_cfg = dict(
    batch_size=16,
    epoch=200,
    # texts of the classes in the dataset, in the order of their labels
    train_affordance=['grasp', 'contain', 'lift', 'openable', 'layable', 'sittable', 'support', 'wrap_grasp', 'pourable',
                      'move', 'displaY', 'pushable', 'pull', 'listen', 'wear', 'press', 'cut', 'stab', 'none'],
    # new texts for the same classes, which are not used in training
    open_vocab_affordance=['grab', 'accommodate', 'raise', 'unlock', 'rest', 'take a seat', 'bear', 'wrap', 'pour',
                           'reposition', 'demonstrate', 'push', 'drag', 'hear', 'clothe', 'thumb', 'slice', 'jab', 'none'],
)
