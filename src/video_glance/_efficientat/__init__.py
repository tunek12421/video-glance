"""MobileNet from EfficientAT (Schmid, Koutini and Widmer, 2023) for tagging sounds with the 527 AudioSet classes.

Copied from https://github.com/fschmid56/EfficientAT (MIT license, see LICENSE), commit a425fdc: models/mn/{model,
block_types, attention_pooling, utils}.py. model.py is itself adapted from torchvision's MobileNetV3 (BSD-3-Clause) and
utils.make_divisible comes from the TensorFlow models repository (Apache-2.0): see THIRD_PARTY_NOTICES.md at the root.

Changes: relative imports, layers.py instead of torchvision and helpers/utils, and get_model no longer prints the
network. Used by video_glance.sounds with the published mn10_as weights (AudioSet mAP 0.471); the weights are not
included in this repository.
"""
