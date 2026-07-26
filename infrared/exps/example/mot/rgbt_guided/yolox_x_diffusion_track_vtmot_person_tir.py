# encoding: utf-8
import os

from torch.optim import AdamW

from exps.example.mot.rgbt_guided.yolox_x_diffusion_track_vtmot_person_base import Exp as BaseExp


class Exp(BaseExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.use_depth = True
        self.use_depth_assoc_bias = False
        self.depth_adapter_type = "multiscale"
        self.depth_cond_drop_prob = 0.0
        self.depth_zero_prob = 0.0
        self.depth_random_prob = 0.0
        self.depth_shuffle_prob = 0.0
        self.ema = False
        self.max_epoch = 20
        self.no_aug_epochs = 5
        self.eval_interval = 1
        self.save_best_mot_ckpt = True

    def get_optimizer(self, batch_size):
        if getattr(self, "model", None) is None:
            self.get_model()

        self.freeze_trainable_params()
        lr = 2.5e-05
        weight_decay = 0.0001
        self.optimizer = AdamW(self.model.depth_adapter.parameters(), lr=lr, weight_decay=weight_decay)
        return self.optimizer

    def freeze_trainable_params(self):
        if getattr(self, "model", None) is None:
            self.get_model()
        if self.model.depth_adapter is None:
            raise RuntimeError("VT-MOT TIR condition training requires use_depth=True.")

        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.depth_adapter.parameters():
            param.requires_grad = True
