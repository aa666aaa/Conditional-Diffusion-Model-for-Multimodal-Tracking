# encoding: utf-8
import os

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
        self.save_best_mot_ckpt = True
