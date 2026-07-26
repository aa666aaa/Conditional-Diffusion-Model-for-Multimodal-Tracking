# encoding: utf-8
import os

from exps.example.mot.rgbt_guided.yolox_x_diffusion_track_vtmot_person_base import Exp as BaseExp


class Exp(BaseExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.use_depth = False
        self.use_depth_assoc_bias = False
        self.save_best_mot_ckpt = True
