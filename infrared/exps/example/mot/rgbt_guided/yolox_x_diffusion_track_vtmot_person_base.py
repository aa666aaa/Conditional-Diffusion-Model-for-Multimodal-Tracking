# encoding: utf-8
import os
import torch
import torch.distributed as dist

from yolox.data import get_yolox_datadir

from exps.example.mot.yolox_x_diffusion_track_mot17_ablation import Exp as MOT17Exp


class Exp(MOT17Exp):
    def __init__(self):
        super(Exp, self).__init__()
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.num_classes = 1
        self.train_ann = "train.json"
        self.val_ann = "val.json"
        self.input_size = (800, 1440)
        self.test_size = (800, 1440)
        self.max_epoch = 20
        self.no_aug_epochs = 5
        self.eval_interval = 1
        self.print_interval = 20
        self.data_num_workers = 4
        self.num_proposals = 500
        self.enable_mixup = True
        self.eval_mot_metrics = True
        self.save_latest_ckpt = True
        self.save_epoch_ckpt = False
        self.save_best_ckpt = False
        self.save_best_mot_ckpt = True
        self.disable_depth_at_eval = False
        self.vtmot_root = os.path.join(get_yolox_datadir(), "vt_person_mot")
        self.tir_root = os.path.join(os.path.dirname(get_yolox_datadir()), "datasets_tir", "vt_person_mot")
        self.mot_gt_root = os.path.join(self.vtmot_root, "val")

    def get_data_loader(self, batch_size, is_distributed, no_aug=False):
        from yolox.data import (
            MOTDataset,
            TrainTransform,
            YoloBatchSampler,
            DataLoader,
            InfiniteSampler,
            DiffusionMosaicDetection,
            DiffusionTrainTransform,
        )

        dataset = MOTDataset(
            data_dir=self.vtmot_root,
            json_file=self.train_ann,
            name="train",
            img_size=self.input_size,
            depth_root=self.tir_root,
            return_depth=getattr(self, "use_depth", False),
            preproc=TrainTransform(
                rgb_means=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                max_labels=500,
            ),
        )

        dataset = DiffusionMosaicDetection(
            dataset,
            mosaic=not no_aug,
            img_size=self.input_size,
            preproc=DiffusionTrainTransform(
                rgb_means=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                max_labels=1000,
            ),
            degrees=self.degrees,
            translate=self.translate,
            scale=self.scale,
            shear=self.shear,
            perspective=self.perspective,
            enable_mixup=self.enable_mixup,
        )

        self.dataset = dataset
        if is_distributed:
            batch_size = batch_size // dist.get_world_size()

        sampler = InfiniteSampler(len(self.dataset), seed=self.seed if self.seed else 0)
        batch_sampler = YoloBatchSampler(
            sampler=sampler,
            batch_size=batch_size,
            drop_last=False,
            input_dimension=self.input_size,
            mosaic=not no_aug,
        )
        dataloader_kwargs = {"num_workers": self.data_num_workers, "pin_memory": True}
        dataloader_kwargs["batch_sampler"] = batch_sampler
        return DataLoader(self.dataset, **dataloader_kwargs)

    def get_eval_loader(self, batch_size, is_distributed, testdev=False):
        from yolox.data import MOTDataset, DiffusionValTransform

        valdataset = MOTDataset(
            data_dir=self.vtmot_root,
            json_file=self.val_ann,
            img_size=self.test_size,
            name="val",
            depth_root=self.tir_root,
            return_depth=getattr(self, "use_depth", False),
            preproc=DiffusionValTransform(
                rgb_means=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                max_labels=1000,
            ),
        )

        if is_distributed:
            batch_size = batch_size // dist.get_world_size()
            sampler = torch.utils.data.distributed.DistributedSampler(valdataset, shuffle=False)
        else:
            sampler = torch.utils.data.SequentialSampler(valdataset)

        dataloader_kwargs = {
            "num_workers": self.data_num_workers,
            "pin_memory": True,
            "sampler": sampler,
            "batch_size": batch_size,
        }
        return torch.utils.data.DataLoader(valdataset, **dataloader_kwargs)
