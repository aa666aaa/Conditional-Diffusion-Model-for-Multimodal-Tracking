#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

from loguru import logger

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from tensorboardX import SummaryWriter

from yolox.data import DataPrefetcher
from yolox.utils import (
    MeterBuffer,
    ModelEMA,
    all_reduce_norm,
    get_model_info,
    get_rank,
    get_world_size,
    gpu_mem_usage,
    load_ckpt,
    occupy_mem,
    save_checkpoint,
    setup_logger,
    synchronize,
)

import datetime
import os
import time
from types import SimpleNamespace


class Trainer:
    def __init__(self, exp, args):
        # init function only defines some basic attr, other attrs like model, optimizer are built in
        # before_train methods.
        self.exp = exp
        self.args = args

        # training related attr
        self.task=exp.task
        self.max_epoch = exp.max_epoch
        self.amp_training = args.fp16
        self.scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)
        self.is_distributed = get_world_size() > 1
        self.rank = get_rank()
        self.local_rank = args.local_rank
        self.device = "cuda:{}".format(self.local_rank)
        self.use_model_ema = exp.ema

        # data/dataloader related attr
        self.data_type = torch.float16 if args.fp16 else torch.float32
        self.input_size = exp.input_size
        self.random_flip=exp.random_flip
        self.best_ap = 0
        self.best_ap50_95 = 0
        self.best_idf1 = -1
        self.best_mota = -1
        self.best_idf1_epoch = 0
        self.best_mota_epoch = 0

        # metric record
        self.meter = MeterBuffer(window_size=exp.print_interval)
        self.file_name = os.path.join(exp.output_dir, args.experiment_name)

        if self.rank == 0:
            os.makedirs(self.file_name, exist_ok=True)

        setup_logger(
            self.file_name,
            distributed_rank=self.rank,
            filename="train_log.txt",
            mode="a",
        )

    def train(self):
        self.before_train()
        try:
            self.train_in_epoch()
        except Exception:
            raise
        finally:
            self.after_train()

    def train_in_epoch(self):
        for self.epoch in range(self.start_epoch, self.max_epoch):
            self.before_epoch()
            self.train_in_iter()
            self.after_epoch()

    def train_in_iter(self):
        for self.iter in range(self.max_iter):
            self.before_iter()
            self.train_one_iter()
            self.after_iter()

    def train_one_iter(self):
        iter_start_time = time.time()
        pre_inps, pre_targets,cur_inps,cur_targets,pre_depths,cur_depths= self.prefetcher.next()
        pre_inps = pre_inps.to(self.data_type)
        pre_targets = pre_targets[:,:,:5].to(self.data_type)
        pre_targets.requires_grad = False
        if pre_depths is not None:
            pre_depths = pre_depths.to(self.data_type)
        if self.task=="tracking":
            cur_inps = cur_inps.to(self.data_type)
            cur_targets = cur_targets[:,:,:5].to(self.data_type)
            cur_targets.requires_grad = False
            if cur_depths is not None:
                cur_depths = cur_depths.to(self.data_type)

        data_end_time = time.time()
        inps,targets=(pre_inps,cur_inps),(pre_targets,cur_targets)
        depths = (pre_depths, cur_depths) if pre_depths is not None else None
        with torch.cuda.amp.autocast(enabled=self.amp_training):
            outputs = self.model(inps,targets,self.random_flip,self.input_size,depth=depths)
        loss = outputs["total_loss"]

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        if self.use_model_ema:
            self.ema_model.update(self.model)

        lr = self.lr_scheduler.update_lr(self.progress_in_iter + 1)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

        iter_end_time = time.time()
        self.meter.update(
            iter_time=iter_end_time - iter_start_time,
            data_time=data_end_time - iter_start_time,
            lr=lr,
            **outputs,
        )

    def before_train(self):
        logger.info("args: {}".format(self.args))
        logger.info("exp value:\n{}".format(self.exp))

        # model related init
        torch.cuda.set_device(self.local_rank)
        model = self.exp.get_model()
        # logger.info(
        #     "Model Summary: {}".format(get_model_info(model, self.exp.test_size))
        # )
        model.to(self.device)

        # solver related init
        self.optimizer = self.exp.get_optimizer(self.args.batch_size)

        # value of epoch will be set in `resume_train`
        model = self.resume_train(model)

        # data related init
        self.no_aug = self.start_epoch >= self.max_epoch - self.exp.no_aug_epochs
        self.train_loader = self.exp.get_data_loader(
            batch_size=self.args.batch_size,
            is_distributed=self.is_distributed,
            no_aug=self.no_aug,
        )
        logger.info("init prefetcher, this might take one minute or less...")
        self.prefetcher = DataPrefetcher(self.train_loader,self.task)
        # max_iter means iters per epoch
        self.max_iter = len(self.train_loader)

        self.lr_scheduler = self.exp.get_lr_scheduler(
            self.exp.basic_lr_per_img * self.args.batch_size, self.max_iter
        )
        if self.args.occupy:
            occupy_mem(self.local_rank)

        if self.is_distributed:
            model = DDP(model, device_ids=[self.local_rank], broadcast_buffers=False,find_unused_parameters=False)

        if self.use_model_ema:
            self.ema_model = ModelEMA(model, 0.9998)
            self.ema_model.updates = self.max_iter * self.start_epoch

        self.model = model
        self.model.train()

        if not getattr(self.exp, "eval_mot_metrics", False):
            self.evaluator = self.exp.get_evaluator(
                batch_size=self.args.batch_size, is_distributed=self.is_distributed
            )
        else:
            self.evaluator = None
        # Tensorboard logger
        if self.rank == 0:
            self.tblogger = SummaryWriter(self.file_name)

        logger.info("Training start...")
        #logger.info("\n{}".format(model))

    def after_train(self):
        if getattr(self.exp, "eval_mot_metrics", False):
            logger.info(
                "Training of experiment is done. best IDF1: {:.2f}, best MOTA: {:.2f}".format(
                    self.best_idf1 * 100, self.best_mota * 100
                )
            )
        else:
            logger.info(
                "Training of experiment is done. best AP50: {:.2f}, best AP50:95: {:.2f}".format(
                    self.best_ap * 100,
                    self.best_ap50_95 * 100,
                )
            )

    def before_epoch(self):
        logger.info("---> start train epoch{}".format(self.epoch + 1))

        if self.exp.no_aug_epochs > 0 and (self.epoch + 1 == self.max_epoch - self.exp.no_aug_epochs or self.no_aug):
            
            logger.info("--->No mosaic aug now!")
            self.train_loader.close_mosaic()
            logger.info("--->Add additional L1 loss now!")
            if self.is_distributed:
                self.model.module.head.use_l1 = True
            else:
                self.model.head.use_l1 = True
            
            self.exp.eval_interval = 1
            if not self.no_aug:
                self.save_ckpt(ckpt_name="last_mosaic_epoch")

    def after_epoch(self):
        if self.use_model_ema:
            self.ema_model.update_attr(self.model)

        if getattr(self.exp, "save_latest_ckpt", True):
            self.save_ckpt(ckpt_name="latest")
        save_epoch_interval = getattr(self.exp, "save_epoch_interval", 10)
        if getattr(self.exp, "save_epoch_ckpt", True) and save_epoch_interval > 0 and (self.epoch + 1) % save_epoch_interval == 0:
            self.save_ckpt(ckpt_name="epoch_{}".format(self.epoch+1))
        if (self.epoch + 1) % self.exp.eval_interval == 0: 
            all_reduce_norm(self.model)
            if getattr(self.exp, "eval_mot_metrics", False):
                self.evaluate_mot_and_save_model()
            else:
                self.evaluate_and_save_model() 

    def before_iter(self):
        pass

    def after_iter(self):
        """
        `after_iter` contains two parts of logic:
            * log information
            * reset setting of resize
        """
        # log needed information
        # (self.iter + 1) % self.exp.print_interval == 0 and
        if (self.iter + 1) % self.exp.print_interval == 0:
            # TODO check ETA logic
            left_iters = self.max_iter * self.max_epoch - (self.progress_in_iter + 1)
            eta_seconds = self.meter["iter_time"].global_avg * left_iters
            eta_str = "ETA: {}".format(datetime.timedelta(seconds=int(eta_seconds)))

            progress_str = "epoch: {}/{}, iter: {}/{}".format(
                self.epoch + 1, self.max_epoch, self.iter + 1, self.max_iter
            )
            loss_meter = self.meter.get_filtered_meter("loss")
            loss_str = ", ".join(
                ["{}: {:.3f}".format(k, v.latest) for k, v in loss_meter.items()]
            )

            time_meter = self.meter.get_filtered_meter("time")
            time_str = ", ".join(
                ["{}: {:.3f}s".format(k, v.avg) for k, v in time_meter.items()]
            )

            logger.info(
                "{}, mem: {:.0f}Mb, {}, {}, lr: {:.3e}".format(
                    progress_str,
                    gpu_mem_usage(),
                    time_str,
                    loss_str,
                    self.meter["lr"].latest,
                )
                + (", size: {:d}, {}".format(self.input_size[0], eta_str))
            )
            self.meter.clear_meters()

        # random resizing
        if self.exp.random_size is not None and (self.progress_in_iter + 1) % 10 == 0:
            self.input_size = self.exp.random_resize(
                self.train_loader, self.epoch, self.rank, self.is_distributed
            )

    @property
    def progress_in_iter(self):
        return self.epoch * self.max_iter + self.iter

    def resume_train(self, model):
        if self.args.resume:
            logger.info("resume training")
            if self.args.ckpt is None:
                ckpt_file = os.path.join(self.file_name, "latest" + "_ckpt.pth.tar")
            else:
                ckpt_file = self.args.ckpt

            ckpt = torch.load(ckpt_file, map_location=self.device)
            # resume the model/optimizer state dict
            model.load_state_dict(ckpt["model"])
            self.optimizer.load_state_dict(ckpt["optimizer"])
            self.best_ap = ckpt.get("best_ap", self.best_ap)
            self.best_ap50_95 = ckpt.get("best_ap50_95", self.best_ap50_95)
            self.best_idf1 = ckpt.get("best_idf1", self.best_idf1)
            self.best_mota = ckpt.get("best_mota", self.best_mota)
            self.best_idf1_epoch = ckpt.get("best_idf1_epoch", self.best_idf1_epoch)
            self.best_mota_epoch = ckpt.get("best_mota_epoch", self.best_mota_epoch)
            start_epoch = (
                self.args.start_epoch - 1
                if self.args.start_epoch is not None
                else ckpt["start_epoch"]
            )
            self.start_epoch = start_epoch
            logger.info(
                "loaded checkpoint '{}' (epoch {})".format(
                    self.args.resume, self.start_epoch
                )
            )  # noqa
        else:
            if self.args.ckpt is not None:
                logger.info("loading checkpoint for fine tuning")
                ckpt_file = self.args.ckpt
                ckpt = torch.load(ckpt_file, map_location=self.device)["model"]
                model = load_ckpt(model, ckpt)
            self.start_epoch = 0

        return model

    def evaluate_and_save_model(self):
        evalmodel = self.ema_model.ema if self.use_model_ema else self.model
        ap50_95, ap50, summary = self.exp.eval(
            evalmodel, self.evaluator, self.is_distributed
        )
        self.model.train()
        if self.rank == 0:
            self.tblogger.add_scalar("val/COCOAP50", ap50, self.epoch + 1)
            self.tblogger.add_scalar("val/COCOAP50_95", ap50_95, self.epoch + 1)
            logger.info("\n" + summary)
        synchronize()

        update_best = ap50 > self.best_ap
        update_best_ap50_95 = ap50_95 > self.best_ap50_95
        self.best_ap = max(self.best_ap, ap50)
        self.best_ap50_95 = max(self.best_ap50_95, ap50_95)
        if update_best and getattr(self.exp, "save_best_ckpt", True):
            self.save_ckpt("best")
        if update_best_ap50_95 and getattr(self.exp, "save_best_ap50_95_ckpt", False):
            self.save_ckpt("best_ap50_95")

    def build_mot_eval_args(self):
        return SimpleNamespace(
            batch_size=self.args.batch_size,
            fp16=self.args.fp16,
            min_box_area=getattr(self.exp, "min_box_area", 100),
            mot20=getattr(self.exp, "mot20", False),
            skip_det_eval=True,
            depth_ablation=getattr(self.exp, "depth_ablation", "none"),
            depth_cfg_scale=getattr(self.exp, "depth_cfg_scale", 1.0),
            same_thresh=getattr(self.exp, "same_thresh", 0.9),
            disable_lost_reactivation=getattr(self.exp, "disable_lost_reactivation", False),
            num_boxes=getattr(self.exp, "num_proposals", 500),
            depth_assoc_mode=getattr(self.exp, "depth_assoc_mode", "none"),
            depth_assoc_scope=getattr(self.exp, "depth_assoc_scope", "all"),
            depth_assoc_lambda=getattr(self.exp, "depth_assoc_lambda", 0.05),
            depth_assoc_margin=getattr(self.exp, "depth_assoc_margin", 0.05),
            depth_assoc_cost_thresh=getattr(self.exp, "depth_assoc_cost_thresh", 0.5),
            depth_assoc_depth_thresh=getattr(self.exp, "depth_assoc_depth_thresh", 0.3),
            depth_assoc_alpha=getattr(self.exp, "depth_assoc_alpha", 0.9),
            depth_assoc_cascade_bins=getattr(self.exp, "depth_assoc_cascade_bins", 3),
            depth_assoc_feature=getattr(self.exp, "depth_assoc_feature", "median"),
            depth_assoc_hist_bins=getattr(self.exp, "depth_assoc_hist_bins", 16),
            depth_size_prior=getattr(self.exp, "depth_size_prior", False),
            depth_size_ratio=getattr(self.exp, "depth_size_ratio", 0.0),
            depth_size_strength=getattr(self.exp, "depth_size_strength", 0.3),
            depth_size_hmin=getattr(self.exp, "depth_size_hmin", 0.03),
            depth_size_hmax=getattr(self.exp, "depth_size_hmax", 0.45),
            depth_size_aspect=getattr(self.exp, "depth_size_aspect", 0.4),
            depth_size_invert=getattr(self.exp, "depth_size_invert", False),
            dataset_size_prior=getattr(self.exp, "dataset_size_prior", False),
            dataset_size_ratio=getattr(self.exp, "dataset_size_ratio", 0.0),
            dataset_size_strength=getattr(self.exp, "dataset_size_strength", 0.3),
            dataset_size_hmean=getattr(self.exp, "dataset_size_hmean", 0.15),
            dataset_size_hstd=getattr(self.exp, "dataset_size_hstd", 0.18),
            dataset_size_hmin=getattr(self.exp, "dataset_size_hmin", 0.05),
            dataset_size_hmax=getattr(self.exp, "dataset_size_hmax", 0.54),
            dataset_size_aspect_mean=getattr(self.exp, "dataset_size_aspect_mean", 0.35),
            dataset_size_aspect_std=getattr(self.exp, "dataset_size_aspect_std", 0.06),
            depth_fg_init=getattr(self.exp, "depth_fg_init", False),
            depth_fg_stage=getattr(self.exp, "depth_fg_stage", "init"),
            depth_fg_ratio=getattr(self.exp, "depth_fg_ratio", 0.0),
            depth_fg_quantile=getattr(self.exp, "depth_fg_quantile", 0.8),
            depth_fg_center_sigma=getattr(self.exp, "depth_fg_center_sigma", 0.03),
            depth_fg_height_mean=getattr(self.exp, "depth_fg_height_mean", 0.15),
            depth_fg_height_std=getattr(self.exp, "depth_fg_height_std", 0.03),
            depth_fg_height_min=getattr(self.exp, "depth_fg_height_min", 0.06),
            depth_fg_height_max=getattr(self.exp, "depth_fg_height_max", 0.35),
            depth_fg_aspect_mean=getattr(self.exp, "depth_fg_aspect_mean", 0.35),
            depth_fg_aspect_std=getattr(self.exp, "depth_fg_aspect_std", 0.04),
            depth_fg_aspect_min=getattr(self.exp, "depth_fg_aspect_min", 0.25),
            depth_fg_aspect_max=getattr(self.exp, "depth_fg_aspect_max", 0.50),
            depth_fg_keep_size=getattr(self.exp, "depth_fg_keep_size", False),
        )

    def evaluate_mot_and_save_model(self):
        from yolox.evaluators import DiffusionMOTEvaluatorKL
        from yolox.evaluators.mot_metrics import evaluate_mot_results

        evalmodel = self.ema_model.ema if self.use_model_ema else self.model
        eval_args = self.build_mot_eval_args()
        val_loader = self.exp.get_eval_loader(self.args.batch_size, self.is_distributed, False)
        evaluator = DiffusionMOTEvaluatorKL(
            args=eval_args,
            dataloader=val_loader,
            img_size=self.exp.test_size,
            confthre=self.exp.conf_thresh,
            nmsthre3d=self.exp.nms_thresh3d,
            detthre=self.exp.det_thresh,
            nmsthre2d=self.exp.nms_thresh2d,
            interval=self.exp.interval,
            num_classes=self.exp.num_classes,
        )
        result_folder = os.path.join(
            getattr(self.exp, "track_output_dir", "./DiffusionTrack_results"),
            self.args.experiment_name,
            "train_eval_epoch_{:03d}".format(self.epoch + 1),
            "track_results",
        )
        os.makedirs(result_folder, exist_ok=True)

        *_, time_summary = evaluator.evaluate(
            evalmodel,
            self.is_distributed,
            self.args.fp16,
            None,
            None,
            self.exp.test_size,
            result_folder,
        )
        metrics = evaluate_mot_results(self.exp, result_folder, mot20=getattr(self.exp, "mot20", False))
        self.model.train()

        if self.rank == 0:
            idf1 = metrics["idf1"]
            mota = metrics["mota"]
            self.tblogger.add_scalar("val/MOT_IDF1", idf1, self.epoch + 1)
            self.tblogger.add_scalar("val/MOT_MOTA", mota, self.epoch + 1)
            logger.info("\n" + time_summary)
            logger.info("\n" + metrics["compact_summary"])
            logger.info("\n" + metrics["motchallenge_summary"])
            summary_file = os.path.join(self.file_name, "mot_eval_metrics.txt")
            with open(summary_file, "a") as f:
                f.write("epoch: {}\n".format(self.epoch + 1))
                f.write(metrics["compact_summary"])
                f.write("\n\n")
                f.write(metrics["motchallenge_summary"])
                f.write("\n\n")

            update_best_idf1 = idf1 > self.best_idf1
            update_best_mota = mota > self.best_mota
            if update_best_idf1:
                self.best_idf1 = idf1
                self.best_idf1_epoch = self.epoch + 1
                if getattr(self.exp, "save_best_mot_ckpt", True):
                    self.save_ckpt("best_idf1")
            if update_best_mota:
                self.best_mota = mota
                self.best_mota_epoch = self.epoch + 1
                if getattr(self.exp, "save_best_mot_ckpt", True):
                    self.save_ckpt("best_mota")

            best_line = (
                "Current best MOT metrics: "
                "IDF1 {:.2f} at epoch {}, MOTA {:.2f} at epoch {}".format(
                    self.best_idf1 * 100,
                    self.best_idf1_epoch,
                    self.best_mota * 100,
                    self.best_mota_epoch,
                )
            )
            logger.info(best_line)
            with open(summary_file, "a") as f:
                f.write(best_line)
                f.write("\n\n")
        synchronize()

    def save_ckpt(self, ckpt_name, update_best_ckpt=False):
        if self.rank == 0:
            save_model = self.ema_model.ema if self.use_model_ema else self.model
            logger.info("Save weights to {}".format(self.file_name))
            ckpt_state = {
                "start_epoch": self.epoch + 1,
                "model": save_model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "best_ap": self.best_ap,
                "best_ap50_95": self.best_ap50_95,
                "best_idf1": self.best_idf1,
                "best_mota": self.best_mota,
                "best_idf1_epoch": self.best_idf1_epoch,
                "best_mota_epoch": self.best_mota_epoch,
            }
            save_checkpoint(
                ckpt_state,
                update_best_ckpt,
                self.file_name,
                ckpt_name,
            )
