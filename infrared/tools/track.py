from loguru import logger
import numpy as np
np.float = float
np.int = int
np.object = object
np.bool = bool
import sys
import os

prj_path = os.path.join(os.path.dirname(__file__), '..')
if prj_path not in sys.path:
    sys.path.insert(0, prj_path)

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.backends.cudnn as cudnn
from torch.nn.parallel import DistributedDataParallel as DDP

from yolox.core import launch
from yolox.exp import get_exp
from yolox.utils import configure_nccl, fuse_model, get_local_rank, get_model_info, setup_logger
from yolox.evaluators import DiffusionMOTEvaluatorKL

import argparse
import os
import random
import warnings
import glob
import motmetrics as mm
from collections import OrderedDict
from pathlib import Path


def make_parser():
    parser = argparse.ArgumentParser("YOLOX Eval")
    parser.add_argument("-expn", "--experiment-name", type=str, default=None)
    parser.add_argument("-n", "--name", type=str, default=None, help="model name")

    # distributed
    parser.add_argument(
        "--dist-backend", default="nccl", type=str, help="distributed backend"
    )
    parser.add_argument(
        "--dist-url",
        default=None,
        type=str,
        help="url used to set up distributed training",
    )
    parser.add_argument("-b", "--batch-size", type=int, default=1, help="batch size")
    parser.add_argument(
        "-d", "--devices", default=1, type=int, help="device for training"
    )
    parser.add_argument(
        "--local_rank", default=0, type=int, help="local rank for dist training"
    )
    parser.add_argument(
        "--num_machines", default=1, type=int, help="num of node for training"
    )
    parser.add_argument(
        "--machine_rank", default=0, type=int, help="node rank for multi-node training"
    )
    parser.add_argument(
        "-f",
        "--exp_file",
        default="exps/example/mot/yolox_x_diffusion_track_dancetrack.py",
        type=str,
        help="pls input your expriment description file",
    )
    parser.add_argument(
        "--fp16",
        dest="fp16",
        default=False,
        action="store_true",
        help="Adopting mix precision evaluating.",
    )
    parser.add_argument(
        "--fuse",
        dest="fuse",
        default=True,
        action="store_true",
        help="Fuse conv and bn for testing.",
    )
    parser.add_argument(
        "--no-fuse",
        dest="fuse",
        action="store_false",
        help="Disable conv-bn fusion for evaluation.",
    )
    parser.add_argument(
        "--trt",
        dest="trt",
        default=False,
        action="store_true",
        help="Using TensorRT model for testing.",
    )
    parser.add_argument(
        "--test",
        dest="test",
        default=False,
        action="store_true",
        help="Evaluating on test-dev set.",
    )
    parser.add_argument(
        "--speed",
        dest="speed",
        default=False,
        action="store_true",
        help="speed test only.",
    )
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )
    
    parser.add_argument("-c", "--ckpt", default="diffusiontrack_dancetrack.pth.tar", type=str, help="ckpt for eval")
    parser.add_argument("--tsize", default=None, type=int, help="test img size")
    parser.add_argument("--seed", default=8823, type=int, help="eval seed")

    # det args
    parser.add_argument("--det_thresh", default=0.7, type=float, help="detection conf")
    parser.add_argument("--nms2d", default=0.75, type=float, help="detection nms threshold")
    # tracking args

    parser.add_argument("--conf_thresh", type=float, default=0.25, help="tracking confidence threshold")
    parser.add_argument("--nms3d", default=0.7, type=float, help="association nms threshold")
    parser.add_argument("--interval", default=5, type=int, help="relink interval")
    parser.add_argument("--min-box-area", type=float, default=100, help='filter out tiny boxes')
    parser.add_argument("--num-boxes", default=500, type=int, help="number of diffusion proposal boxes.")
    parser.add_argument("--same-thresh", default=0.9, type=float, help="IoU cost threshold for tracker association matching.")
    parser.add_argument("--disable-lost-reactivation", default=False, action="store_true", help="disable matching lost tracks back to detections.")
    parser.add_argument("--mot20", dest="mot20", default=False, action="store_true", help="test mot20.")
    parser.add_argument("--skip-det-eval", dest="skip_det_eval", default=False, action="store_true", help="skip COCO detection AP evaluation.")
    parser.add_argument(
        "--depth-ablation",
        default="none",
        choices=("none", "zero", "one", "random", "shuffle"),
        help="replace eval depth input for ablation.",
    )
    parser.add_argument(
        "--depth-cfg-scale",
        default=1.0,
        type=float,
        help="feature-level classifier-free guidance scale for depth residuals. 0 disables depth residuals, 1 keeps normal depth-on.",
    )
    parser.add_argument(
        "--depth-assoc-mode",
        default="none",
        choices=("none", "cost", "ambiguous", "gate", "gate_fallback", "attract", "cascade"),
        help="use depth priors in tracker association.",
    )
    parser.add_argument(
        "--depth-assoc-scope",
        default="all",
        choices=("all", "reactivation"),
        help="association stage where depth priors are applied.",
    )
    parser.add_argument("--depth-assoc-lambda", default=0.05, type=float, help="weight for additive depth association cost.")
    parser.add_argument("--depth-assoc-margin", default=0.05, type=float, help="top-2 IoU cost margin for ambiguous-only depth association.")
    parser.add_argument("--depth-assoc-cost-thresh", default=0.5, type=float, help="IoU cost threshold for weak depth gate.")
    parser.add_argument("--depth-assoc-depth-thresh", default=0.3, type=float, help="depth cost threshold for weak depth gate.")
    parser.add_argument("--depth-assoc-alpha", default=0.9, type=float, help="EMA factor for track-level depth state.")
    parser.add_argument("--depth-assoc-cascade-bins", default=3, type=int, help="number of depth layers for cascade association.")
    parser.add_argument("--use-depth-assoc-bias", default=False, action="store_true", help="enable model-level histogram depth bias for association score logits.")
    parser.add_argument("--depth-assoc-center-ratio", default=0.5, type=float, help="center crop ratio used for model-level proposal depth histograms.")
    parser.add_argument(
        "--depth-assoc-feature",
        default="median",
        choices=("median", "hist"),
        help="depth descriptor used by association cost.",
    )
    parser.add_argument("--depth-assoc-hist-bins", default=16, type=int, help="number of bins for histogram depth association.")
    parser.add_argument("--depth-size-prior", default=False, action="store_true", help="use depth value to constrain initial proposal box sizes.")
    parser.add_argument("--depth-size-ratio", default=0.0, type=float, help="fraction of initial proposals adjusted by depth-size prior.")
    parser.add_argument("--depth-size-strength", default=0.3, type=float, help="blend strength for depth-size prior width/height.")
    parser.add_argument("--depth-size-hmin", default=0.03, type=float, help="minimum normalized person height for depth-size prior.")
    parser.add_argument("--depth-size-hmax", default=0.45, type=float, help="maximum normalized person height for depth-size prior.")
    parser.add_argument("--depth-size-aspect", default=0.4, type=float, help="width/height aspect ratio for depth-size prior.")
    parser.add_argument("--depth-size-invert", default=False, action="store_true", help="use when larger depth values indicate nearer objects.")
    parser.add_argument("--dataset-size-prior", default=False, action="store_true", help="sample initial proposal sizes from MOT-style person box statistics.")
    parser.add_argument("--dataset-size-ratio", default=0.0, type=float, help="fraction of initial proposals adjusted by dataset-size prior.")
    parser.add_argument("--dataset-size-strength", default=0.3, type=float, help="blend strength for dataset-size prior width/height.")
    parser.add_argument("--dataset-size-hmean", default=0.15, type=float, help="mean normalized person height for dataset-size prior.")
    parser.add_argument("--dataset-size-hstd", default=0.18, type=float, help="std normalized person height for dataset-size prior.")
    parser.add_argument("--dataset-size-hmin", default=0.05, type=float, help="minimum normalized person height for dataset-size prior.")
    parser.add_argument("--dataset-size-hmax", default=0.54, type=float, help="maximum normalized person height for dataset-size prior.")
    parser.add_argument("--dataset-size-aspect-mean", default=0.35, type=float, help="mean width/height aspect ratio for dataset-size prior.")
    parser.add_argument("--dataset-size-aspect-std", default=0.06, type=float, help="std width/height aspect ratio for dataset-size prior.")
    parser.add_argument("--depth-fg-init", default=False, action="store_true", help="initialize random proposals around high-depth foreground centers.")
    parser.add_argument("--depth-fg-stage", default="init", choices=("init", "renewal", "both"), help="stage where depth foreground proposals are inserted.")
    parser.add_argument("--depth-fg-ratio", default=0.0, type=float, help="fraction of random proposals replaced by depth foreground centered boxes.")
    parser.add_argument("--depth-fg-quantile", default=0.8, type=float, help="depth quantile used to select foreground center candidates.")
    parser.add_argument("--depth-fg-center-sigma", default=0.03, type=float, help="normalized center jitter for depth foreground initialization.")
    parser.add_argument("--depth-fg-height-mean", default=0.15, type=float, help="mean normalized height for depth foreground initialization.")
    parser.add_argument("--depth-fg-height-std", default=0.03, type=float, help="height jitter for depth foreground initialization.")
    parser.add_argument("--depth-fg-height-min", default=0.06, type=float, help="minimum normalized height for depth foreground initialization.")
    parser.add_argument("--depth-fg-height-max", default=0.35, type=float, help="maximum normalized height for depth foreground initialization.")
    parser.add_argument("--depth-fg-aspect-mean", default=0.35, type=float, help="mean width/height aspect for depth foreground initialization.")
    parser.add_argument("--depth-fg-aspect-std", default=0.04, type=float, help="aspect jitter for depth foreground initialization.")
    parser.add_argument("--depth-fg-aspect-min", default=0.25, type=float, help="minimum aspect for depth foreground initialization.")
    parser.add_argument("--depth-fg-aspect-max", default=0.50, type=float, help="maximum aspect for depth foreground initialization.")
    parser.add_argument("--depth-fg-keep-size", default=False, action="store_true", help="only replace proposal centers for depth foreground initialization.")
    return parser


def apply_depth_eval_override(model, exp, logger=None):
    """Disable depth conditioning at eval time while keeping checkpoint-compatible modules."""
    if getattr(exp, "disable_depth_at_eval", False):
        model.use_depth = False
        if logger is not None:
            logger.info("Depth conditioning is disabled for this evaluation.")
    return model


def resolve_eval_paths(exp, experiment_name):
    weights_dir = os.path.join(exp.output_dir, experiment_name)
    eval_output_dir = getattr(exp, "track_output_dir", "./DiffusionTrack_results")
    eval_dir = os.path.join(eval_output_dir, experiment_name)
    results_folder = os.path.join(eval_dir, "track_results")
    return weights_dir, eval_dir, results_folder


def apply_depth_ablation(depths, mode):
    if depths is None or mode == "none":
        return depths
    if mode == "zero":
        return depths.new_zeros(depths.shape)
    if mode == "one":
        return depths.new_ones(depths.shape)
    if mode == "random":
        return torch.rand_like(depths)
    if mode == "shuffle":
        flat = depths.flatten(1)
        idx = torch.randperm(flat.shape[1], device=depths.device)
        return flat[:, idx].view_as(depths)
    raise ValueError("Unknown depth ablation mode: {}".format(mode))


def compare_dataframes(gts, ts):
    accs = []
    names = []
    for k, tsacc in ts.items():
        if k in gts:            
            logger.info('Comparing {}...'.format(k))
            accs.append(mm.utils.compare_to_groundtruth(gts[k], tsacc, 'iou', distth=0.5))
            names.append(k)
        else:
            logger.warning('No ground truth for {}, skipping.'.format(k))

    return accs, names


@logger.catch
def main(exp, args, num_gpu):
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        warnings.warn(
            "You have chosen to seed testing. This will turn on the CUDNN deterministic setting, "
        )
    else:
        cudnn.benchmark = True

    is_distributed = num_gpu > 1

    rank = args.local_rank
    # rank = get_local_rank()

    weights_dir, file_name, results_folder = resolve_eval_paths(exp, args.experiment_name)

    if rank == 0:
        os.makedirs(file_name, exist_ok=True)

    os.makedirs(results_folder, exist_ok=True)

    setup_logger(file_name, distributed_rank=rank, filename="val_log.txt", mode="a")
    logger.info("Args: {}".format(args))

    if args.conf_thresh is not None:
        exp.conf_thresh = args.conf_thresh
    if args.nms2d is not None:
        exp.nms_thresh2d = args.nms2d
    if args.det_thresh is not None:
        exp.det_thresh = args.det_thresh
    if args.nms3d is not None:
        exp.nms_thresh3d = args.nms3d
    if args.interval is not None:
        exp.interval=args.interval
    if args.tsize is not None:
        exp.test_size = (args.tsize, args.tsize)
    if args.use_depth_assoc_bias:
        exp.use_depth_assoc_bias = True
        exp.depth_assoc_hist_bins = args.depth_assoc_hist_bins
        exp.depth_assoc_center_ratio = args.depth_assoc_center_ratio

    model = exp.get_model()
    # logger.info("Model Summary: {}".format(get_model_info(model, exp.test_size)))
    #logger.info("Model Structure:\n{}".format(str(model)))

    val_loader = exp.get_eval_loader(args.batch_size, is_distributed, args.test)
    evaluator = DiffusionMOTEvaluatorKL(
        args=args,
        dataloader=val_loader,
        img_size=exp.test_size,
        confthre=exp.conf_thresh,
        nmsthre3d=exp.nms_thresh3d,
        detthre=exp.det_thresh,
        nmsthre2d=exp.nms_thresh2d,
        interval=exp.interval,
        num_classes=exp.num_classes,
        )

    torch.cuda.set_device(rank)
    model.cuda(rank)
    model.eval()

    if not args.speed and not args.trt:
        if args.ckpt is None:
            ckpt_file = os.path.join(weights_dir, "best_ckpt.pth.tar")
        else:
            ckpt_file = args.ckpt
        logger.info("loading checkpoint")
        loc = "cuda:{}".format(rank)
        ckpt = torch.load(ckpt_file, map_location=loc)
        # load the model state dict
        if getattr(exp, "use_depth", False):
            missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
            logger.info("loaded checkpoint with strict=False, missing keys: {}, unexpected keys: {}".format(len(missing), len(unexpected)))
        else:
            model.load_state_dict(ckpt["model"])
        model = apply_depth_eval_override(model, exp, logger)
        logger.info("loaded checkpoint done.")

    if is_distributed:
        model = DDP(model, device_ids=[rank])

    if args.fuse:
        logger.info("\tFusing model...")
        model = fuse_model(model)

    if args.trt:
        assert (
            not args.fuse and not is_distributed and args.batch_size == 1
        ), "TensorRT model is not support model fusing and distributed inferencing!"
        trt_file = os.path.join(weights_dir, "model_trt.pth")
        assert os.path.exists(
            trt_file
        ), "TensorRT model is not found!\n Run tools/trt.py first!"
        model.head.decode_in_inference = False
        decoder = model.head.decode_outputs
    else:
        trt_file = None
        decoder = None

    # start evaluate
    *_, summary = evaluator.evaluate(
        model, is_distributed, args.fp16, trt_file, decoder, exp.test_size, results_folder
    )
    logger.info("\n" + summary)

    # evaluate MOTA
    mm.lap.default_solver = 'lap'

    if exp.val_ann == 'val_half.json':
        gt_type = '_val_half'
    else:
        gt_type = ''
    print('gt_type', gt_type)
    mot_gt_root = getattr(exp, "mot_gt_root", None)
    if mot_gt_root:
        gtfiles = glob.glob(os.path.join(mot_gt_root, '*/gt/gt{}.txt'.format(gt_type)))
    elif args.mot20:
        gtfiles = glob.glob(os.path.join('datasets/MOT20/train', '*/gt/gt{}.txt'.format(gt_type)))
    else:
        gtfiles = glob.glob(os.path.join('datasets/mot/train', '*/gt/gt{}.txt'.format(gt_type)))
    print('gt_files', gtfiles)
    tsfiles = [f for f in glob.glob(os.path.join(results_folder, '*.txt')) if not os.path.basename(f).startswith('eval')]

    logger.info('Found {} groundtruths and {} test files.'.format(len(gtfiles), len(tsfiles)))
    logger.info('Available LAP solvers {}'.format(mm.lap.available_solvers))
    logger.info('Default LAP solver \'{}\''.format(mm.lap.default_solver))
    logger.info('Loading files.')
    
    gt = OrderedDict([(Path(f).parts[-3], mm.io.loadtxt(f, fmt='mot15-2D', min_confidence=1)) for f in gtfiles])
    ts = OrderedDict([(os.path.splitext(Path(f).parts[-1])[0], mm.io.loadtxt(f, fmt='mot15-2D', min_confidence=-1)) for f in tsfiles])    
    
    mh = mm.metrics.create()    
    accs, names = compare_dataframes(gt, ts)
    
    logger.info('Running metrics')
    metrics = ['recall', 'precision', 'num_unique_objects', 'mostly_tracked',
               'partially_tracked', 'mostly_lost', 'num_false_positives', 'num_misses',
               'num_switches', 'num_fragmentations', 'mota', 'motp', 'num_objects']
    summary = mh.compute_many(accs, names=names, metrics=metrics, generate_overall=True)
    # summary = mh.compute_many(accs, names=names, metrics=mm.metrics.motchallenge_metrics, generate_overall=True)
    # print(mm.io.render_summary(
    #   summary, formatters=mh.formatters, 
    #   namemap=mm.io.motchallenge_metric_names))
    div_dict = {
        'num_objects': ['num_false_positives', 'num_misses', 'num_switches', 'num_fragmentations'],
        'num_unique_objects': ['mostly_tracked', 'partially_tracked', 'mostly_lost']}
    for divisor in div_dict:
        for divided in div_dict[divisor]:
            summary[divided] = (summary[divided] / summary[divisor])
    fmt = mh.formatters
    change_fmt_list = ['num_false_positives', 'num_misses', 'num_switches', 'num_fragmentations', 'mostly_tracked',
                       'partially_tracked', 'mostly_lost']
    for k in change_fmt_list:
        fmt[k] = fmt['mota']
    compact_summary = mm.io.render_summary(summary, formatters=fmt, namemap=mm.io.motchallenge_metric_names)
    print(compact_summary)

    metrics = mm.metrics.motchallenge_metrics + ['num_objects']
    summary = mh.compute_many(accs, names=names, metrics=metrics, generate_overall=True)
    motchallenge_summary = mm.io.render_summary(summary, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names)
    print(motchallenge_summary)
    os.makedirs(file_name, exist_ok=True)
    with open(os.path.join(file_name, "metrics_summary.txt"), "w") as f:
        f.write(compact_summary)
        f.write("\n\n")
        f.write(motchallenge_summary)
        f.write("\n")
    logger.info('Completed')


if __name__ == "__main__":
    args = make_parser().parse_args()
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)

    if not args.experiment_name:
        args.experiment_name = exp.exp_name

    num_gpu = torch.cuda.device_count() if args.devices is None else args.devices
    assert num_gpu <= torch.cuda.device_count()

    launch(
        main,
        num_gpu,
        args.num_machines,
        args.machine_rank,
        backend=args.dist_backend,
        dist_url=args.dist_url,
        args=(exp, args, num_gpu),
    )
