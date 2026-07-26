import glob
import os
from collections import OrderedDict
from pathlib import Path

import motmetrics as mm
from loguru import logger


def compare_dataframes(gts, ts):
    accs = []
    names = []
    for name, tsacc in ts.items():
        if name in gts:
            logger.info("Comparing {}...".format(name))
            accs.append(mm.utils.compare_to_groundtruth(gts[name], tsacc, "iou", distth=0.5))
            names.append(name)
        else:
            logger.warning("No ground truth for {}, skipping.".format(name))
    return accs, names


def get_mot_gt_files(exp, mot20=False):
    gt_type = "_val_half" if getattr(exp, "val_ann", "") == "val_half.json" else ""
    mot_gt_root = getattr(exp, "mot_gt_root", None)
    if mot_gt_root:
        return glob.glob(os.path.join(mot_gt_root, "*/gt/gt{}.txt".format(gt_type)))
    if mot20:
        return glob.glob(os.path.join("datasets/MOT20/train", "*/gt/gt{}.txt".format(gt_type)))
    return glob.glob(os.path.join("datasets/mot/train", "*/gt/gt{}.txt".format(gt_type)))


def evaluate_mot_results(exp, results_folder, mot20=False):
    mm.lap.default_solver = "lap"
    gtfiles = get_mot_gt_files(exp, mot20=mot20)
    tsfiles = [
        f for f in glob.glob(os.path.join(results_folder, "*.txt"))
        if not os.path.basename(f).startswith("eval")
    ]

    logger.info("Found {} groundtruths and {} test files.".format(len(gtfiles), len(tsfiles)))
    logger.info("Available LAP solvers {}".format(mm.lap.available_solvers))
    logger.info("Default LAP solver '{}'".format(mm.lap.default_solver))
    logger.info("Loading files.")

    gt = OrderedDict(
        [(Path(f).parts[-3], mm.io.loadtxt(f, fmt="mot15-2D", min_confidence=1)) for f in gtfiles]
    )
    ts = OrderedDict(
        [
            (os.path.splitext(Path(f).parts[-1])[0], mm.io.loadtxt(f, fmt="mot15-2D", min_confidence=-1))
            for f in tsfiles
        ]
    )

    mh = mm.metrics.create()
    accs, names = compare_dataframes(gt, ts)
    if not accs:
        raise RuntimeError("No matched MOT result files found for evaluation.")

    logger.info("Running metrics")
    compact_metrics = [
        "recall",
        "precision",
        "num_unique_objects",
        "mostly_tracked",
        "partially_tracked",
        "mostly_lost",
        "num_false_positives",
        "num_misses",
        "num_switches",
        "num_fragmentations",
        "mota",
        "motp",
        "num_objects",
    ]
    compact = mh.compute_many(accs, names=names, metrics=compact_metrics, generate_overall=True)
    div_dict = {
        "num_objects": ["num_false_positives", "num_misses", "num_switches", "num_fragmentations"],
        "num_unique_objects": ["mostly_tracked", "partially_tracked", "mostly_lost"],
    }
    for divisor, divided_metrics in div_dict.items():
        for divided in divided_metrics:
            compact[divided] = compact[divided] / compact[divisor]

    compact_fmt = mh.formatters.copy()
    for key in [
        "num_false_positives",
        "num_misses",
        "num_switches",
        "num_fragmentations",
        "mostly_tracked",
        "partially_tracked",
        "mostly_lost",
    ]:
        compact_fmt[key] = compact_fmt["mota"]
    compact_summary = mm.io.render_summary(
        compact, formatters=compact_fmt, namemap=mm.io.motchallenge_metric_names
    )

    mot_metrics = mm.metrics.motchallenge_metrics + ["num_objects"]
    summary = mh.compute_many(accs, names=names, metrics=mot_metrics, generate_overall=True)
    motchallenge_summary = mm.io.render_summary(
        summary, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names
    )
    overall = summary.loc["OVERALL"]
    return {
        "idf1": float(overall["idf1"]),
        "mota": float(overall["mota"]),
        "summary": summary,
        "compact_summary": compact_summary,
        "motchallenge_summary": motchallenge_summary,
    }
