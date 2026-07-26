import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_SEQS = [
    "LasHeR-123",
    "RGBT234-10",
    "RGBT234-17",
    "photo-0310-51",
    "photo-0310-52",
    "wurenji-0304-05",
    "wurenji-0304-15",
    "wurenji-0304-29",
]


def read_csv_rows(path):
    with path.open(newline="") as f:
        return [[v.strip() for v in row] for row in csv.reader(f) if row]


def write_csv_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows(rows)


def copy_gt(gt_root, out_gt_dir, seqs):
    seqmap_dir = out_gt_dir / "seqmaps"
    seqmap_dir.mkdir(parents=True, exist_ok=True)
    seqmap_text = "name\n" + "\n".join(seqs) + "\n"
    (seqmap_dir / "VT-Person-MOT-val.txt").write_text(seqmap_text)
    (seqmap_dir / "MOT17-train.txt").write_text(seqmap_text)

    for seq in seqs:
        src_seq = gt_root / seq
        if not (src_seq / "gt" / "gt.txt").exists():
            raise FileNotFoundError(f"Missing GT file: {src_seq / 'gt' / 'gt.txt'}")
        if not (src_seq / "seqinfo.ini").exists():
            raise FileNotFoundError(f"Missing seqinfo.ini: {src_seq / 'seqinfo.ini'}")

        dst_seq = out_gt_dir / seq
        (dst_seq / "gt").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_seq / "gt" / "gt.txt", dst_seq / "gt" / "gt.txt")
        shutil.copy2(src_seq / "seqinfo.ini", dst_seq / "seqinfo.ini")


def prepare_tracker_results(result_dir, tracker_name, out_tracker_dir, seqs):
    data_dir = out_tracker_dir / tracker_name / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        src = result_dir / f"{seq}.txt"
        if not src.exists():
            raise FileNotFoundError(f"Missing tracker result: {src}")

        rows = []
        for row in read_csv_rows(src):
            if len(row) < 7:
                raise ValueError(f"Tracker row must have at least 7 columns in {src}: {row}")
            # Keep 7 columns so TrackEval treats detections as pedestrian class by default.
            rows.append(row[:7])
        write_csv_rows(data_dir / f"{seq}.txt", rows)


def run_trackeval(trackeval_dir, prepared_dir, tracker_name, metrics, parallel):
    script = trackeval_dir / "scripts" / "run_mot_challenge.py"
    if not script.exists():
        raise FileNotFoundError(f"TrackEval script not found: {script}")

    # Old TrackEval versions still reference removed numpy aliases.
    runner = (
        "import sys, runpy, numpy as np; "
        "np.float=float; np.int=int; np.bool=bool; np.object=object; "
        "sys.argv=['scripts/run_mot_challenge.py'] + sys.argv[1:]; "
        "runpy.run_path('scripts/run_mot_challenge.py', run_name='__main__')"
    )
    cmd = [
        sys.executable,
        "-c",
        runner,
        "--GT_FOLDER",
        str(prepared_dir / "gt"),
        "--TRACKERS_FOLDER",
        str(prepared_dir / "trackers"),
        "--TRACKERS_TO_EVAL",
        tracker_name,
        "--METRICS",
        *metrics,
        "--BENCHMARK",
        "MOT17",
        "--SPLIT_TO_EVAL",
        "train",
        "--DO_PREPROC",
        "False",
        "--USE_PARALLEL",
        "True" if parallel else "False",
        "--SKIP_SPLIT_FOL",
        "True",
        "--PRINT_CONFIG",
        "False",
        "--PLOT_CURVES",
        "False",
    ]
    subprocess.run(cmd, cwd=trackeval_dir, check=True)


def parse_args():
    parser = argparse.ArgumentParser("Evaluate VT-Person-MOT tracking results with TrackEval.")
    parser.add_argument("--gt-root", default="datasets/vt_person_mot/val", help="VT-Person-MOT val root.")
    parser.add_argument("--result-dir", required=True, help="Directory containing sequence result txt files.")
    parser.add_argument("--tracker-name", required=True, help="Tracker name used by TrackEval.")
    parser.add_argument(
        "--trackeval-dir",
        default="TrackEval",
        help="Path to TrackEval repository.",
    )
    parser.add_argument("--work-dir", required=True, help="Directory for prepared TrackEval input and outputs.")
    parser.add_argument("--seqs", nargs="*", default=DEFAULT_SEQS, help="Sequences to evaluate.")
    parser.add_argument("--metrics", nargs="+", default=["HOTA", "CLEAR", "Identity"], help="TrackEval metrics.")
    parser.add_argument("--keep-work-dir", action="store_true", help="Do not delete existing work-dir first.")
    parser.add_argument("--parallel", action="store_true", help="Use TrackEval parallel evaluation.")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path.cwd()
    gt_root = (root / args.gt_root).resolve()
    result_dir = (root / args.result_dir).resolve()
    trackeval_dir = Path(args.trackeval_dir).expanduser().resolve()
    prepared_dir = (root / args.work_dir).resolve()

    if prepared_dir.exists() and not args.keep_work_dir:
        shutil.rmtree(prepared_dir)

    copy_gt(gt_root, prepared_dir / "gt", args.seqs)
    prepare_tracker_results(result_dir, args.tracker_name, prepared_dir / "trackers", args.seqs)

    print(f"Prepared TrackEval input: {prepared_dir}")
    run_trackeval(trackeval_dir, prepared_dir, args.tracker_name, args.metrics, args.parallel)

    summary_file = prepared_dir / "trackers" / args.tracker_name / "pedestrian_summary.txt"
    print(f"TrackEval summary: {summary_file}")
    if summary_file.exists():
        print(summary_file.read_text())


if __name__ == "__main__":
    main()
