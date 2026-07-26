#!/usr/bin/env python3
import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def read_seqinfo(seq_dir):
    info_path = seq_dir / "seqinfo.ini"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing seqinfo.ini: {info_path}")
    info = {}
    for line in info_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("[") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        info[key.strip()] = value.strip()
    return info


def iter_sequence_dirs(src_root):
    return sorted([p for p in src_root.iterdir() if p.is_dir()], key=lambda p: p.name)


def split_sequences(sequences, val_count=None, train_count=None, train_ratio=0.8, seed=8823):
    sequences = list(sequences)
    if not sequences:
        raise ValueError("No VT-MOT sequences found.")
    rng = random.Random(seed)
    shuffled = sequences[:]
    rng.shuffle(shuffled)
    if val_count is None:
        val_count = max(1, int(round(len(shuffled) * (1.0 - train_ratio))))
    val_count = max(1, min(int(val_count), len(shuffled) - 1))
    val_names = set(seq.name for seq in shuffled[:val_count])
    if train_count is None:
        train_names = {seq.name for seq in shuffled if seq.name not in val_names}
    else:
        max_train = len(shuffled) - len(val_names)
        train_count = max(1, min(int(train_count), max_train))
        train_names = set()
        for seq in shuffled:
            if seq.name in val_names:
                continue
            train_names.add(seq.name)
            if len(train_names) >= train_count:
                break
    train = [seq for seq in sequences if seq.name in train_names]
    val = [seq for seq in sequences if seq.name in val_names]
    return train, val


def ensure_clean_dir(path):
    path.mkdir(parents=True, exist_ok=True)


def link_or_copy(src, dst, copy=False, force=False):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not force:
            return
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


def image_files(image_dir):
    return sorted(
        [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda p: p.name,
    )


def write_filtered_gt(seq_dir, out_gt_path, gt_file, keep_classes=None):
    src_gt = seq_dir / "gt" / gt_file
    if not src_gt.exists():
        raise FileNotFoundError(f"Missing GT file: {src_gt}")
    if out_gt_path.exists() or out_gt_path.is_symlink():
        out_gt_path.unlink()
    out_gt_path.parent.mkdir(parents=True, exist_ok=True)
    with src_gt.open() as fin, out_gt_path.open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            parts = line.strip().split(",")
            if len(parts) < 9:
                raise ValueError(f"Expected 9-column MOT GT in {src_gt}: {line.strip()}")
            source_class = int(float(parts[7]))
            if keep_classes is not None and source_class not in keep_classes:
                continue
            parts[7] = "1"
            fout.write(",".join(parts) + "\n")


def create_modality_links(
    seq_dir,
    split_name,
    out_root,
    tir_root,
    gt_file,
    keep_classes=None,
    copy=False,
    force=False,
):
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    if not visible_dir.exists() or not infrared_dir.exists():
        raise FileNotFoundError(f"Missing visible/infrared directory in {seq_dir}")

    visible_images = image_files(visible_dir)
    infrared_images = image_files(infrared_dir)
    if [p.name for p in visible_images] != [p.name for p in infrared_images]:
        raise ValueError(f"Visible/infrared frame names do not match in {seq_dir.name}")

    rgb_img_dir = out_root / split_name / seq_dir.name / "img1"
    tir_img_dir = tir_root / split_name / seq_dir.name / "img1"
    ensure_clean_dir(rgb_img_dir)
    ensure_clean_dir(tir_img_dir)

    for rgb_src, tir_src in zip(visible_images, infrared_images):
        link_or_copy(rgb_src, rgb_img_dir / rgb_src.name, copy=copy, force=force)
        # MOTDataset.load_depth() replaces the RGB suffix with .png, so keep this
        # condition cache extension-compatible without rewriting the image.
        link_or_copy(tir_src, tir_img_dir / f"{tir_src.stem}.png", copy=copy, force=force)

    gt_dir = out_root / split_name / seq_dir.name / "gt"
    ensure_clean_dir(gt_dir)
    write_filtered_gt(seq_dir, gt_dir / "gt.txt", gt_file, keep_classes=keep_classes)
    link_or_copy(seq_dir / "seqinfo.ini", out_root / split_name / seq_dir.name / "seqinfo.ini", copy=copy, force=force)
    return visible_images


def add_sequence_to_coco(
    out,
    seq_dir,
    split_name,
    image_id_start,
    ann_id_start,
    track_id_start,
    gt_file,
    keep_classes=None,
):
    info = read_seqinfo(seq_dir)
    width = int(float(info["imWidth"]))
    height = int(float(info["imHeight"]))
    seq_len = int(float(info["seqLength"]))
    video_id = len(out["videos"]) + 1
    out["videos"].append({"id": video_id, "file_name": seq_dir.name})

    visible_images = image_files(seq_dir / "visible")
    if len(visible_images) != seq_len:
        print(
            f"Warning: {seq_dir.name}: seqLength={seq_len}, visible images={len(visible_images)}; "
            "using actual image count.",
            file=sys.stderr,
        )

    image_id_by_frame = {}
    for frame_idx, image_path in enumerate(visible_images, start=1):
        image_id = image_id_start + frame_idx
        prev_image_id = image_id - 1 if frame_idx > 1 else -1
        next_image_id = image_id + 1 if frame_idx < len(visible_images) else -1
        image_id_by_frame[frame_idx] = image_id
        out["images"].append(
            {
                "file_name": f"{seq_dir.name}/img1/{image_path.name}",
                "id": image_id,
                "frame_id": frame_idx,
                "prev_image_id": prev_image_id,
                "next_image_id": next_image_id,
                "video_id": video_id,
                "height": height,
                "width": width,
            }
        )

    local_to_global_track = {}
    ann_id = ann_id_start
    next_track_id = track_id_start
    ann_path = seq_dir / "gt" / gt_file
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing GT file: {ann_path}")
    for line in ann_path.read_text().splitlines():
        if not line.strip():
            continue
        parts = [float(x) for x in line.split(",")]
        if len(parts) < 9:
            raise ValueError(f"Expected 9-column MOT GT in {ann_path}: {line}")
        frame_id = int(parts[0])
        local_track_id = int(parts[1])
        x, y, w, h = parts[2:6]
        conf = int(parts[6])
        source_class = int(parts[7])
        if conf != 1 or w <= 0 or h <= 0:
            continue
        if keep_classes is not None and source_class not in keep_classes:
            continue
        if frame_id not in image_id_by_frame:
            continue
        if local_track_id not in local_to_global_track:
            local_to_global_track[local_track_id] = next_track_id
            next_track_id += 1
        ann_id += 1
        out["annotations"].append(
            {
                "id": ann_id,
                "category_id": 1,
                "image_id": image_id_by_frame[frame_id],
                "track_id": local_to_global_track[local_track_id],
                "bbox": [x, y, w, h],
                "conf": float(conf),
                "iscrowd": 0,
                "area": float(w * h),
            }
        )
    return image_id_start + len(visible_images), ann_id, next_track_id


def build_coco_for_split(sequences, split_name, gt_file, keep_classes=None, category_name="foreground"):
    out = {
        "images": [],
        "annotations": [],
        "videos": [],
        "categories": [{"id": 1, "name": category_name}],
    }
    image_id = 0
    ann_id = 0
    track_id = 1
    for seq_dir in sequences:
        image_id, ann_id, track_id = add_sequence_to_coco(
            out,
            seq_dir,
            split_name,
            image_id,
            ann_id,
            track_id,
            gt_file,
            keep_classes=keep_classes,
        )
    return out


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f)


def prepare_vtmot_dataset(
    src_root,
    out_root,
    tir_root,
    val_count=24,
    train_count=None,
    train_ratio=0.8,
    seed=8823,
    gt_file="gt1.txt",
    keep_classes=None,
    category_name="foreground",
    copy=False,
    force=False,
):
    src_root = Path(src_root)
    out_root = Path(out_root)
    tir_root = Path(tir_root)
    sequences = iter_sequence_dirs(src_root)
    train_seqs, val_seqs = split_sequences(
        sequences,
        val_count=val_count,
        train_count=train_count,
        train_ratio=train_ratio,
        seed=seed,
    )

    for split_name, split_seqs in [("train", train_seqs), ("val", val_seqs)]:
        for seq_dir in split_seqs:
            create_modality_links(
                seq_dir,
                split_name,
                out_root,
                tir_root,
                gt_file,
                keep_classes=keep_classes,
                copy=copy,
                force=force,
            )
        coco = build_coco_for_split(
            split_seqs,
            split_name,
            gt_file,
            keep_classes=keep_classes,
            category_name=category_name,
        )
        write_json(out_root / "annotations" / f"{split_name}.json", coco)

    summary = {
        "src_root": str(src_root),
        "out_root": str(out_root),
        "tir_root": str(tir_root),
        "gt_file": gt_file,
        "keep_classes": sorted(keep_classes) if keep_classes is not None else None,
        "category_name": category_name,
        "num_train_sequences": len(train_seqs),
        "num_val_sequences": len(val_seqs),
        "train_sequences": [seq.name for seq in train_seqs],
        "val_sequences": [seq.name for seq in val_seqs],
    }
    write_json(out_root / "annotations" / "vtmot_single_class_split.json", summary)
    return summary


def parse_args():
    parser = argparse.ArgumentParser("Prepare single-class VT-MOT data for DiffusionTrack")
    parser.add_argument(
        "--src-root",
        default="/home/e222/mot_data/VTMOT_test/images/test",
        help="Directory containing VT-MOT sequences with visible/, infrared/, gt/ and seqinfo.ini.",
    )
    parser.add_argument("--out-root", default="datasets/vtmot", help="Output RGB MOT-style dataset root.")
    parser.add_argument("--tir-root", default="datasets_tir/vtmot", help="Output infrared condition root.")
    parser.add_argument("--gt-file", default="gt1.txt", help="GT file under each sequence gt/ directory.")
    parser.add_argument(
        "--keep-classes",
        nargs="+",
        type=int,
        default=None,
        help="Keep only these source GT classes from the 8th MOT column. Omit to keep all.",
    )
    parser.add_argument("--category-name", default="foreground", help="Output single-class category name.")
    parser.add_argument("--val-count", type=int, default=24, help="Number of sequences assigned to val.")
    parser.add_argument(
        "--train-count",
        type=int,
        default=None,
        help="Optional number of train sequences to keep after val split.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8, help="Used only if --val-count is omitted.")
    parser.add_argument("--seed", type=int, default=8823, help="Deterministic sequence split seed.")
    parser.add_argument("--copy", action="store_true", help="Copy files instead of creating symlinks.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing links/files.")
    return parser.parse_args()


def main():
    args = parse_args()
    summary = prepare_vtmot_dataset(
        src_root=args.src_root,
        out_root=args.out_root,
        tir_root=args.tir_root,
        val_count=args.val_count,
        train_count=args.train_count,
        train_ratio=args.train_ratio,
        seed=args.seed,
        gt_file=args.gt_file,
        keep_classes=set(args.keep_classes) if args.keep_classes is not None else None,
        category_name=args.category_name,
        copy=args.copy,
        force=args.force,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
