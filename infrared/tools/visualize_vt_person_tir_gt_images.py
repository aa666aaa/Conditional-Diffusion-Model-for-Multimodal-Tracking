import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def parse_args():
    parser = argparse.ArgumentParser("Visualize one VT-Person-MOT tracking image for each sequence.")
    parser.add_argument("--rgb-root", default="datasets/vt_person_mot", help="Root containing RGB images and GT files.")
    parser.add_argument("--tir-root", default="datasets_tir/vt_person_mot", help="Root containing infrared images.")
    parser.add_argument("--image-root", default=None, help="Optional image root. Defaults to rgb-root.")
    parser.add_argument("--result-dir", default=None, help="Directory containing MOT result txt files.")
    parser.add_argument("--split", default="val", help="Split to visualize, e.g. val or train.")
    parser.add_argument(
        "--out-dir",
        default="visualizations/vt_person_tir_gt",
        help="Directory for rendered qualitative images.",
    )
    parser.add_argument("--mode", default="pred", choices=("pred", "gt"), help="Draw predictions or GT boxes.")
    parser.add_argument(
        "--frame-policy",
        default="max-boxes",
        choices=("max-boxes", "middle", "first"),
        help="How to choose one frame per sequence.",
    )
    parser.add_argument("--line-width", default=3, type=int)
    parser.add_argument("--font-scale", default=0.7, type=float)
    parser.add_argument("--no-label", action="store_true", help="Do not draw track IDs.")
    parser.add_argument("--draw-title", action="store_true", help="Draw sequence/frame title.")
    parser.add_argument("--score-thresh", default=0.0, type=float, help="Filter predictions by score.")
    return parser.parse_args()


def color_for_id(track_id):
    return (
        int((track_id * 37) % 255),
        int((track_id * 17) % 255),
        int((track_id * 29) % 255),
    )


def list_images(img_dir):
    images = [p for p in img_dir.iterdir() if p.is_file() or p.is_symlink()]
    images = [p for p in images if p.suffix.lower() in IMAGE_EXTS]
    return sorted(images)


def load_mot_boxes(txt_path, is_gt=False, score_thresh=0.0):
    by_frame = defaultdict(list)
    if txt_path is None or not txt_path.exists():
        return by_frame
    with txt_path.open(newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            frame = int(float(row[0]))
            track_id = int(float(row[1]))
            x, y, w, h = [float(v) for v in row[2:6]]
            score = float(row[6]) if len(row) > 6 else 1.0
            if is_gt:
                mark = int(float(row[6])) if len(row) > 6 else 1
                label = int(float(row[7])) if len(row) > 7 else 1
                if mark != 1 or label != 1:
                    continue
            elif score < score_thresh:
                continue
            by_frame[frame].append((track_id, x, y, w, h, score))
    return by_frame


def choose_frame(gt_by_frame, num_images, policy):
    valid_frames = [f for f in gt_by_frame if 1 <= f <= num_images and gt_by_frame[f]]
    if not valid_frames:
        return None
    if policy == "first":
        return min(valid_frames)
    if policy == "middle":
        return valid_frames[len(valid_frames) // 2]
    return max(valid_frames, key=lambda f: (len(gt_by_frame[f]), -abs(f - num_images / 2)))


def draw_boxes(img, boxes, line_width, font_scale, draw_label):
    for box in boxes:
        track_id, x, y, w, h = box[:5]
        color = color_for_id(track_id)
        p1 = (int(round(x)), int(round(y)))
        p2 = (int(round(x + w)), int(round(y + h)))
        cv2.rectangle(img, p1, p2, color, line_width)
        if draw_label:
            text = str(track_id)
            text_org = (p1[0], max(18, p1[1] - 6))
            cv2.putText(
                img,
                text,
                text_org,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                max(1, line_width - 1),
                cv2.LINE_AA,
            )


def main():
    args = parse_args()
    rgb_split = Path(args.rgb_root) / args.split
    image_split = Path(args.image_root or args.rgb_root) / args.split
    tir_split = Path(args.tir_root) / args.split
    result_dir = Path(args.result_dir) if args.result_dir else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not rgb_split.exists():
        raise FileNotFoundError(f"Missing RGB/GT split root: {rgb_split}")
    if not image_split.exists():
        raise FileNotFoundError(f"Missing image split root: {image_split}")
    if args.mode == "pred" and result_dir is None:
        raise ValueError("--result-dir is required when --mode pred.")

    summary = []
    for seq_dir in sorted(p for p in rgb_split.iterdir() if p.is_dir()):
        seq = seq_dir.name
        gt_path = seq_dir / "gt" / "gt.txt"
        pred_path = result_dir / f"{seq}.txt" if result_dir is not None else None
        img_dir = image_split / seq / "img1"
        if not img_dir.exists():
            continue

        images = list_images(img_dir)
        boxes_by_frame = (
            load_mot_boxes(pred_path, is_gt=False, score_thresh=args.score_thresh)
            if args.mode == "pred"
            else load_mot_boxes(gt_path, is_gt=True)
        )
        frame = choose_frame(boxes_by_frame, len(images), args.frame_policy)
        if frame is None:
            summary.append((seq, "skipped", f"no valid {args.mode} frame"))
            continue

        image_path = images[frame - 1]
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed to read image: {image_path}")

        boxes = boxes_by_frame[frame]
        draw_boxes(img, boxes, args.line_width, args.font_scale, not args.no_label)

        if args.draw_title:
            title = f"{seq} frame={frame} image={image_path.name} objects={len(boxes)}"
            cv2.putText(
                img,
                title,
                (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        out_path = out_dir / f"{seq}_frame{frame:06d}_{args.mode}.jpg"
        cv2.imwrite(str(out_path), img)
        summary.append((seq, frame, image_path.name, len(boxes), out_path))

    summary_path = out_dir / "summary.txt"
    with summary_path.open("w") as f:
        for item in summary:
            f.write(",".join(str(v) for v in item) + "\n")

    print(f"Saved {sum(1 for item in summary if item[1] != 'skipped')} images to {out_dir}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
