import numpy as np
from collections import deque
import time
import torch
import torch.nn.functional as F 
import torchvision
from copy import deepcopy
from yolox.tracker import matching
from detectron2.structures import Boxes
from yolox.utils.box_ops import box_xyxy_to_cxcywh
from yolox.utils.boxes import xyxy2cxcywh
from torchvision.ops import box_iou,nms
from yolox.utils.cluster_nms import cluster_nms

from .kalman_filter import KalmanFilter
from yolox.tracker import matching
from .basetrack import BaseTrack, TrackState

DEPTH_ASSOC_DISABLED = "none"
DEPTH_ASSOC_REJECT_COST = 1e6
DEPTH_ASSOC_FEATURE_MEDIAN = "median"
DEPTH_ASSOC_FEATURE_HIST = "hist"


def normalized_depth_cost(track_depths, det_depths, eps=1e-6):
    track_depths = np.asarray(track_depths, dtype=np.float32)
    det_depths = np.asarray(det_depths, dtype=np.float32)
    if track_depths.size == 0 or det_depths.size == 0:
        return np.zeros((track_depths.size, det_depths.size), dtype=np.float32)

    valid_tracks = np.isfinite(track_depths)
    valid_dets = np.isfinite(det_depths)
    depth_cost = np.zeros((track_depths.size, det_depths.size), dtype=np.float32)
    if not valid_tracks.any() or not valid_dets.any():
        return depth_cost

    track_vals = track_depths[:, None]
    det_vals = det_depths[None, :]
    denom = np.abs(track_vals) + np.abs(det_vals) + eps
    raw_cost = np.abs(track_vals - det_vals) / denom
    valid_mask = valid_tracks[:, None] & valid_dets[None, :]
    depth_cost[valid_mask] = raw_cost[valid_mask]
    return depth_cost


def cosine_depth_hist_cost(track_hists, det_hists, eps=1e-6):
    track_hists = np.asarray(track_hists, dtype=np.float32)
    det_hists = np.asarray(det_hists, dtype=np.float32)
    if track_hists.size == 0 or det_hists.size == 0:
        return np.zeros((len(track_hists), len(det_hists)), dtype=np.float32)
    if track_hists.ndim != 2 or det_hists.ndim != 2 or track_hists.shape[1] != det_hists.shape[1]:
        return np.zeros((len(track_hists), len(det_hists)), dtype=np.float32)

    valid_tracks = np.isfinite(track_hists).all(axis=1)
    valid_dets = np.isfinite(det_hists).all(axis=1)
    cost = np.zeros((track_hists.shape[0], det_hists.shape[0]), dtype=np.float32)
    if not valid_tracks.any() or not valid_dets.any():
        return cost

    track_norm = track_hists / (np.linalg.norm(track_hists, axis=1, keepdims=True) + eps)
    det_norm = det_hists / (np.linalg.norm(det_hists, axis=1, keepdims=True) + eps)
    cosine_sim = np.matmul(track_norm, det_norm.T)
    raw_cost = 1.0 - np.clip(cosine_sim, 0.0, 1.0)
    valid_mask = valid_tracks[:, None] & valid_dets[None, :]
    cost[valid_mask] = raw_cost[valid_mask]
    return cost


def apply_depth_association_cost(
    iou_cost,
    depth_cost,
    mode=DEPTH_ASSOC_DISABLED,
    depth_weight=0.05,
    ambiguous_margin=0.05,
    cost_thresh=0.5,
    depth_thresh=0.3,
):
    if mode == DEPTH_ASSOC_DISABLED or depth_cost is None:
        return iou_cost
    if iou_cost.size == 0:
        return iou_cost

    fused = np.asarray(iou_cost, dtype=np.float32).copy()
    depth_cost = np.asarray(depth_cost, dtype=np.float32)
    if depth_cost.shape != fused.shape:
        return fused

    if mode == "cost":
        fused += depth_weight * depth_cost
    elif mode == "ambiguous":
        row_mask = np.zeros(fused.shape[0], dtype=bool)
        if fused.shape[1] == 1:
            row_mask[:] = False
        else:
            sorted_cost = np.sort(fused, axis=1)
            row_mask = (sorted_cost[:, 1] - sorted_cost[:, 0]) < ambiguous_margin
        fused[row_mask] += depth_weight * depth_cost[row_mask]
    elif mode in ("gate", "gate_fallback"):
        reject_mask = (fused > cost_thresh) & (depth_cost > depth_thresh)
        fused[reject_mask] = DEPTH_ASSOC_REJECT_COST
    elif mode == "attract":
        row_mask = np.zeros(fused.shape[0], dtype=bool)
        if fused.shape[1] > 1:
            sorted_cost = np.sort(fused, axis=1)
            row_mask = (sorted_cost[:, 1] - sorted_cost[:, 0]) < ambiguous_margin
        similar = depth_cost <= depth_thresh
        delta = np.where(similar, -depth_weight, depth_weight).astype(np.float32)
        fused[row_mask] += delta[row_mask]
        fused = np.maximum(fused, 0.0)
    else:
        raise ValueError("Unknown depth association mode: {}".format(mode))
    return fused


def _depth_bins(depths, num_bins, reference_depths=None):
    depths = np.asarray(depths, dtype=np.float32)
    bins = np.full((depths.shape[0],), -1, dtype=np.int32)
    valid = np.isfinite(depths)
    if not valid.any() or num_bins <= 1:
        bins[valid] = 0
        return bins

    if reference_depths is None:
        reference_depths = depths[valid]
    reference_depths = np.asarray(reference_depths, dtype=np.float32)
    reference_depths = reference_depths[np.isfinite(reference_depths)]
    if reference_depths.size == 0:
        bins[valid] = 0
        return bins

    quantiles = np.linspace(0.0, 1.0, num_bins + 1)[1:-1]
    edges = np.quantile(reference_depths, quantiles)
    edges = np.unique(edges)
    bins[valid] = np.searchsorted(edges, depths[valid], side="right")
    return bins


def depth_cascade_assignment(cost_matrix, track_depths, det_depths, thresh, num_bins=3):
    if cost_matrix.size == 0:
        return matching.linear_assignment(cost_matrix, thresh)
    if track_depths is None or det_depths is None:
        return matching.linear_assignment(cost_matrix, thresh)

    track_depths = np.asarray(track_depths, dtype=np.float32)
    det_depths = np.asarray(det_depths, dtype=np.float32)
    if track_depths.shape[0] != cost_matrix.shape[0] or det_depths.shape[0] != cost_matrix.shape[1]:
        return matching.linear_assignment(cost_matrix, thresh)

    combined = np.concatenate([track_depths[np.isfinite(track_depths)], det_depths[np.isfinite(det_depths)]])
    if combined.size == 0:
        return matching.linear_assignment(cost_matrix, thresh)

    track_bins = _depth_bins(track_depths, num_bins, combined)
    det_bins = _depth_bins(det_depths, num_bins, combined)
    unmatched_tracks = set(range(cost_matrix.shape[0]))
    unmatched_dets = set(range(cost_matrix.shape[1]))
    matches = []

    for depth_bin in sorted(set(track_bins.tolist()) & set(det_bins.tolist())):
        if depth_bin < 0:
            continue
        row_idx = np.asarray(sorted(i for i in unmatched_tracks if track_bins[i] == depth_bin), dtype=int)
        col_idx = np.asarray(sorted(i for i in unmatched_dets if det_bins[i] == depth_bin), dtype=int)
        if row_idx.size == 0 or col_idx.size == 0:
            continue
        sub_cost = cost_matrix[np.ix_(row_idx, col_idx)]
        sub_matches, _, _ = matching.linear_assignment(sub_cost, thresh)
        for local_row, local_col in sub_matches:
            row = int(row_idx[local_row])
            col = int(col_idx[local_col])
            matches.append([row, col])
            unmatched_tracks.discard(row)
            unmatched_dets.discard(col)

    if unmatched_tracks and unmatched_dets:
        row_idx = np.asarray(sorted(unmatched_tracks), dtype=int)
        col_idx = np.asarray(sorted(unmatched_dets), dtype=int)
        sub_cost = cost_matrix[np.ix_(row_idx, col_idx)]
        sub_matches, _, _ = matching.linear_assignment(sub_cost, thresh)
        for local_row, local_col in sub_matches:
            row = int(row_idx[local_row])
            col = int(col_idx[local_col])
            matches.append([row, col])
            unmatched_tracks.discard(row)
            unmatched_dets.discard(col)

    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.asarray(matches, dtype=int)
    return matches, np.asarray(sorted(unmatched_tracks), dtype=int), np.asarray(sorted(unmatched_dets), dtype=int)


def depth_gate_fallback_assignment(raw_cost_matrix, gated_cost_matrix, thresh):
    matches_stage1, u_track, u_det = matching.linear_assignment(gated_cost_matrix, thresh)
    if len(u_track) == 0 or len(u_det) == 0:
        return matches_stage1, u_track, u_det

    row_idx = np.asarray(u_track, dtype=int)
    col_idx = np.asarray(u_det, dtype=int)
    fallback_cost = raw_cost_matrix[np.ix_(row_idx, col_idx)]
    matches_stage2, u_track2, u_det2 = matching.linear_assignment(fallback_cost, thresh)

    if len(matches_stage2) > 0:
        matches_stage2 = np.asarray([[row_idx[row], col_idx[col]] for row, col in matches_stage2], dtype=int)
        if len(matches_stage1) > 0:
            matches = np.concatenate([matches_stage1, matches_stage2], axis=0)
        else:
            matches = matches_stage2
    else:
        matches = matches_stage1

    unmatched_tracks = row_idx[u_track2]
    unmatched_dets = col_idx[u_det2]
    return matches, unmatched_tracks, unmatched_dets


def update_track_depth(old_depth, new_depth, alpha=0.9):
    if new_depth is None or not np.isfinite(new_depth):
        return old_depth
    new_depth = float(new_depth)
    if old_depth is None or not np.isfinite(old_depth):
        return new_depth
    return alpha * float(old_depth) + (1.0 - alpha) * new_depth


def update_track_depth_hist(old_hist, new_hist, alpha=0.9, eps=1e-6):
    if new_hist is None:
        return old_hist
    new_hist = np.asarray(new_hist, dtype=np.float32)
    if new_hist.size == 0 or not np.isfinite(new_hist).all():
        return old_hist
    if old_hist is None:
        hist = new_hist.copy()
    else:
        old_hist = np.asarray(old_hist, dtype=np.float32)
        if old_hist.shape != new_hist.shape or not np.isfinite(old_hist).all():
            hist = new_hist.copy()
        else:
            hist = alpha * old_hist + (1.0 - alpha) * new_hist
    hist_sum = hist.sum()
    if hist_sum <= eps:
        return hist
    return hist / hist_sum


class STrack(BaseTrack):
    shared_kalman = KalmanFilter()
    def __init__(self, tlwh, score, depth=None, depth_hist=None, depth_alpha=0.9):

        # wait activate
        self._tlwh = np.asarray(tlwh, dtype=np.float)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False

        self.score = score
        self.depth = None if depth is None else float(depth)
        self.depth_hist = None if depth_hist is None else np.asarray(depth_hist, dtype=np.float32)
        self.depth_alpha = depth_alpha
        self.tracklet_len = 0

    def predict(self):
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(mean_state, self.covariance)

    @staticmethod
    def multi_predict(stracks):
        if len(stracks) > 0:
            multi_mean = np.asarray([st.mean.copy() for st in stracks])
            multi_covariance = np.asarray([st.covariance for st in stracks])
            for i, st in enumerate(stracks):
                if st.state != TrackState.Tracked:
                    multi_mean[i][7] = 0
            multi_mean, multi_covariance = STrack.shared_kalman.multi_predict(multi_mean, multi_covariance)
            for i, (mean, cov) in enumerate(zip(multi_mean, multi_covariance)):
                stracks[i].mean = mean
                stracks[i].covariance = cov

    def activate(self, kalman_filter, frame_id):
        """Start a new tracklet"""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        self.mean, self.covariance = self.kalman_filter.initiate(self.tlwh_to_xyah(self._tlwh))

        self.tracklet_len = 0
        self.state = TrackState.Tracked
        if frame_id == 1:
            self.is_activated = True
        # self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track, frame_id, new_id=False):
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh)
        )
        self._tlwh=new_track.tlwh
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score
        self.depth = update_track_depth(self.depth, new_track.depth, self.depth_alpha)
        self.depth_hist = update_track_depth_hist(self.depth_hist, new_track.depth_hist, self.depth_alpha)

    def update(self, new_track, frame_id):
        """
        Update a matched track
        :type new_track: STrack
        :type frame_id: int
        :type update_feature: bool
        :return:
        """
        self.frame_id = frame_id
        self.tracklet_len += 1

        new_tlwh = new_track.tlwh
        self._tlwh=new_tlwh
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_tlwh))
        self.state = TrackState.Tracked
        self.is_activated = True

        self.score = new_track.score
        self.depth = update_track_depth(self.depth, new_track.depth, self.depth_alpha)
        self.depth_hist = update_track_depth_hist(self.depth_hist, new_track.depth_hist, self.depth_alpha)

    @property
    # @jit(nopython=True)
    def tlwh(self):
        """Get current position in bounding box format `(top left x, top left y,
                width, height)`.
        """
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    @property
    # @jit(nopython=True)
    def tlbr(self):
        """Convert bounding box to format `(min x, min y, max x, max y)`, i.e.,
        `(top left, bottom right)`.
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    @staticmethod
    # @jit(nopython=True)
    def tlwh_to_xyah(tlwh):
        """Convert bounding box to format `(center x, center y, aspect ratio,
        height)`, where the aspect ratio is `width / height`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    def to_xyah(self):
        return self.tlwh_to_xyah(self.tlwh)

    @staticmethod
    # @jit(nopython=True)
    def tlbr_to_tlwh(tlbr):
        ret = np.asarray(tlbr).copy()
        ret[2:] -= ret[:2]
        return ret

    @staticmethod
    # @jit(nopython=True)
    def tlwh_to_tlbr(tlwh):
        ret = np.asarray(tlwh).copy()
        ret[2:] += ret[:2]
        return ret

    def __repr__(self):
        return 'OT_{}_({}-{})'.format(self.track_id, self.start_frame, self.end_frame)

class DiffusionTracker(object):
    def __init__(self,model,tensor_type,conf_thresh=0.7,det_thresh=0.6,nms_thresh_3d=0.7,nms_thresh_2d=0.75,interval=5,detections=None,args=None):

        self.frame_id = 0
        # BaseTrack._count=-1
        self.backbone=model.backbone
        self.feature_projs=model.projs
        self.depth_adapter=getattr(model, "depth_adapter", None)
        self.use_depth=getattr(model, "use_depth", False)
        self.depth_cfg_scale=getattr(args, "depth_cfg_scale", 1.0)
        self.diffusion_model=model.head
        self.feature_extractor=self.diffusion_model.head.box_pooler
        self.det_thresh = det_thresh
        self.association_thresh = conf_thresh
        # self.low_det_thresh = 0.1
        # self.low_association_thresh = 0.2
        self.nms_thresh_2d=nms_thresh_2d
        self.nms_thresh_3d=nms_thresh_3d
        self.same_thresh=getattr(args, "same_thresh", 0.9)
        self.disable_lost_reactivation=getattr(args, "disable_lost_reactivation", False)
        self.pre_features=None
        self.pre_depth=None
        self.data_type=tensor_type
        self.detections=detections

        self.tracked_stracks = []  # type: list[STrack]
        self.lost_stracks = []  # type: list[STrack]
        self.removed_stracks = []  # type: list[STrack]
        self.max_time_lost = 30
        self.kalman_filter = KalmanFilter()

        self.repeat_times=0
        self.dynamic_time=True
        
        self.sampling_steps=1
        self.num_boxes=getattr(args, "num_boxes", 500)

        self.track_t=400
        self.mot17=False
        self.depth_assoc_mode=getattr(args, "depth_assoc_mode", DEPTH_ASSOC_DISABLED)
        self.depth_assoc_lambda=getattr(args, "depth_assoc_lambda", 0.05)
        self.depth_assoc_margin=getattr(args, "depth_assoc_margin", 0.05)
        self.depth_assoc_cost_thresh=getattr(args, "depth_assoc_cost_thresh", 0.5)
        self.depth_assoc_depth_thresh=getattr(args, "depth_assoc_depth_thresh", 0.3)
        self.depth_assoc_alpha=getattr(args, "depth_assoc_alpha", 0.9)
        self.depth_assoc_cascade_bins=getattr(args, "depth_assoc_cascade_bins", 3)
        self.depth_assoc_feature=getattr(args, "depth_assoc_feature", DEPTH_ASSOC_FEATURE_MEDIAN)
        self.depth_assoc_hist_bins=getattr(args, "depth_assoc_hist_bins", 16)
        self.depth_assoc_scope=getattr(args, "depth_assoc_scope", "all")
        self.depth_size_prior=getattr(args, "depth_size_prior", False)
        self.depth_size_ratio=getattr(args, "depth_size_ratio", 0.0)
        self.depth_size_strength=getattr(args, "depth_size_strength", 0.3)
        self.depth_size_hmin=getattr(args, "depth_size_hmin", 0.03)
        self.depth_size_hmax=getattr(args, "depth_size_hmax", 0.45)
        self.depth_size_aspect=getattr(args, "depth_size_aspect", 0.4)
        self.depth_size_invert=getattr(args, "depth_size_invert", False)
        self.dataset_size_prior=getattr(args, "dataset_size_prior", False)
        self.dataset_size_ratio=getattr(args, "dataset_size_ratio", 0.0)
        self.dataset_size_strength=getattr(args, "dataset_size_strength", 0.3)
        self.dataset_size_hmean=getattr(args, "dataset_size_hmean", 0.15)
        self.dataset_size_hstd=getattr(args, "dataset_size_hstd", 0.18)
        self.dataset_size_hmin=getattr(args, "dataset_size_hmin", 0.05)
        self.dataset_size_hmax=getattr(args, "dataset_size_hmax", 0.54)
        self.dataset_size_aspect_mean=getattr(args, "dataset_size_aspect_mean", 0.35)
        self.dataset_size_aspect_std=getattr(args, "dataset_size_aspect_std", 0.06)
        self.depth_fg_init=getattr(args, "depth_fg_init", False)
        self.depth_fg_stage=getattr(args, "depth_fg_stage", "init")
        self.depth_fg_ratio=getattr(args, "depth_fg_ratio", 0.0)
        self.depth_fg_quantile=getattr(args, "depth_fg_quantile", 0.8)
        self.depth_fg_center_sigma=getattr(args, "depth_fg_center_sigma", 0.03)
        self.depth_fg_height_mean=getattr(args, "depth_fg_height_mean", 0.15)
        self.depth_fg_height_std=getattr(args, "depth_fg_height_std", 0.03)
        self.depth_fg_height_min=getattr(args, "depth_fg_height_min", 0.06)
        self.depth_fg_height_max=getattr(args, "depth_fg_height_max", 0.35)
        self.depth_fg_aspect_mean=getattr(args, "depth_fg_aspect_mean", 0.35)
        self.depth_fg_aspect_std=getattr(args, "depth_fg_aspect_std", 0.04)
        self.depth_fg_aspect_min=getattr(args, "depth_fg_aspect_min", 0.25)
        self.depth_fg_aspect_max=getattr(args, "depth_fg_aspect_max", 0.50)
        self.depth_fg_keep_size=getattr(args, "depth_fg_keep_size", False)

    def update(self,cur_image,cur_depth=None):
        self.frame_id += 1
        activated_starcks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []
        cur_features,mate_info=self.extract_feature(cur_image=cur_image, cur_depth=cur_depth)
        mate_shape,mate_device,mate_dtype=mate_info
        self.diffusion_model.device=mate_device
        self.diffusion_model.dtype=mate_dtype
        b,_,h,w=mate_shape
        images_whwh=torch.tensor([w, h, w, h], dtype=mate_dtype, device=mate_device)[None,:].expand(4*b,4)
        if self.frame_id==1:
            if self.pre_features is None:
                self.pre_features=cur_features
            if self.pre_depth is None:
                self.pre_depth=cur_depth
            inps=self.prepare_input(self.pre_features,cur_features)
            diffusion_outputs,conf_scores,association_time=self.diffusion_model.new_ddim_sample(inps,images_whwh,num_timesteps=self.sampling_steps,num_proposals=self.num_boxes,
                                                                                                dynamic_time=self.dynamic_time,track_candidate=self.repeat_times,
                                                                                                pre_depth_map=self.pre_depth,cur_depth_map=cur_depth,
                                                                                                **self.depth_size_prior_kwargs(cur_depth))
            _,_,detections=self.diffusion_postprocess(diffusion_outputs,conf_scores,conf_thre=self.association_thresh,nms_thre=self.nms_thresh_3d)
            detections=self.diffusion_det_filt(detections,conf_thre=self.det_thresh,nms_thre=self.nms_thresh_2d)
            detection_depths = self.box_depths(cur_depth, detections[:, :4])
            detection_depth_hists = self.box_depth_hists(cur_depth, detections[:, :4])
            # detections=np.array(self.detections[self.frame_id])
            # detections=detections[detections[:,5]>self.det_thresh]
            for det_idx, det in enumerate(detections):
                det_depth = self.get_depth_at(detection_depths, det_idx)
                det_depth_hist = self.get_depth_at(detection_depth_hists, det_idx)
                track=STrack(STrack.tlbr_to_tlwh(det[:4]), det[5], depth=det_depth, depth_hist=det_depth_hist, depth_alpha=self.depth_assoc_alpha)
                track.activate(self.kalman_filter, self.frame_id)
                self.tracked_stracks.append(track)
            output_stracks = [track for track in self.tracked_stracks if track.is_activated]
            return output_stracks,association_time
        else:
            ref_bboxes=[STrack.tlwh_to_tlbr(track._tlwh) for track in self.tracked_stracks]
            inps=self.prepare_input(self.pre_features,cur_features)
            if len(ref_bboxes)>0:
                bboxes=box_xyxy_to_cxcywh(torch.tensor(np.array(ref_bboxes))).type(self.data_type).reshape(1,-1,4).repeat(2,1,1)
            else:
                bboxes=None
            # ref_num_proposals=self.proposal_schedule(len(ref_bboxes))
            # ref_sampling_steps=self.sampling_steps_schedule(len(ref_bboxes))
            diffusion_outputs,conf_scores,association_time=self.diffusion_model.new_ddim_sample(inps,images_whwh,num_timesteps=self.sampling_steps,num_proposals=self.num_boxes,
                                                                                                ref_targets=bboxes,dynamic_time=self.dynamic_time,track_candidate=self.repeat_times,diffusion_t=self.track_t,
                                                                                                pre_depth_map=self.pre_depth,cur_depth_map=cur_depth,
                                                                                                **self.depth_size_prior_kwargs(cur_depth))
            diffusion_ref_detections,diffusion_track_detections,detections=self.diffusion_postprocess(diffusion_outputs,
                                                                                                      conf_scores,
                                                                                                      conf_thre=self.association_thresh,
                                                                                                      nms_thre=self.nms_thresh_3d)
            
            detections=self.diffusion_det_filt(detections,conf_thre=self.det_thresh,nms_thre=self.nms_thresh_2d)
            # detections=np.array(self.detections[self.frame_id])
            # if len(detections)>0:
            #     detections=detections[detections[:,5]>self.det_thresh]
            diffusion_ref_detections,diffusion_track_detections=self.diffusion_track_filt(diffusion_ref_detections,
                                                                                          diffusion_track_detections,
                                                                                          conf_thre=self.det_thresh,
                                                                                          nms_thre=self.nms_thresh_2d)
            diffusion_track_depths = self.box_depths(cur_depth, diffusion_track_detections[:, :4])
            detection_depths = self.box_depths(cur_depth, detections[:, :4])
            diffusion_track_depth_hists = self.box_depth_hists(cur_depth, diffusion_track_detections[:, :4])
            detection_depth_hists = self.box_depth_hists(cur_depth, detections[:, :4])
            start_time=time.time()
            STrack.multi_predict(self.tracked_stracks)
            dists = matching.iou_distance(ref_bboxes, diffusion_ref_detections[:,:4])
            if self.depth_assoc_mode == "cascade" and self.depth_assoc_scope == "all":
                matches, u_track, u_detection = depth_cascade_assignment(
                    dists,
                    [track.depth for track in self.tracked_stracks],
                    diffusion_track_depths,
                    self.same_thresh,
                    num_bins=self.depth_assoc_cascade_bins,
                )
            elif self.depth_assoc_mode == "gate_fallback" and self.depth_assoc_scope == "all":
                gated_dists = self.apply_depth_association(
                    dists,
                    [track.depth for track in self.tracked_stracks],
                    diffusion_track_depths,
                    [track.depth_hist for track in self.tracked_stracks],
                    diffusion_track_depth_hists,
                )
                matches, u_track, u_detection = depth_gate_fallback_assignment(dists, gated_dists, self.same_thresh)
            else:
                if self.depth_assoc_scope == "all":
                    dists = self.apply_depth_association(
                        dists,
                        [track.depth for track in self.tracked_stracks],
                        diffusion_track_depths,
                        [track.depth_hist for track in self.tracked_stracks],
                        diffusion_track_depth_hists,
                    )
                matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.same_thresh)

            if len(matches)>0:
                # fix position with detection result
                dists_fix=matching.iou_distance(diffusion_track_detections[matches[:,1],:4],detections[:,:4])
                matches_fix, u_track_fix, u_detection_fix = matching.linear_assignment(dists_fix, thresh=self.same_thresh)
                if len(matches_fix)>0:
                    diffusion_track_detections[matches[:,1]][matches_fix[:,0],:4]=detections[matches_fix[:,1],:4]

                # filt detection with tracked result
                detections=detections[u_detection_fix]

            ref_box_t=[]
            track_box_t=[]
            for itracked, idet in matches:
                track = self.tracked_stracks[itracked]
                ref_box_t.append(STrack.tlwh_to_tlbr(track._tlwh))
                det = diffusion_track_detections[idet]
                track_box_t.append(det[:4])
                det_depth = self.get_depth_at(diffusion_track_depths, idet)
                det_depth_hist = self.get_depth_at(diffusion_track_depth_hists, idet)
                new_strack=STrack(STrack.tlbr_to_tlwh(det[:4]), det[5], depth=det_depth, depth_hist=det_depth_hist, depth_alpha=self.depth_assoc_alpha)
                if track.state == TrackState.Tracked:
                    track.update(new_strack, self.frame_id)
                    activated_starcks.append(track)
                else:
                    track.re_activate(new_strack, self.frame_id, new_id=False)
                    refind_stracks.append(track)
            if len(ref_box_t)>0:
                self.track_t=self.extract_mean_track_t(np.array(ref_box_t),np.array(track_box_t))
            for it in u_track:
                track = self.tracked_stracks[it]
                if not track.state == TrackState.Lost:
                    track.mark_lost()
                    lost_stracks.append(track)
            
            if self.disable_lost_reactivation:
                matches_lost = np.empty((0, 2), dtype=int)
                u_detection_lost = np.arange(len(detections))
            else:
                STrack.multi_predict(self.lost_stracks)

                dists_lost = matching.iou_distance([track.tlbr for track in self.lost_stracks], detections[:4])
                lost_detection_depths = detection_depths
                lost_detection_depth_hists = detection_depth_hists
                if lost_detection_depths is not None:
                    lost_detection_depths = lost_detection_depths[:dists_lost.shape[1]]
                if lost_detection_depth_hists is not None:
                    lost_detection_depth_hists = lost_detection_depth_hists[:dists_lost.shape[1]]
                if self.depth_assoc_mode == "cascade":
                    matches_lost, u_track_lost, u_detection_lost = depth_cascade_assignment(
                        dists_lost,
                        [track.depth for track in self.lost_stracks],
                        lost_detection_depths,
                        self.same_thresh,
                        num_bins=self.depth_assoc_cascade_bins,
                    )
                elif self.depth_assoc_mode == "gate_fallback":
                    gated_dists_lost = self.apply_depth_association(
                        dists_lost,
                        [track.depth for track in self.lost_stracks],
                        lost_detection_depths,
                        [track.depth_hist for track in self.lost_stracks],
                        lost_detection_depth_hists,
                    )
                    matches_lost, u_track_lost, u_detection_lost = depth_gate_fallback_assignment(
                        dists_lost,
                        gated_dists_lost,
                        self.same_thresh,
                    )
                else:
                    dists_lost = self.apply_depth_association(
                        dists_lost,
                        [track.depth for track in self.lost_stracks],
                        lost_detection_depths,
                        [track.depth_hist for track in self.lost_stracks],
                        lost_detection_depth_hists,
                    )
                    matches_lost, u_track_lost, u_detection_lost = matching.linear_assignment(dists_lost, thresh=self.same_thresh)

            for itracked, idet in matches_lost:
                track = self.lost_stracks[itracked]
                det = detections[idet]
                det_depth = self.get_depth_at(detection_depths, idet)
                det_depth_hist = self.get_depth_at(detection_depth_hists, idet)
                new_strack=STrack(STrack.tlbr_to_tlwh(det[:4]), det[5], depth=det_depth, depth_hist=det_depth_hist, depth_alpha=self.depth_assoc_alpha)
                if track.state == TrackState.Tracked:
                    track.update(new_strack, self.frame_id)
                    activated_starcks.append(track)
                else:
                    track.re_activate(new_strack, self.frame_id, new_id=False)
                    refind_stracks.append(track)
            

            for inew in u_detection_lost:
            # for inew in range(len(detections)):
                det = detections[inew]
                det_depth = self.get_depth_at(detection_depths, inew)
                det_depth_hist = self.get_depth_at(detection_depth_hists, inew)
                track=STrack(STrack.tlbr_to_tlwh(det[:4]), det[5], depth=det_depth, depth_hist=det_depth_hist, depth_alpha=self.depth_assoc_alpha)
                track.activate(self.kalman_filter, self.frame_id)
                activated_starcks.append(track)

            for track in self.lost_stracks:
                if self.frame_id - track.end_frame > self.max_time_lost:
                    track.mark_removed()
                    removed_stracks.append(track)
            

            self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
            self.tracked_stracks = joint_stracks(self.tracked_stracks, activated_starcks)
            self.tracked_stracks = joint_stracks(self.tracked_stracks, refind_stracks)
            self.lost_stracks = sub_stracks(self.lost_stracks, self.tracked_stracks)
            self.lost_stracks.extend(lost_stracks)
            self.lost_stracks = sub_stracks(self.lost_stracks, self.removed_stracks)
            self.removed_stracks.extend(removed_stracks)
            self.tracked_stracks, self.lost_stracks = remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)
            # get scores of lost tracks
           

        self.pre_features=cur_features
        self.pre_depth=cur_depth
        output_stracks = [track for track in self.tracked_stracks]
        return output_stracks,association_time+time.time()-start_time
    
    def extract_feature(self,cur_image,cur_depth=None):
        fpn_outs=self.backbone(cur_image)
        cur_features=[proj(l_feat) for proj,l_feat in zip(self.feature_projs,fpn_outs)]
        if self.use_depth and self.depth_adapter is not None and cur_depth is not None:
            feature_shapes = [feat.shape for feat in cur_features]
            depth_residuals = self.depth_adapter(cur_depth, feature_shapes)
            cur_features = [
                feat + self.depth_cfg_scale * residual.to(dtype=feat.dtype, device=feat.device)
                for feat, residual in zip(cur_features, depth_residuals)
            ]
        mate_info=(cur_image.shape,cur_image.device,cur_image.dtype)
        return cur_features,mate_info

    def apply_depth_association(self, dists, track_depths, det_depths, track_depth_hists=None, det_depth_hists=None):
        if self.depth_assoc_mode == DEPTH_ASSOC_DISABLED:
            return dists
        if self.depth_assoc_feature == DEPTH_ASSOC_FEATURE_HIST:
            if det_depth_hists is None:
                return dists
            depth_cost = cosine_depth_hist_cost(track_depth_hists, det_depth_hists)
        else:
            if det_depths is None:
                return dists
            depth_cost = normalized_depth_cost(track_depths, det_depths)
        return apply_depth_association_cost(
            dists,
            depth_cost,
            mode=self.depth_assoc_mode,
            depth_weight=self.depth_assoc_lambda,
            ambiguous_margin=self.depth_assoc_margin,
            cost_thresh=self.depth_assoc_cost_thresh,
            depth_thresh=self.depth_assoc_depth_thresh,
        )

    def depth_size_prior_kwargs(self, cur_depth):
        enabled = self.depth_size_prior and cur_depth is not None and self.depth_size_ratio > 0
        return {
            "depth_map": cur_depth,
            "depth_size_prior": enabled,
            "depth_size_ratio": self.depth_size_ratio,
            "depth_size_strength": self.depth_size_strength,
            "depth_size_hmin": self.depth_size_hmin,
            "depth_size_hmax": self.depth_size_hmax,
            "depth_size_aspect": self.depth_size_aspect,
            "depth_size_invert": self.depth_size_invert,
            "dataset_size_prior": self.dataset_size_prior and self.dataset_size_ratio > 0,
            "dataset_size_ratio": self.dataset_size_ratio,
            "dataset_size_strength": self.dataset_size_strength,
            "dataset_size_hmean": self.dataset_size_hmean,
            "dataset_size_hstd": self.dataset_size_hstd,
            "dataset_size_hmin": self.dataset_size_hmin,
            "dataset_size_hmax": self.dataset_size_hmax,
            "dataset_size_aspect_mean": self.dataset_size_aspect_mean,
            "dataset_size_aspect_std": self.dataset_size_aspect_std,
            "depth_fg_init": self.depth_fg_init and cur_depth is not None and self.depth_fg_ratio > 0,
            "depth_fg_stage": self.depth_fg_stage,
            "depth_fg_ratio": self.depth_fg_ratio,
            "depth_fg_quantile": self.depth_fg_quantile,
            "depth_fg_center_sigma": self.depth_fg_center_sigma,
            "depth_fg_height_mean": self.depth_fg_height_mean,
            "depth_fg_height_std": self.depth_fg_height_std,
            "depth_fg_height_min": self.depth_fg_height_min,
            "depth_fg_height_max": self.depth_fg_height_max,
            "depth_fg_aspect_mean": self.depth_fg_aspect_mean,
            "depth_fg_aspect_std": self.depth_fg_aspect_std,
            "depth_fg_aspect_min": self.depth_fg_aspect_min,
            "depth_fg_aspect_max": self.depth_fg_aspect_max,
            "depth_fg_keep_size": self.depth_fg_keep_size,
        }

    def box_depths(self, cur_depth, boxes):
        if cur_depth is None or boxes is None or len(boxes) == 0:
            return None
        depth_map = cur_depth
        if depth_map.dim() == 4:
            depth_map = depth_map[0, 0]
        elif depth_map.dim() == 3:
            depth_map = depth_map[0]
        height, width = depth_map.shape[-2:]
        boxes = torch.as_tensor(boxes, dtype=torch.float32, device=depth_map.device)
        depths = []
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            bw = max(x2 - x1, 1.0)
            bh = max(y2 - y1, 1.0)
            cx1 = int(max(0, min(width - 1, np.floor(x1 + 0.25 * bw))))
            cy1 = int(max(0, min(height - 1, np.floor(y1 + 0.25 * bh))))
            cx2 = int(max(cx1 + 1, min(width, np.ceil(x2 - 0.25 * bw))))
            cy2 = int(max(cy1 + 1, min(height, np.ceil(y2 - 0.25 * bh))))
            patch = depth_map[cy1:cy2, cx1:cx2]
            if patch.numel() == 0:
                depths.append(np.nan)
            else:
                depths.append(float(torch.median(patch.float()).detach().cpu()))
        return np.asarray(depths, dtype=np.float32)

    def box_depth_hists(self, cur_depth, boxes):
        if cur_depth is None or boxes is None or len(boxes) == 0:
            return None
        depth_map = cur_depth
        if depth_map.dim() == 4:
            depth_map = depth_map[0, 0]
        elif depth_map.dim() == 3:
            depth_map = depth_map[0]
        height, width = depth_map.shape[-2:]
        boxes = torch.as_tensor(boxes, dtype=torch.float32, device=depth_map.device)
        hists = []
        for box in boxes:
            x1, y1, x2, y2 = box.tolist()
            bw = max(x2 - x1, 1.0)
            bh = max(y2 - y1, 1.0)
            cx1 = int(max(0, min(width - 1, np.floor(x1 + 0.25 * bw))))
            cy1 = int(max(0, min(height - 1, np.floor(y1 + 0.25 * bh))))
            cx2 = int(max(cx1 + 1, min(width, np.ceil(x2 - 0.25 * bw))))
            cy2 = int(max(cy1 + 1, min(height, np.ceil(y2 - 0.25 * bh))))
            patch = depth_map[cy1:cy2, cx1:cx2]
            if patch.numel() == 0:
                hists.append(np.full((self.depth_assoc_hist_bins,), np.nan, dtype=np.float32))
                continue
            values = patch.float().clamp(0, 1)
            hist = torch.histc(values, bins=self.depth_assoc_hist_bins, min=0.0, max=1.0)
            hist = hist / (hist.sum() + 1e-6)
            hists.append(hist.detach().cpu().numpy().astype(np.float32))
        return np.stack(hists, axis=0).astype(np.float32)

    @staticmethod
    def get_depth_at(depths, index):
        if depths is None or index >= len(depths):
            return None
        return depths[index]

    def extract_mean_track_t(self,pre_box,cur_box):
        # "xyxy"
        pre_box=xyxy2cxcywh(pre_box)
        cur_box=xyxy2cxcywh(cur_box)
        abs_box=np.abs(pre_box-cur_box)
        abs_percent=np.sum(abs_box/(pre_box+1e-5),axis=1)/4
        track_t=np.mean(abs_percent)
        # min(max(int(track_t*1000),1),999)
        # min(max(int((np.exp(track_t)-1)/(np.exp(0)-1)*1000),1),999)
        # min(max(int(np.log(track_t+1)/np.log(2)*1000),1),999)
        return min(max(int(track_t*1000),1),999)

    
    def diffusion_postprocess(self,diffusion_outputs,conf_scores,nms_thre=0.7,conf_thre=0.6):

        pre_prediction,cur_prediction=diffusion_outputs.split(len(diffusion_outputs)//2,dim=0)

        output = [None for _ in range(len(pre_prediction))]
        for i,(pre_image_pred,cur_image_pred,association_score) in enumerate(zip(pre_prediction,cur_prediction,conf_scores)):

            association_score=association_score.flatten()
            # If none are remaining => process next image
            if not pre_image_pred.size(0):
                continue
            # _, conf_mask = torch.topk((image_pred[:, 4] * class_conf.squeeze()), 1000)
            # Detections ordered as (x1, y1, x2, y2, obj_conf, class_conf, class_pred)
            detections=torch.zeros((2,len(cur_image_pred),7),dtype=cur_image_pred.dtype,device=cur_image_pred.device)
            detections[0,:,:4]=pre_image_pred[:,:4]
            detections[1,:,:4]=cur_image_pred[:,:4]
            detections[0,:,4]=association_score
            detections[1,:,4]=association_score
            detections[0,:,5]=torch.sqrt(torch.sigmoid(pre_image_pred[:,4])*association_score)
            detections[1,:,5]=torch.sqrt(torch.sigmoid(cur_image_pred[:,4])*association_score)

            score_out_index=association_score>conf_thre

            # strategy=torch.mean
            # value=strategy(detections[:,:,5],dim=0,keepdim=False)
            # score_out_index=value>conf_thre

            detections=detections[:,score_out_index,:]

            if not detections.size(1):
                output[i]=detections
                continue

            nms_out_index_3d = cluster_nms(
                                        detections[0,:,:4],
                                        detections[1,:,:4],
                                        # value[score_out_index],
                                        detections[0,:,4],
                                        iou_threshold=nms_thre)

            detections = detections[:,nms_out_index_3d,:]
            if output[i] is None:
                output[i] = detections
            else:
                output[i] = torch.cat((output[i], detections))

        return output[0][0],output[0][1],torch.cat([output[1][0],output[1][1]],dim=0) if len(output)>=2 else None

    def diffusion_track_filt(self,ref_detections,track_detections,conf_thre=0.6,nms_thre=0.7):

        if not ref_detections.size(1):
            return ref_detections.cpu().numpy(),track_detections.cpu().numpy()
        
        scores=ref_detections[:,5]
        score_out_index=scores>conf_thre
        ref_detections=ref_detections[score_out_index]
        track_detections=track_detections[score_out_index]
        nms_out_index = torchvision.ops.batched_nms(
                ref_detections[:, :4],
                ref_detections[:, 5],
                ref_detections[:, 6],
                nms_thre,
            )
        return ref_detections[nms_out_index].cpu().numpy(),track_detections[nms_out_index].cpu().numpy()

    def diffusion_det_filt(self,diffusion_detections,conf_thre=0.6,nms_thre=0.7):

        if not diffusion_detections.size(1):
            return diffusion_detections.cpu().numpy()

        scores=diffusion_detections[:,5]
        score_out_index=scores>conf_thre
        diffusion_detections=diffusion_detections[score_out_index]
        nms_out_index = torchvision.ops.batched_nms(
                diffusion_detections[:, :4],
                diffusion_detections[:, 5],
                diffusion_detections[:, 6],
                nms_thre,
            )
        return diffusion_detections[nms_out_index].cpu().numpy()
    
    def proposal_schedule(self,num_ref_bboxes):
        # simple strategy
        return 16*num_ref_bboxes
    
    def sampling_steps_schedule(self,num_ref_bboxes):
        min_sampling_steps=1
        max_sampling_steps=4
        min_num_bboxes=10
        max_num_bboxes=100
        ref_sampling_steps=(num_ref_bboxes-min_num_bboxes)*(max_sampling_steps-min_sampling_steps)/(max_num_bboxes-min_num_bboxes)+min_sampling_steps

        return min(max(int(ref_sampling_steps),min_sampling_steps),max_sampling_steps)

    def vote_to_remove_candidate(self,track_ids,detections,vote_iou_thres=0.75,sorted=False,descending=False):

        box_pred_per_image, scores_per_image=detections[:,:4],detections[:,4]*detections[:,5]
        score_track_indices=torch.argsort((track_ids+scores_per_image),descending=True)
        track_ids=track_ids[score_track_indices]
        scores_per_image=scores_per_image[score_track_indices]
        box_pred_per_image=box_pred_per_image[score_track_indices]

        assert len(track_ids)==box_pred_per_image.shape[0]

        # vote guarantee only one track id in track candidates
        keep_mask = torch.zeros_like(scores_per_image, dtype=torch.bool)
        for class_id in torch.unique(track_ids):
            curr_indices = torch.where(track_ids == class_id)[0]
            curr_keep_indices = nms(box_pred_per_image[curr_indices],scores_per_image[curr_indices],vote_iou_thres)
            candidate_iou_indices=box_iou(box_pred_per_image[curr_indices],box_pred_per_image[curr_indices])>vote_iou_thres
            counter=[]
            for cluster_indice in candidate_iou_indices[curr_keep_indices]:
                cluster_scores=scores_per_image[curr_indices][cluster_indice]
                counter.append(len(cluster_scores)+torch.mean(cluster_scores))
            max_indice=torch.argmax(torch.tensor(counter).type(self.data_type))
            keep_mask[curr_indices[curr_keep_indices][max_indice]] = True
        
        keep_indices = torch.where(keep_mask)[0]        
        track_ids=track_ids[keep_indices]
        box_pred_per_image=box_pred_per_image[keep_indices]
        scores_per_image=scores_per_image[keep_indices]

        if sorted and not descending:
            descending_indices=torch.argsort(track_ids)
            track_ids=track_ids[descending_indices]
            box_pred_per_image=box_pred_per_image[descending_indices]
            scores_per_image=scores_per_image[descending_indices]

        return track_ids.cpu().numpy(),box_pred_per_image.cpu().numpy(),scores_per_image.cpu().numpy()

    def prepare_input(self,pre_features,cur_features):
        inps_pre_features=[]
        inps_cur_Features=[]
        for l_pre_feat,l_cur_feat in zip(pre_features,cur_features):
            inps_pre_features.append(torch.cat([l_pre_feat.clone(),l_cur_feat.clone()],dim=0))
            inps_cur_Features.append(torch.cat([l_cur_feat.clone(),l_cur_feat.clone()],dim=0))
        return (inps_pre_features,inps_cur_Features)

    # def get_targets_from_tracklet_db(self):
    #     ref_mask=self.tracklet_db[:,-1,:5].sum(-1)>0
    #     ref_bbox=deepcopy(self.tracklet_db[ref_mask,-1,:4])
    #     ref_track_ids=np.arange(len(self.tracklet_db))[ref_mask]
    #     return ref_bbox,ref_track_ids


def joint_stracks(tlista, tlistb):
    exists = {}
    res = []
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.track_id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res


def sub_stracks(tlista, tlistb):
    stracks = {}
    for t in tlista:
        stracks[t.track_id] = t
    for t in tlistb:
        tid = t.track_id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())

from sklearn.metrics.pairwise import cosine_similarity
def remove_duplicate_stracks(stracksa, stracksb):
    pdist = matching.iou_distance(stracksa, stracksb)
    # if len(stracksa)>0 and len(stracksb)>0:
    #     # fix a derection bug
    #     pcosdist=cosine_similarity(
    #         [track.mean[4:6] for track in stracksa],
    #         [track.mean[4:6] for track in stracksb])
    #     pdist=(pdist+pcosdist)/2
    
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(), list()
    for p, q in zip(*pairs):
        timep = stracksa[p].frame_id - stracksa[p].start_frame
        timeq = stracksb[q].frame_id - stracksb[q].start_frame
        if stracksa[p].mean is not None and stracksb[q].mean is not None:
            x,y=stracksa[p].mean[4:6],stracksa[p].mean[4:6]
            cosine_dist=1-np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y)+1e-06)
            if cosine_dist>0.15:
                continue
        if timep > timeq:
            dupb.append(q)
        else:
            dupa.append(p)
    resa = [t for i, t in enumerate(stracksa) if not i in dupa]
    resb = [t for i, t in enumerate(stracksb) if not i in dupb]
    return resa, resb
