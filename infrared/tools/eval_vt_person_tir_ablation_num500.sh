#!/usr/bin/env bash
set -euo pipefail

BASE_EXP="exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_baseline.py"
TIR_EXP="exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_tir_head.py"

BASE_CKPT="${BASE_CKPT:-DiffusionTrack_outputs/vt_person_mot_baseline_num500/best_mota_ckpt.pth.tar}"
TIR_CKPT="${TIR_CKPT:-DiffusionTrack_outputs/vt_person_mot_tir_head_num500/best_mota_ckpt.pth.tar}"
TRACKEVAL_DIR="${TRACKEVAL_DIR:-TrackEval}"

NUM_BOXES="${NUM_BOXES:-500}"
SAME_THRESH="${SAME_THRESH:-0.9}"
LOG_DIR="${LOG_DIR:-DiffusionTrack_results/vt_person_tir_num500_ablation_eval_logs}"
SUMMARY="${LOG_DIR}/overall_summary.txt"

mkdir -p "${LOG_DIR}"
: > "${SUMMARY}"

extract_overall() {
    local expn="$1"
    local log_file="$2"
    local metrics_file="DiffusionTrack_results/${expn}/metrics_summary.txt"

    if [[ -f "${metrics_file}" ]]; then
        grep -E "^OVERALL[[:space:]]" "${metrics_file}" | tail -n 1
    else
        grep -E "^OVERALL[[:space:]]" "${log_file}" | tail -n 1 || true
    fi
}

run_trackeval() {
    local expn="$1"
    local name="$2"
    local result_dir="DiffusionTrack_results/${expn}/track_results"
    local trackeval_work_dir="${LOG_DIR}/trackeval/${name}"
    local trackeval_log="${LOG_DIR}/${name}_trackeval.log"
    local trackeval_summary="${trackeval_work_dir}/trackers/${expn}/pedestrian_summary.txt"

    {
        echo "TrackEval work_dir=${trackeval_work_dir}"
        echo "TrackEval log=${trackeval_log}"
    } | tee -a "${SUMMARY}"

    python tools/eval_trackeval_vt_person.py \
        --result-dir "${result_dir}" \
        --tracker-name "${expn}" \
        --work-dir "${trackeval_work_dir}" \
        --trackeval-dir "${TRACKEVAL_DIR}" \
        2>&1 | tee "${trackeval_log}"

    if [[ -f "${trackeval_summary}" ]]; then
        echo "TrackEval pedestrian_summary:" | tee -a "${SUMMARY}"
        cat "${trackeval_summary}" | tee -a "${SUMMARY}"
    else
        echo "TrackEval summary not found: ${trackeval_summary}" | tee -a "${SUMMARY}"
        return 1
    fi
}

run_eval() {
    local name="$1"
    local exp_file="$2"
    local ckpt="$3"
    local depth_ablation="$4"
    local disable_depth="$5"
    local expn="vt_person_tir_ablation_num500_${name}"
    local log_file="${LOG_DIR}/${name}.log"

    {
        echo "===== ${name} ====="
        echo "expn=${expn}"
        echo "exp_file=${exp_file}"
        echo "ckpt=${ckpt}"
        echo "num_boxes=${NUM_BOXES} same_thresh=${SAME_THRESH} depth_ablation=${depth_ablation} disable_depth=${disable_depth}"
    } | tee -a "${SUMMARY}"

    if [[ "${disable_depth}" == "1" ]]; then
        python tools/track.py \
            -f "${exp_file}" \
            -c "${ckpt}" \
            -expn "${expn}" \
            -b 1 \
            -d 1 \
            --no-fuse \
            --skip-det-eval \
            --num-boxes "${NUM_BOXES}" \
            --same-thresh "${SAME_THRESH}" \
            --depth-ablation "${depth_ablation}" \
            disable_depth_at_eval True \
            2>&1 | tee "${log_file}"
    else
        python tools/track.py \
            -f "${exp_file}" \
            -c "${ckpt}" \
            -expn "${expn}" \
            -b 1 \
            -d 1 \
            --no-fuse \
            --skip-det-eval \
            --num-boxes "${NUM_BOXES}" \
            --same-thresh "${SAME_THRESH}" \
            --depth-ablation "${depth_ablation}" \
            2>&1 | tee "${log_file}"
    fi

    extract_overall "${expn}" "${log_file}" | tee -a "${SUMMARY}"
    run_trackeval "${expn}" "${name}"
    echo "" | tee -a "${SUMMARY}"
}

run_eval "baseline" "${BASE_EXP}" "${BASE_CKPT}" "none" "0"
run_eval "tir_real" "${TIR_EXP}" "${TIR_CKPT}" "none" "0"
run_eval "tir_off" "${TIR_EXP}" "${TIR_CKPT}" "none" "1"
run_eval "tir_zero" "${TIR_EXP}" "${TIR_CKPT}" "zero" "0"
run_eval "tir_one" "${TIR_EXP}" "${TIR_CKPT}" "one" "0"
run_eval "tir_random" "${TIR_EXP}" "${TIR_CKPT}" "random" "0"
run_eval "tir_shuffle" "${TIR_EXP}" "${TIR_CKPT}" "shuffle" "0"

echo "Saved summary to ${SUMMARY}"
