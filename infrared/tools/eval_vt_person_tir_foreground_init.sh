#!/usr/bin/env bash
set -euo pipefail

TIR_EXP="${TIR_EXP:-exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_tir_head.py}"
TIR_CKPT="${TIR_CKPT:-DiffusionTrack_outputs/vt_person_mot_tir_head_num500/best_mota_ckpt.pth.tar}"
TRACKEVAL_DIR="${TRACKEVAL_DIR:-TrackEval}"

NUM_BOXES="${NUM_BOXES:-500}"
SAME_THRESH="${SAME_THRESH:-0.9}"
EXP_PREFIX="${EXP_PREFIX:-vt_person_tir_fg_init_num500}"
LOG_DIR="${LOG_DIR:-DiffusionTrack_results/${EXP_PREFIX}_eval_logs}"
SUMMARY="${LOG_DIR}/overall_summary.txt"

mkdir -p "${LOG_DIR}"
: > "${SUMMARY}"

if [[ ! -f "${TIR_CKPT}" ]]; then
    echo "Missing checkpoint: ${TIR_CKPT}" >&2
    exit 1
fi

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
    shift
    local expn="${EXP_PREFIX}_${name}"
    local log_file="${LOG_DIR}/${name}.log"
    local metrics_file="DiffusionTrack_results/${expn}/metrics_summary.txt"

    {
        echo "===== ${name} ====="
        echo "expn=${expn}"
        echo "exp_file=${TIR_EXP}"
        echo "ckpt=${TIR_CKPT}"
        echo "num_boxes=${NUM_BOXES} same_thresh=${SAME_THRESH}"
        echo "extra_args=$*"
    } | tee -a "${SUMMARY}"

    if [[ -f "${metrics_file}" ]]; then
        echo "Skipping existing result: ${metrics_file}" | tee -a "${SUMMARY}"
    else
        python tools/track.py \
            -f "${TIR_EXP}" \
            -c "${TIR_CKPT}" \
            -expn "${expn}" \
            -b 1 \
            -d 1 \
            --no-fuse \
            --skip-det-eval \
            --num-boxes "${NUM_BOXES}" \
            --same-thresh "${SAME_THRESH}" \
            "$@" 2>&1 | tee "${log_file}"
    fi

    extract_overall "${expn}" "${log_file}" | tee -a "${SUMMARY}"
    run_trackeval "${expn}" "${name}"
    echo "" | tee -a "${SUMMARY}"
}

run_eval "none"

run_eval "tir_fg_init_r010_q080_keep_size" \
    --depth-fg-init \
    --depth-fg-stage init \
    --depth-fg-ratio 0.10 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

run_eval "tir_fg_init_r020_q080_keep_size" \
    --depth-fg-init \
    --depth-fg-stage init \
    --depth-fg-ratio 0.20 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

run_eval "tir_fg_init_r030_q080_keep_size" \
    --depth-fg-init \
    --depth-fg-stage init \
    --depth-fg-ratio 0.30 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

run_eval "tir_fg_init_r020_q090_keep_size" \
    --depth-fg-init \
    --depth-fg-stage init \
    --depth-fg-ratio 0.20 \
    --depth-fg-quantile 0.90 \
    --depth-fg-keep-size

run_eval "tir_fg_renewal_r020_q080_keep_size" \
    --depth-fg-init \
    --depth-fg-stage renewal \
    --depth-fg-ratio 0.20 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

run_eval "tir_fg_both_r020_q080_keep_size" \
    --depth-fg-init \
    --depth-fg-stage both \
    --depth-fg-ratio 0.20 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

run_eval "tir_fg_init_r020_q080_hist_gate_c070_d025" \
    --depth-fg-init \
    --depth-fg-stage init \
    --depth-fg-ratio 0.20 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size \
    --depth-assoc-mode gate \
    --depth-assoc-feature hist \
    --depth-assoc-cost-thresh 0.70 \
    --depth-assoc-depth-thresh 0.25

echo "Saved summary to ${SUMMARY}"
