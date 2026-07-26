#!/usr/bin/env bash
set -euo pipefail

BASE_EXP="${BASE_EXP:-exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_baseline.py}"
TIR_EXP="${TIR_EXP:-exps/example/mot/rgbt_guided/yolox_x_diffusion_track_vtmot_person_tir_head.py}"

BASE_CKPT="${BASE_CKPT:-DiffusionTrack_outputs/vt_person_mot_baseline_num500/best_mota_ckpt.pth.tar}"
TIR_CKPT="${TIR_CKPT:-DiffusionTrack_outputs/vt_person_mot_tir_head_num500/best_mota_ckpt.pth.tar}"
TRACKEVAL_DIR="${TRACKEVAL_DIR:-TrackEval}"

NUM_BOXES="${NUM_BOXES:-500}"
SAME_THRESH="${SAME_THRESH:-0.9}"
EXP_PREFIX="${EXP_PREFIX:-vt_person_tir_unified_num500}"
LOG_DIR="${LOG_DIR:-DiffusionTrack_results/${EXP_PREFIX}_eval_logs}"
SUMMARY="${LOG_DIR}/overall_summary.txt"

mkdir -p "${LOG_DIR}"
: > "${SUMMARY}"

for ckpt in "${BASE_CKPT}" "${TIR_CKPT}"; do
    if [[ ! -f "${ckpt}" ]]; then
        echo "Missing checkpoint: ${ckpt}" >&2
        exit 1
    fi
done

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
    local group="$1"
    local name="$2"
    local exp_file="$3"
    local ckpt="$4"
    local depth_ablation="$5"
    local disable_depth="$6"
    shift 6

    local expn="${EXP_PREFIX}_${group}_${name}"
    local log_file="${LOG_DIR}/${group}_${name}.log"
    local metrics_file="DiffusionTrack_results/${expn}/metrics_summary.txt"

    {
        echo "===== ${group}/${name} ====="
        echo "expn=${expn}"
        echo "exp_file=${exp_file}"
        echo "ckpt=${ckpt}"
        echo "num_boxes=${NUM_BOXES} same_thresh=${SAME_THRESH} depth_ablation=${depth_ablation} disable_depth=${disable_depth}"
        echo "extra_args=$*"
    } | tee -a "${SUMMARY}"

    if [[ -f "${metrics_file}" ]]; then
        echo "Skipping existing result: ${metrics_file}" | tee -a "${SUMMARY}"
    else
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
                "$@" \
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
                "$@" \
                2>&1 | tee "${log_file}"
        fi
    fi

    extract_overall "${expn}" "${log_file}" | tee -a "${SUMMARY}"
    run_trackeval "${expn}" "${group}_${name}"
    echo "" | tee -a "${SUMMARY}"
}

# Group 1: RGB-only baseline.
run_eval "baseline" "rgb" "${BASE_EXP}" "${BASE_CKPT}" "none" "0"

# Group 2: TIR-conditioned head with the real infrared input.
run_eval "tir_head" "real" "${TIR_EXP}" "${TIR_CKPT}" "none" "0"

# Group 3: TIR input ablations.
run_eval "tir_ablation" "off" "${TIR_EXP}" "${TIR_CKPT}" "none" "1"
run_eval "tir_ablation" "zero" "${TIR_EXP}" "${TIR_CKPT}" "zero" "0"
run_eval "tir_ablation" "one" "${TIR_EXP}" "${TIR_CKPT}" "one" "0"
run_eval "tir_ablation" "random" "${TIR_EXP}" "${TIR_CKPT}" "random" "0"
run_eval "tir_ablation" "shuffle" "${TIR_EXP}" "${TIR_CKPT}" "shuffle" "0"

# Group 4: TIR-assisted association. The argument names are depth-* because
# the tracker reuses the same prior interface for depth and infrared maps.
run_eval "tir_assoc" "hist_cost_l005" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-assoc-mode cost \
    --depth-assoc-feature hist \
    --depth-assoc-lambda 0.05

run_eval "tir_assoc" "hist_cost_l010" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-assoc-mode cost \
    --depth-assoc-feature hist \
    --depth-assoc-lambda 0.10

run_eval "tir_assoc" "hist_ambiguous_l005_m005" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-assoc-mode ambiguous \
    --depth-assoc-feature hist \
    --depth-assoc-lambda 0.05 \
    --depth-assoc-margin 0.05

run_eval "tir_assoc" "hist_gate_c070_d025" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-assoc-mode gate \
    --depth-assoc-feature hist \
    --depth-assoc-cost-thresh 0.70 \
    --depth-assoc-depth-thresh 0.25

run_eval "tir_assoc" "hist_gate_c070_d030" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-assoc-mode gate \
    --depth-assoc-feature hist \
    --depth-assoc-cost-thresh 0.70 \
    --depth-assoc-depth-thresh 0.30

run_eval "tir_assoc" "hist_gate_reactivation_c070_d025" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-assoc-mode gate \
    --depth-assoc-scope reactivation \
    --depth-assoc-feature hist \
    --depth-assoc-cost-thresh 0.70 \
    --depth-assoc-depth-thresh 0.25

run_eval "tir_assoc" "hist_gate_fallback_c070_d025" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-assoc-mode gate_fallback \
    --depth-assoc-feature hist \
    --depth-assoc-cost-thresh 0.70 \
    --depth-assoc-depth-thresh 0.25

# Group 5: TIR-guided random proposal initialization / renewal.
# keep-size means TIR only changes proposal centers, not proposal box scale.
run_eval "tir_init" "fg_init_r010_q080_keep_size" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-fg-init \
    --depth-fg-stage init \
    --depth-fg-ratio 0.10 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

run_eval "tir_init" "fg_init_r020_q080_keep_size" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-fg-init \
    --depth-fg-stage init \
    --depth-fg-ratio 0.20 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

run_eval "tir_init" "fg_init_r030_q080_keep_size" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-fg-init \
    --depth-fg-stage init \
    --depth-fg-ratio 0.30 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

run_eval "tir_init" "fg_init_r020_q090_keep_size" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-fg-init \
    --depth-fg-stage init \
    --depth-fg-ratio 0.20 \
    --depth-fg-quantile 0.90 \
    --depth-fg-keep-size

run_eval "tir_init" "fg_renewal_r020_q080_keep_size" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-fg-init \
    --depth-fg-stage renewal \
    --depth-fg-ratio 0.20 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

run_eval "tir_init" "fg_both_r020_q080_keep_size" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-fg-init \
    --depth-fg-stage both \
    --depth-fg-ratio 0.20 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

# Group 6: Full setting, combining TIR-assisted association and TIR-guided
# proposal initialization.
run_eval "full" "hist_gate_c070_d025_fg_init_r020_q080_keep_size" "${TIR_EXP}" "${TIR_CKPT}" "none" "0" \
    --depth-assoc-mode gate \
    --depth-assoc-feature hist \
    --depth-assoc-cost-thresh 0.70 \
    --depth-assoc-depth-thresh 0.25 \
    --depth-fg-init \
    --depth-fg-stage init \
    --depth-fg-ratio 0.20 \
    --depth-fg-quantile 0.80 \
    --depth-fg-keep-size

echo "Saved summary to ${SUMMARY}"
