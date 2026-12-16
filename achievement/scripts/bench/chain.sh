#!/bin/bash
# usage (host): GLM53_MODEL_PATH=/path/to/GLM-5.3-NVFP4 K3_MODEL_PATH=/path/to/Kimi-K3 \
#   K3_DRAFT_MODEL_PATH=/path/to/Kimi-K3-DSpark scripts/bench/chain.sh [<out dir>]
#   (default out/bench-<UTC date>; STAGES="..." picks a subset; MODEL_PATH / DRAFT_MODEL_PATH work as single-model fallbacks)
# Every number docs/RESULTS.md section 0 publishes, measured again, one stage after the other under the host GPU
# locks (all eight GPUs, or four for the NV-GLM-5.3-DP4TP4 stages). Then: python3 scripts/bench/collect.py <out dir>.
# Stages, in order (hours are the 2026-12-07 run's):
#   howto_glm / howto_dp4 / howto_k3   README "How to run": launch, the curl, pkill by port (5-7 min each)
#   ab        NV-GLM-5.3-TP8 single prompts 1k / 10k, ours then stock (10 min)
#   long      NV-GLM-5.3-TP8 single prompts 100k (128k server) and 1M (1M server), ours and stock (25 min)
#   bs1       NV-GLM-5.3-TP8 AgentX conc 1, k = 3, simulated accept 2.99, mixed node, ours and stock (50 min)
#   dp4       NV-GLM-5.3-DP4TP4 fake-PD decode node, AgentX conc 128: ours, ops-off baseline, stock (1.5 h)
#   dp4gpqa   NV-GLM-5.3-DP4TP4 GPQA x 3, ours (GPUs 0-3) and stock (4-7) side by side (45 min)
#   k3        NV-Kimi-K3-TP8DCP8EP8 fake-PD decode node, AgentX conc 64: ours, stock (1 h)
#   k3mixed   NV-Kimi-K3-TP8DCP8EP8 mixed node: greedy 16 questions + bs 40 decode bench, ours, stock (20 min)
#   pd        NV-GLM-5.3-DP4TP4 real 1P1D PD over RDMA: GPQA + AgentX, ours, stock (2 h)
#   k3gpqa    NV-Kimi-K3-TP8DCP8EP8 GPQA x 3, ours, stock (2 h)
#   bs1gpqa   NV-GLM-5.3-TP8 GPQA x 1 at concurrency 1, ours, stock (5 h)
W=$(cd "$(dirname "$0")/../.." && pwd)
R=$(realpath -m "${1:-$W/out/bench-$(date -u +%Y%m%d)}")
B=$W/scripts/bench
cd "$W"
L8=scripts/lock_run.sh; L4=scripts/lock4_run.sh
GLM_MP=${GLM53_MODEL_PATH:-${MODEL_PATH:-}}
K3_MP=${K3_MODEL_PATH:-${MODEL_PATH:-}}
K3_DMP=${K3_DRAFT_MODEL_PATH:-${DRAFT_MODEL_PATH:-}}
mkdir -p "$R"/{howto,ab,long,bs1,dp4,gpqa,k3,k3mixed,pd}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$R/chain.log"; }
# the ops-off baseline: our route with every operator off (the 2026-11 acceptance's DP4 baseline)
OPSOFF="GLM53_FUSED_LAYER_IDX=0 GLM53_FUSED_LAYER_NOIDX=0 GLM53_FUSED_ATTN_IDX=0 GLM53_FUSED_ATTN_NOIDX=0 GLM53_FUSED_MOE=0 GLM53_FUSED_FFN=0 GLM53_FUSED_LAYER=0 GLM53_FUSED_MTP_ATTN=0 GLM53_FUSED_MTP_MOE=0 GLM53_FUSED_MTP_EXTEND=0 GLM53_FUSED_MTP_CHAIN=0 GLM53_WEIGHT_LAYOUT=native GLM53_FAKEPD_FILL_INDEX=1"
STAGES=${STAGES:-howto_glm ab long bs1 howto_dp4 dp4 dp4gpqa howto_k3 k3 k3mixed pd k3gpqa bs1gpqa}
log "chain start HEAD $(git -C "$W" rev-parse --short HEAD) out $R STAGES=$STAGES"
for s in $STAGES; do
  log "stage $s start"
  case $s in
    howto_glm) MODEL_PATH="$GLM_MP" $L8 "$R/howto/lock.log" bash "$B/howto.sh" "$R/howto" glm ;;
    howto_dp4) MODEL_PATH="$GLM_MP" GPUS=0,1,2,3 $L4 "$R/howto/lock.log" bash "$B/howto.sh" "$R/howto" dp4 ;;
    howto_k3)  MODEL_PATH="$K3_MP" DRAFT_MODEL_PATH="$K3_DMP" $L8 "$R/howto/lock.log" bash "$B/howto.sh" "$R/howto" k3 ;;
    ab)        MODEL_PATH="$GLM_MP" $L8 "$R/ab/lock.log" scripts/nv_glm53_tp8/ab.sh "$R/ab" > "$R/ab/driver.log" 2>&1 ;;
    long)      MODEL_PATH="$GLM_MP" $L8 "$R/long/lock.log" bash "$B/glm53_tp8_long.sh" "$R/long" > "$R/long/driver.log" 2>&1 ;;
    bs1)       for r in ours stock; do
                 MODEL_PATH="$GLM_MP" K=3 ROUTE=$r $L8 "$R/bs1/lock.log" bash "$B/glm53_tp8_agentx.sh" "$R/bs1" "bs1$r" > "$R/bs1/bs1$r.driver.log" 2>&1
               done ;;
    dp4)       MODEL_PATH="$GLM_MP" GPUS=0,1,2,3 VER=0523p XENV="GLM53_FAKEPD_FILL_INDEX=1" $L4 "$R/dp4/lock.log" \
                 bash "$B/fakepd_glm53_dp4tp4.sh" "$R/dp4" dp4ours > "$R/dp4/dp4ours.driver.log" 2>&1
               MODEL_PATH="$GLM_MP" GPUS=0,1,2,3 VER=0523p XENV="$OPSOFF" $L4 "$R/dp4/lock.log" \
                 bash "$B/fakepd_glm53_dp4tp4.sh" "$R/dp4" dp4opsoff > "$R/dp4/dp4opsoff.driver.log" 2>&1
               MODEL_PATH="$GLM_MP" GPUS=0,1,2,3 VER=0523 $L4 "$R/dp4/lock.log" \
                 bash "$B/fakepd_glm53_dp4tp4.sh" "$R/dp4" dp4stock > "$R/dp4/dp4stock.driver.log" 2>&1 ;;
    dp4gpqa)   MODEL_PATH="$GLM_MP" MODEL=dp4 ROUTE=ours GPUS=0,1,2,3 $L4 "$R/gpqa/lock.dp4ours.log" \
                 bash "$B/gpqa.sh" "$R/gpqa" dp4ours > "$R/gpqa/dp4ours.driver.log" 2>&1 &
               sleep 30
               MODEL_PATH="$GLM_MP" MODEL=dp4 ROUTE=stock GPUS=4,5,6,7 PORT=30950 NCCL=47350 $L4 "$R/gpqa/lock.dp4stock.log" \
                 bash "$B/gpqa.sh" "$R/gpqa" dp4stock > "$R/gpqa/dp4stock.driver.log" 2>&1 &
               wait ;;
    k3)        for v in 0523p:k3ours 0523:k3stock; do
                 MODEL_PATH="$K3_MP" DRAFT_MODEL_PATH="$K3_DMP" VER=${v%%:*} $L8 "$R/k3/lock.log" bash "$B/fakepd_kimik3.sh" "$R/k3" "${v#*:}" > "$R/k3/${v#*:}.driver.log" 2>&1
               done ;;
    k3mixed)   MODEL_PATH="$K3_MP" DRAFT_MODEL_PATH="$K3_DMP" STEPS="greedy bench" PORT=31200 $L8 "$R/k3mixed/lock.log" bash "$B/kimik3_mixed.sh" "$R/k3mixed" ours ROUTE=ours K3_ROUTE_CHECK=1
               MODEL_PATH="$K3_MP" DRAFT_MODEL_PATH="$K3_DMP" STEPS="greedy bench" PORT=31200 $L8 "$R/k3mixed/lock.log" bash "$B/kimik3_mixed.sh" "$R/k3mixed" stock ROUTE=stock ;;
    pd)        for r in ours stock; do
                 MODEL_PATH="$GLM_MP" MODE=gpqa,agentx ROUTE=$r $L8 "$R/pd/lock.log" bash "$B/pd1p1d_glm53_dp4tp4.sh" "$R/pd" $r > "$R/pd/$r.driver.log" 2>&1
               done ;;
    k3gpqa)    for r in ours stock; do
                 MODEL_PATH="$K3_MP" DRAFT_MODEL_PATH="$K3_DMP" MODEL=k3 ROUTE=$r $L8 "$R/gpqa/lock.k3$r.log" bash "$B/gpqa.sh" "$R/gpqa" "k3$r" > "$R/gpqa/k3$r.driver.log" 2>&1
               done ;;
    bs1gpqa)   for r in ours stock; do
                 MODEL_PATH="$GLM_MP" MODEL=bs1 ROUTE=$r ROUNDS=1 $L8 "$R/gpqa/lock.bs1$r.log" bash "$B/gpqa.sh" "$R/gpqa" "bs1$r" > "$R/gpqa/bs1$r.driver.log" 2>&1
               done ;;
    *) log "unknown stage $s" ;;
  esac
  log "stage $s end rc=$?"
done
log "chain done"
