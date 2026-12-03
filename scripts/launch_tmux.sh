#!/usr/bin/env bash
set -euo pipefail
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE=${1:?usage: launch_tmux.sh prepare|pilot|full|latency|analyze}
cd "$P"; mkdir -p logs

case "$STAGE" in
  pilot) RUN=pilot; ARGS="--limit 50 --run-name pilot"; Q="--run-name pilot --limit 50 --max-steps 30" ;;
  full)  RUN=main;  ARGS="--run-name main"; Q="--run-name main" ;;
  prepare|analyze|latency) RUN=main; ARGS=""; Q="" ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac

start() {
  local name=$1 cmd=$2
  if tmux has-session -t "$name" 2>/dev/null; then
    echo "!! session $name already exists (attach or kill it: tmux kill-session -t $name)"; return
  fi
  tmux new-session -d -s "$name" tcsh
  tmux send-keys -t "$name" "cd $P" Enter
  tmux send-keys -t "$name" "$cmd" Enter
  echo "started $name"
}
log() { echo "logs/${STAGE}_$1.log"; }
worker() { echo "source activate_train.csh && python -m bp13.queue --gpu $1 $Q |& tee -a $(log queue_gpu$1)"; }

if [[ "$STAGE" == "prepare" ]]; then
  start bp13-prep "source activate_project.csh && python -m bp13.data |& tee -a $(log data) && python -m bp13.records |& tee -a $(log records) && echo PREPARE-DONE"
  exit 0
fi
if [[ "$STAGE" == "analyze" ]]; then
  start bp13-analyze "source activate_project.csh && python -m bp13.analyze --run-name main |& tee -a $(log analyze) && echo ANALYZE-DONE"
  exit 0
fi
if [[ "$STAGE" == "latency" ]]; then
  start bp13-lat-gpu "source activate_train.csh && setenv CUDA_VISIBLE_DEVICES 0 && python -m bp13.latency --device cuda |& tee -a $(log gpu); echo LAT-GPU-DONE"
  start bp13-lat-cpu "source activate_cpu.csh && setenv CUDA_VISIBLE_DEVICES '' && python -m bp13.latency --device cpu --threads 36 |& tee -a $(log cpu); echo LAT-CPU-DONE"
  exit 0
fi

start bp13-gpu0 "source activate_clef.csh && setenv CUDA_VISIBLE_DEVICES 0 && python -m bp13.runners.clef --variant clef $ARGS |& tee -a $(log gpu0_clef); $(worker 0); echo GPU0-DONE"
start bp13-gpu1 "source activate_clef.csh && setenv CUDA_VISIBLE_DEVICES 1 && python -m bp13.runners.clef --variant clef_flash $ARGS |& tee -a $(log gpu1_clef_flash); source activate_train.csh && python -m bp13.queue --gpu 1 --only-base $Q |& tee -a $(log gpu1_base); setenv CUDA_VISIBLE_DEVICES 1 && python -m bp13.runners.modernbert $ARGS |& tee -a $(log gpu1_modernbert); $(worker 1); echo GPU1-DONE"
start bp13-gpu2 "$(worker 2); echo GPU2-DONE"
start bp13-gpu3 "source activate_pplx.csh && setenv CUDA_VISIBLE_DEVICES 3 && python -m bp13.runners.pplx $ARGS |& tee -a $(log gpu3_pplx); $(worker 3); echo GPU3-DONE"
start bp13-cpu "source activate_project.csh && python -m bp13.runners.api --provider jev $ARGS |& tee -a $(log cpu_jev); echo CPU-DONE"
start bp13-pplxapi "source activate_project.csh && python -m bp13.runners.api --provider pplx_api $ARGS |& tee -a $(log cpu_pplx_api); echo PPLXAPI-DONE"
if [[ "$STAGE" == "full" ]]; then start bp13-finish "bash scripts/finish_after_run.sh |& tee -a logs/full_finish.log"; fi
echo "All sessions started. Monitor with: bash scripts/status.sh"
