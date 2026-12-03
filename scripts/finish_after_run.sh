#!/usr/bin/env bash
P="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$P"
sleep 180
idle=0
while [ $idle -lt 4 ]; do
  if pgrep -u "$USER" -f "[p]ython -m bp13\.(runners|queue|student)" >/dev/null; then idle=0; else idle=$((idle+1)); fi
  sleep 30
done
echo "runners finished $(date)"
tcsh -c 'source activate_project.csh && setenv PPLX_CONCURRENCY 4 && setenv JEV_CONCURRENCY 4 && python -m bp13.runners.api --provider pplx_api --run-name main && python -m bp13.runners.api --provider jev --run-name main' |& tee -a logs/full_api_resume.log
tcsh -c 'source activate_project.csh && python scripts/pplx_verify.py main' |& tee -a logs/full_pplx_verify.log
tcsh -c 'source activate_train.csh && setenv CUDA_VISIBLE_DEVICES 0 && python -m bp13.latency --device cuda' |& tee -a logs/full_latency_gpu.log &
tcsh -c "source activate_cpu.csh && setenv CUDA_VISIBLE_DEVICES '' && python -m bp13.latency --device cpu --threads 36" |& tee -a logs/full_latency_cpu.log &
wait
echo "latency finished $(date)"
bash scripts/status.sh > logs/full_status_final.txt
tcsh -c 'source activate_project.csh && python -m bp13.analyze --run-name main' |& tee -a logs/full_analyze.log
echo "FINISH-DONE $(date)" | tee -a logs/full_analyze.log
