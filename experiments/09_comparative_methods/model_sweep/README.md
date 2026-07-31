# MoA / Self-Refine Task2 model sweep

```bash
cd /work/home/PCB_AHA/AHA_core_method/experiment/09_comparative_methods/model_sweep
bash run_model_sweep.sh --phase all --models available --methods moa,self_refine \
  --eval-limit 100 --model-workers 2 --resume
```

The run performs a 10-arm smoke before eval100. `InternVL-3-78B` remains recorded as pending and is not substituted. A shared optional soft budget can be set with `--budget-usd`; already in-flight requests may cause a small overshoot.

```bash
watch -n 5 '/root/miniconda3/envs/work/bin/python /work/home/PCB_AHA/AHA_core_method/experiment/09_comparative_methods/model_sweep/watch_model_sweep.py --root /work/home/PCB_AHA/AHA_core_method/experiment/09_comparative_methods/model_sweep/runs/task2_eval100_model_sweep/full'
```
