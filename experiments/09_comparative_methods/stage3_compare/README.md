# Fixed Candidate Cards Stage-3 comparison

This directory freezes the existing Baseline/Raw/Skill Candidate Cards and compares only CCEA v4.2, ChatEval, and ReConcile Stage 3. It does not modify PCB-AHA or any upstream baseline repository.

```bash
cd /work/home/PCB_AHA/AHA_core_method/experiment/09_comparative_methods/stage3_compare
bash run_stage3_compare.sh --phase all --runs run1,run2,run3 \
  --arms ccea,chateval,reconcile --model qwen/qwen3-vl-30b-a3b-instruct --resume
```

Live progress and accuracy:

```bash
watch -n 5 '/root/miniconda3/envs/work/bin/python /work/home/PCB_AHA/AHA_core_method/experiment/09_comparative_methods/stage3_compare/watch_stage3.py --root /work/home/PCB_AHA/AHA_core_method/experiment/09_comparative_methods/stage3_compare/runs/stage3_compare_v42'
```

Run only input preparation/offline validation with `--phase prepare`. Pilot results are copied into full traces and are not billed twice. A failed pilot integrity gate prevents full execution.
Use `--phase smoke` to run the same single frozen record through all selected arms before the pilot.
