# 比较方法实验

本模块包含两组与 AHA/CCEA 对照的实验脚本。

## Model Sweep

`model_sweep/` 对 MoA 和 Self-Refine 进行多模型 Smoke 与 Eval100。源码来自本会话中 `/work/home/PCB_AHA/other_methods/jinbin/model_sweep` 的最终快照。

```bash
cd /work/home/PCB_AHA/AHA_core_method/experiment/09_comparative_methods/model_sweep
bash run_model_sweep.sh --phase all --models available \
  --methods moa,self_refine --eval-limit 100 --model-workers 2 --resume
```

## Stage3 Compare

`stage3_compare/` 冻结 Baseline/Raw/Skill Candidate Cards，只比较 CCEA、ChatEval 与 ReConcile 的 Stage3。

```bash
cd /work/home/PCB_AHA/AHA_core_method/experiment/09_comparative_methods/stage3_compare
bash run_stage3_compare.sh --phase all --runs run1,run2,run3 \
  --arms ccea,chateval,reconcile \
  --model qwen/qwen3-vl-30b-a3b-instruct --resume
```

运行结果、冻结输入和第三方仓库不进入正式交付目录。
