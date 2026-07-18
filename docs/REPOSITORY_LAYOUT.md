# Repository Layout / 仓库目录说明

```text
pcb_aha/                 clean task-neutral framework / 干净通用框架
  adapters/              task integrations / 任务适配
  stages/                EA, SHG, CCEA algorithms / 三阶段算法
skill_builders/          task-specific Bank builders / Skill 构建插件
  task2/simple_kimi_v1/  formal Task2 two-level Kimi Builder / Task2 正式两级 Kimi Builder
scripts/aha/             stable release CLIs / 稳定正式命令
configs/                 versioned run configurations / 版本化运行配置
tests/                   unit and characterization tests / 单测与行为刻画
docs/                    architecture and contributor docs / 架构与协作文档
```

Do not place exploratory scripts in `pcb_aha/` or `scripts/aha/`. Use a dedicated experiment worktree and an `experiments/<name>/` directory. Write generated outputs only to `/work/home/PCB_AHA/artifacts/<tier>/<run_id>/`; shared representations go to `/work/home/PCB_AHA/cache/`; datasets remain read-only under `/work/home/PCB_AHA/data/`.

不要把临时实验脚本放进 `pcb_aha/` 或 `scripts/aha/`。请使用独立实验 worktree，并放入 `experiments/<name>/`。生成结果只写入 `/work/home/PCB_AHA/artifacts/<tier>/<run_id>/`，公共表示缓存写入 `/work/home/PCB_AHA/cache/`，数据集在 `/work/home/PCB_AHA/data/` 中保持只读。
