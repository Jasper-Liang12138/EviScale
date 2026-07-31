# 复现 EviScale 704cc11 Eval100

本文档对应固定方法提交：

```text
704cc114bfcb0b642290a0dc97f8dae9b00763f6
```

本文档采用 EviScale 公开术语。后续仅术语更新的提交不改变该固定提交的算法、配置或发布包校验和。

已发布复现版本：

```text
Tag: aha-core-v6.0.0-repro-704cc11
Release: https://github.com/Jasper-Liang12138/PCB-AHA/releases/tag/aha-core-v6.0.0-repro-704cc11
```

参考实验使用：

```text
EviScale implementation: v6.0
Internal adjudication identifier: v5.0-source-grounded-clause-v1
Model: qwen/qwen3-vl-30b-a3b-instruct
Eval: Task2 seed13, 170 train + 50 val + 50 test
```

## 最短复现路径

```bash
git clone https://github.com/Jasper-Liang12138/PCB-AHA.git
cd PCB-AHA
pip install -e '.[task2]'
cp .env.example .env
```

在 `.env` 中填写：

```text
OPENROUTER_API_KEY=...
```

准备 Stanza 英文模型：

```bash
python -c "import stanza; stanza.download('en', processors='tokenize,pos,lemma,constituency')"
```

运行：

```bash
bash scripts/repro/reproduce_704cc11.sh
```

脚本会自动下载并校验 GitHub Release 中的最小复现包，然后执行完整：

```text
Source-Gated Exploration
-> Shared Atomic Evidence Construction and Auditing
-> Candidate-Closed Arbitration
-> Audit-Constrained Regeneration when needed
-> Eval100
```

已有中断结果时：

```bash
bash scripts/repro/reproduce_704cc11.sh --resume
```

## 最小复现包内容

发布资产：

```text
pcb-aha-704cc11-repro.tar.gz
pcb-aha-704cc11-repro.tar.gz.sha256
```

解压后：

```text
repro_data/task2_704cc11/
├── manifest/task2_seed13_170_50_50.jsonl
├── skill_bank/skill_bank.json
├── cache/task2_seed13.jsonl
├── images/
├── LICENSE_DATASET
├── requirements.lock
├── bundle.json
└── SHA256SUMS
```

该包只包含本次运行实际使用的 170 条训练经验和 100 条评测样本所引用的媒体，不包含完整原始数据集。Manifest、Skill Bank 和 representation cache 保持原始字节与 SHA256 不变。

`bundle.json` 同时记录：

- 方法提交与打包提交；
- 模型、采样、预算和并发参数；
- 训练、评测、媒体数量；
- 样本 ID 顺序摘要；
- 原始输入文件 SHA256；
- 打包环境的关键依赖版本。

## 维护者：重新生成发布包

只有在确认数据许可证允许重新分发后才能执行：

```bash
bash scripts/repro/build_704cc11_bundle.sh \
  /path/to/dataset-license-or-redistribution-permission
```

脚本会拒绝：

- 缺少许可证或授权文件；
- Manifest 中的绝对路径、远程 URI 或路径穿越；
- 缺失的训练或评测图片；
- 缺失 selected sample 的 representation cache；
- 非法或不完整的 bundle。

生成后先在干净目录验证：

```bash
python scripts/repro/bundle.py install \
  --archive dist/repro/pcb-aha-704cc11-repro.tar.gz \
  --destination /tmp/pcb-aha-repro-check \
  --sha256 "$(cut -d' ' -f1 dist/repro/pcb-aha-704cc11-repro.tar.gz.sha256)"
```

若需要重建或替换发布资产，再将两个文件上传到现有 GitHub Release：

```text
Tag: aha-core-v6.0.0-repro-704cc11
Repository: Jasper-Liang12138/PCB-AHA
```

归档 SHA256 已固定在：

```text
configs/repro/task2_704cc11_release.json
```

只有发布资产发生经审计的替换时才更新该文件；普通复现者无需执行本节。

下载器同时校验 Git 中固定的 SHA256 和 Release 随附的 SHA256；两者不一致时拒绝安装。

## 可复现范围

代码、输入、检索语料、Skill Bank、cache、提示词、预算和采样参数均固定。OpenRouter 托管模型可能在服务端更新，因此在线 VLM 输出不保证逐 token 完全一致；报告时应同时给出模型路由、运行时间、最终指标和运行 artifacts。

API 密钥、已有实验 trace、用户缓存和其他未使用数据不会进入 Git 或复现包。
