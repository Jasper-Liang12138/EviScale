# PCB-Bench Data Preparation

EviScale uses a fixed 100-question CQ subset from the official PCB-Bench
repository. The upstream dataset is not copied into this repository. Obtain it
from [digailab/PCB-Bench](https://github.com/digailab/PCB-Bench.git), pinned to
commit `7a4e48505c3f80b107dd798ee9ff71898886f4a9`.

The pinned upstream checkout currently has no standalone `LICENSE` file. EviScale
does not redistribute or relicense its questions or images. Follow the upstream
repository and source-data terms when obtaining and using the data.

## Prepare Eval100

```bash
git clone https://github.com/digailab/PCB-Bench.git /path/to/PCB-Bench
git -C /path/to/PCB-Bench checkout 7a4e48505c3f80b107dd798ee9ff71898886f4a9

python scripts/data/prepare_pcb_bench.py \
  --source /path/to/PCB-Bench \
  --output-dir /path/to/eviscale-data
```

The script performs no network access. It verifies the two official multiple-
choice source files, the frozen selection in `formal_selection.tsv`, the image
paths, and the final sample-ID and manifest digests. It writes:

```text
task2_formal_270.jsonl  # 170 train + 50 val + 50 test; used by EviScale
task2_eval100.jsonl     # 50 val + 50 test; used by comparison baselines
build.json              # checksums and upstream provenance only
```

Use the upstream Task2 directory as the image root because generated image URIs
remain relative to `Task2-Image-Text-QA_and_CQ_evaluation`:

```text
image_root=/path/to/PCB-Bench/Task2-Image-Text-QA_and_CQ_evaluation
manifest=/path/to/eviscale-data/task2_formal_270.jsonl
```

Expected checksums are recorded in [checksums.json](checksums.json). The
selection file contains the canonical sample ID, split, and source record for
all 270 formal samples. No original question or image is stored in that file.

## Citation

```bibtex
@inproceedings{lipcb,
  title={PCB-Bench: Benchmarking LLMs for Printed Circuit Board Placement and Routing},
  author={Li, Jindong and Chen, Lianrong and Yang, Bin and Zhu, Jiadong and Wang, Ying and Ma, Yuzhe and Yang, Menglin},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026}
}
```

See the [project page](https://digailab.github.io/PCB-Bench/) and
[OpenReview paper](https://openreview.net/forum?id=Q5QLu7XTWx) for upstream
benchmark details.
