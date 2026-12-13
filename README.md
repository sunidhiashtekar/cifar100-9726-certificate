# A replayable certificate for CIFAR-100 property 9726

For every image in the released 3,072-coordinate input box, class 75 scores strictly above every other class on the VNN-COMP CIFAR-100 1.0 ResNet Medium. The existential VNN-LIB query asks for a rival that ties or wins. Its verdict is **UNSAT** under real-valued ONNX operator semantics.

The 2026 results shortlist contained no solving entry for this case. NNV had already reported UNSAT in 2025 on the same network and property. The decompressed inputs match across editions. This contribution supplies a certificate another researcher can replay for that earlier verdict. [2025 NNV results](https://github.com/VNN-COMP/vnncomp2025_results/blob/ea89fbc2518b6729f17c96eeec22c56c88e496a9/nnv/2025_cifar100_2024/results.csv) · [2026 competition results](https://github.com/VNN-COMP/vnncomp2026_results/tree/eea564f5d0a8751d8321a409214db14d03f452b8) · [Official benchmark release](https://github.com/VNN-COMP/vnncomp2026_benchmarks/tree/303f2327a8e8411efc4457da03d2016ce42733cf/benchmarks/cifar100_2024/1.0)

## What the certificate checks

An initial integer calculation excludes 98 rivals. For the last rival, class 7, the checker covers the input box with 41 terminal regions from a binary split on ReLU activation signs. The original envelope bounds suffice on 28 regions. On the other 13, the checker evaluates which ReLU cuts can be tight simultaneously. Groups contain at most eight gates. The checker enumerates the activation choices within each group and uses integer box bounds on the original graph to reduce the upper score difference. The worst remaining upper bound on score(7) minus score(75) is **−18,521,336 / 68,719,476,736**. Every admissible input therefore has a gap of at least **0.00026952** to every rival.

HiGHS proposed multipliers during discovery. Replay checks the integer multipliers, the two branches of every split, rounding allowances, and model and specification hashes. The model calculation runs in Python and C++. Fourteen local arithmetic rules have Lean proofs, including the joint ReLU support rule and subtraction of guaranteed slack. [Prior work on multivariate ReLU bounds](https://arxiv.org/abs/1811.01988)

## Replay on a Mac or Linux computer

The reference run used Python 3.12.12 and Apple clang 21. You need a C++17 compiler with signed 128-bit integer support. Start in the directory containing the unpacked `vision-backlog` directory. The first fetch checks the SHA-256 of the official compressed files. Replay then runs offline, with assertions enabled.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.2.6 onnx==1.17.0 onnxruntime==1.23.2
.venv/bin/python vision-backlog/verification/fetch.py --case 9726
.venv/bin/python -m unittest discover -s vision-backlog/verification -p 'test_*.py'
.venv/bin/python vision-backlog/verification/verify_results.py 9726
```

The final JSON must report `"verdict": "UNSAT"`, `"excluded": 99`, and an empty `unresolved` list. The decompressed model SHA-256 is `aba117ad0ad4abdd630c220beca70cd58825e72e7bada5dffdda10bb725cece4`. The decompressed specification SHA-256 is `05b842d0d01ca65f14bf68b5f1e8444fde68eac89dc05639b020881dd779d3d1`.

The Lean file can be checked in a matching Mathlib 4.33.1 environment using `lake env lean ReluBounds.lean`. The certificate, code and report were prepared with OpenAI Codex. Independent review is welcome.
