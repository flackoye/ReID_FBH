# MoRe baseline configurations

`deit_small_global_baseline.yml` is the frozen T007/G1 recipe. Its closest upstream anchor is `third_party/TransReID/configs/MSMT17/deit_small.yml`.

Inherited choices retained from that upstream recipe:

- DeiT-Small global transformer, input `256 × 128`, stride 16;
- ImageNet/DeiT initialization, BNNeck and soft-margin triplet;
- PK batch 64 with four images per identity;
- SGD at LR 0.005, weight decay `1e-4`, 120 epochs and five warmup epochs;
- mean/std 0.5, flip 0.5, random erasing 0.8 and padding 10;
- feature-before-BN evaluation with normalized/cosine matching.

Project-specific freezes:

- dataset and protocol are MoRe `MORE-A2B-PERPAIR-v2`;
- checkpoint and full-dev evaluation periods are 10 epochs rather than the upstream one-shot period of 120;
- seed 42 belongs to E001; E002/E003 change only the resolved seed to 43/44;
- JPM, SIE, re-ranking, label smoothing and center loss are explicitly disabled;
- evaluation uses `reid_fbh.evaluation.evaluate_more`, never the upstream Market1501 evaluator.

The executable loader validates these values and hashes the fully resolved configuration. A changed seed therefore receives a different config fingerprint even though it is the same frozen recipe family.
