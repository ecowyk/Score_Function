# Plan-R1 inference sources

Derived from [XiaolongTang23/Plan-R1](https://github.com/XiaolongTang23/Plan-R1/tree/23bc54433599002f275c18b88cf261ab5e87d775)
at commit 23bc54433599002f275c18b88cf261ab5e87d775. See LICENSE for the upstream Apache 2.0 license.
Original authorship annotations are retained in the source files.

Changes in this copy

* Imports use the r1_native package. The inference entry accepts an already loaded prediction model and token builder.
* policy.py contains the prediction modules and the original pred_inference and transition functions. Training, rollout, reward, planning heads, visualization and Lightning dependencies are omitted. TokenBuilder is callable directly.
* features.py contains the simulation feature path. planner.py keeps global SE2 conversion and uses only the pred path.
* The validation configuration, hard filter and 1024-token vocabulary come from config/val/pred.yaml, config/scenario_filter/test14-hard.yaml and tokens/tokens_1024.pt. The run wrapper locates the vocabulary relative to this directory.
* External checkpoint discovery, closed-loop orchestration, Score integration and audit code live one directory above. No trained Plan-R1 model checkpoint is committed to this repository.
