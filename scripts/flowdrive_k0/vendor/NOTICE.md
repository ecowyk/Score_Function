# Attribution and changes

This directory contains a single-trajectory inference subset of
[FlowDrive](https://github.com/einsteinguang/flow_drive_planner/tree/06f941e3681a6a508b3e0e09ec35e2256ac26771)
by Lingguang Wang, Ömer Şahin Taş, Marlon Steiner and Christoph Stiller.
See the [paper](https://arxiv.org/abs/2509.21961) and the upstream [Apache 2.0 license](LICENSE).

- The three configuration files, data processing modules, DiT, mixer and normalizer are upstream files.
- The encoder uses a standard-library type alias for the configuration. The wrapper, training utilities and sampler keep only the inference path for post_mode=0. The local loader validates the pinned checkpoint and copies every EMA tensor in model parameter order. The package marker is local.
- The nuPlan adapter in ../fd_planner.py derives from flow_drive/planner/planner.py. It omits PDM, rendering and experiment tracking, and records a first-frame audit.
- The scheduler in flow_drive/euler.py derives from [Hugging Face Diffusers v0.36.0](https://github.com/huggingface/diffusers/blob/v0.36.0/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py), Apache 2.0. The original copyright header is retained. Configuration mixins and output packaging are replaced with a simple namespace and a dataclass. The numerical schedule and Euler update methods are retained.

No pretrained weights are included. The launcher fetches the upstream checkpoint separately.
