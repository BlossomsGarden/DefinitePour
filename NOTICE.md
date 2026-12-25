# Publication Scope

This repository is a source-code and demonstration package for an experimental
hierarchical WAM workflow.

## Included

- Hierarchical control and stage-transition source code.
- Tactile conditioning modules used by the OpenWAM integration.
- Liquid landmark detection and transition-gate source code.
- Focused offline tests and documentation.
- Four offline videos, two derived landmark sequences and measurement summaries.
- Cup profile, five measured marks and the left fisheye intrinsics used for replay.

## Excluded

- Original OpenWAM LeRobot v3 training data.
- Robot raw recordings, full episode archives, private annotations, and dataset manifests.
- Model checkpoints and normalization statistics unless separately cleared for release.
- Full robot calibration, deployment credentials, private hostnames, internal paths, and private links.

## Integration requirements

This is not a standalone OpenWAM distribution. Text encoding and action
normalization require the corresponding OpenWAM modules. Provide a compatible
robot description via `urdf_path` or `assets/urdf/robot.urdf`. The tactile
export uses the neutral file name `robot.urdf`.

The liquid detector uses Meta DINOv3 ViT-S/16 via timm. Backbone weights are
not bundled here. The geometry demos run on exported points without these weights.

Before publishing any optional media or model artifact, verify its provenance,
license, privacy, and redistribution permission independently of the source
code license.
