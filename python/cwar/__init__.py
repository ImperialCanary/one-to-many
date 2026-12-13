"""Confidently Wrong: cross-instance AR anchoring pipeline and study apparatus.

Subpackages
-----------
gs          Gaussian-splat model and a pure-PyTorch tile rasterizer.
io          PLY / camera / web-format I/O.
synth       Procedural object categories with ground-truth parts, for testing and piloting.
perception  Mask generators (SAM, oracle) and dense features (DINOv2, handcrafted).
lifting     Training-free lifting of 2D masks/features into per-Gaussian part identities,
            part maps with adjacency graphs, and view-consistency checks.
transfer    Cross-instance anchor transfer (graph matching with adjacency constraints) and baselines.
errors      Error taxonomy (correct / geometric / semantic / gross) and error profiles.
evaluation  System evaluation over reference-splat/live-frame pairs.
study       Study designs, error-injection plans, instruments, telemetry processing, analysis.
server      FastAPI server for the WebXR runtime, authoring tool and experimenter console.
"""

__version__ = "0.1.0"
