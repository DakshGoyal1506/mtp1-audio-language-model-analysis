# DeSTA2.5-Audio Overview

The main DeSTA2.5-Audio code snapshot is vendored under `third_party/desta25_audio/`. The local workspace indicated that the thesis work was built around this code path, especially:

- `desta/models/modeling_desta25.py`
- `desta/trainer/pl_trainer.py`
- `desta/trainer/data/simple_dataset.py`
- `desta/utils/*`

From the original audit, the fork appears to support:

- DeSTA2.5-Audio model loading and generation
- connector and Q-Former paths
- Whisper-based audio encoding
- VAD and alpha/beta style experiment branches in the local codebase

This cleaned public repo keeps the DeSTA2.5-Audio code under `third_party/` so that readers can distinguish the third-party backbone snapshot from MTP-1-specific experiment drivers.

The upstream `setup.py` in the vendored snapshot declares the classifier `License :: OSI Approved :: MIT License`. Local license-scope documentation lives in:

- `third_party/desta25_audio/LICENSE.upstream`
- `third_party/desta25_audio/THIRD_PARTY_NOTICE.md`
- `LICENSE_SCOPE.md`

This repository does not include DeSTA2.5-Audio model weights, benchmark files, raw audio, or checkpoints. Those artifacts must be obtained separately under their own terms.
