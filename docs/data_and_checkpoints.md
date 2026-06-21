# Data And Checkpoints

This cleaned repository does not ship data or checkpoints. It does vendor a DeSTA2.5-Audio source snapshot under `third_party/desta25_audio/`, but that vendored code is distinct from model weights, benchmarks, and audio assets.

## External Data Roots

The original workspace used external directories such as:

- MMAU audio under a local data root
- MMAR audio under a local data root
- DeSTA-AQA5M shards under a local data root

Those assets should stay outside git and be referenced through local environment variables such as `MTP1_DATA_ROOT`, `MMAU_ROOT`, and `MMAR_ROOT`.

## Checkpoints And Weights

The original audit found large local artifacts including:

- model-weight archives and local Whisper/Q-Former files under `DeSTA2/Models/`
- generated experiment directories under `my_exps/`
- large Lightning checkpoints
- W&B run outputs and logs

None of those are included here. If a future release needs weights, publish them separately with clear provenance and licensing. DeSTA2.5-Audio source code license scope is documented separately in `LICENSE_SCOPE.md` and `docs/third_party.md`.

## Sample-Only Policy

Only tiny synthetic examples belong in this repo. Full benchmark JSONs, translated benchmark derivatives, and prediction dumps should remain private unless you explicitly confirm redistribution rights and decide to release them. Users must obtain DeSTA2.5-Audio model weights, MMAU and MMAR files, and other external artifacts under their own original terms.
