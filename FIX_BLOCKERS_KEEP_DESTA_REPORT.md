# Fix Blockers Report

## DeSTA Vendored Status

Preserved. The vendored DeSTA2.5-Audio snapshot remains under `third_party/desta25_audio/` as a core third-party dependency for MTP-1 reproducibility and analysis.

## Upstream License Evidence

The local upstream evidence used for third-party license documentation is:

- `third_party/desta25_audio/setup.py`
- MIT classifier present there: `License :: OSI Approved :: MIT License`

Based on that evidence, the repo now includes:

- `third_party/desta25_audio/LICENSE.upstream`
- `third_party/desta25_audio/THIRD_PARTY_NOTICE.md`
- `LICENSE_SCOPE.md`

## Files Changed

- `LICENSE`
- `CITATION.cff`
- `README.md`
- `docs/data_and_checkpoints.md`
- `docs/desta25_overview.md`
- `docs/mtp1_scope.md`
- `scripts/inference/run_desta_mmau.py`
- `scripts/inference/run_desta_mmar.py`
- `scripts/inference/inference_desta25_audio.py`
- `scripts/inference/run_custom_desta_mmau.py`

## Files Created

- `LICENSE_SCOPE.md`
- `docs/third_party.md`
- `third_party/desta25_audio/LICENSE.upstream`
- `third_party/desta25_audio/THIRD_PARTY_NOTICE.md`
- `FIX_BLOCKERS_KEEP_DESTA_REPORT.md`

## Files Removed

- `PUBLICATION_READINESS_REPORT.md`

The prior report was removed because it was an outdated internal audit artifact and the only remaining source of private absolute-path leakage in the clean public repo.

## Validation Results

- `python -m compileall -q scripts src`: passed
- Unsupported-scope scan: passed, with unsupported terms appearing only in explicit exclusion statements in `README.md` and `docs/mtp1_scope.md`
- Secret scan: no token-shaped secrets found
- Merge-marker scan: no matches
- Local-path scan for private absolute-path patterns: no matches
- Forbidden private artifact scan for raw media, weights, checkpoints, environment files, and generated experiment directories: no matches
- JSON and JSONL spot-check: only tiny example files remain
  - `examples/sample_predictions.json` (656 bytes)
  - `examples/sample_manifest.jsonl` (252 bytes)

## Remaining Warnings

- The DeSTA2.5-Audio license documentation is based on the upstream `setup.py` MIT classifier rather than a bundled upstream root `LICENSE` file.
- The translation workflow still expects a user-supplied API key environment variable when that optional script is used.
- MMAU and MMAR benchmark redistribution remains excluded; users must obtain benchmark files under their own terms.
- Saved result summaries in the repo should continue to be described as local saved summaries unless final thesis numbers are explicitly confirmed.

## Final Status

PASS

The repo is ready for a final publication audit under the current keep-DeSTA decision:

- root `LICENSE` is no longer a placeholder
- `LICENSE_SCOPE.md` exists
- `third_party/desta25_audio/LICENSE.upstream` exists
- `third_party/desta25_audio/THIRD_PARTY_NOTICE.md` exists
- README and docs explain third-party license scope
- safe validation checks pass
- no private artifact, secret, or local-path leakage was found in the clean repo
