# Third-Party Code

This repository vendors a cleaned DeSTA2.5-Audio snapshot under `third_party/desta25_audio/` because it is the core implementation component used in this MTP-1 work.

## DeSTA2.5-Audio

- Upstream repository: `https://github.com/kehanlu/DeSTA2.5-Audio`
- Upstream package name: `desta`
- Upstream MIT indication: `third_party/desta25_audio/setup.py` declares the classifier `License :: OSI Approved :: MIT License`
- Local role: DeSTA2.5-Audio inference, MMAU and MMAR evaluation workflows, multilingual prompt experiments, decoder behavior studies, Q-Former and connector experiments, and encoder compatibility work

The root `LICENSE` covers only Daksh Goyal's original MTP-1 repository additions. Vendored DeSTA2.5-Audio remains third-party code, with local license documentation in:

- `third_party/desta25_audio/LICENSE.upstream`
- `third_party/desta25_audio/THIRD_PARTY_NOTICE.md`

## Excluded Artifacts

This repository does not redistribute:

- raw MMAU or MMAR audio or video
- benchmark JSON files or translated benchmark derivatives
- model checkpoints or model weights
- Hugging Face hosted checkpoints
- generated experiment outputs and private prediction dumps

Those assets remain governed by their own upstream licenses, benchmark terms, or access restrictions.

## Attribution

Please cite and attribute DeSTA2.5-Audio separately from this repository when reusing the vendored component or reporting results derived from it.
