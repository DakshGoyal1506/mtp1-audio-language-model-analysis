# Encoder Compatibility And Indic Whisper Swap

The original workspace included a custom DeSTA script that builds the model from:

- a local Indic Whisper encoder path
- an optional local Q-Former checkpoint
- a Hugging Face LLM

This suggests the MTP-1 work included encoder-compatibility experiments and at least one Indic Whisper swap path. The local audit also found:

- custom DeSTA inference scripts under `DeSTA2/self/MMAU/`
- local model-weight references in the original workspace for Indic Whisper and Q-Former files
- diagnostic result files that appear weaker than the stronger DeSTA mini-benchmark runs, which is consistent with this path being more experimental

The public repo therefore includes only the cleaned script interface and documents the weight paths as user-supplied local dependencies.
