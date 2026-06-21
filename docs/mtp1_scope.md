# MTP-1 Scope

This repository presents MTP-1 work on DeSTA2.5-Audio based large audio-language model experiments. The public focus is:

- DeSTA2.5-Audio backbone analysis
- MMAU and MMAR evaluation workflows
- Indic and multilingual prompt-transfer experiments
- decoder behavior, including removal and scaling variants
- Q-Former and connector scaling behavior
- encoder compatibility, including Indic Whisper swap attempts
- baseline comparison scripts such as Qwen and Audio Flamingo where locally available

This repository does not position the work as MTP-2, tool augmentation, GRPO, RL reward training, CLE audio entailment, or Audio-Maestro.

For reproducibility, the repo vendors a cleaned DeSTA2.5-Audio source snapshot under `third_party/desta25_audio/`, while keeping datasets, benchmark files, translated derivatives, model weights, checkpoints, and raw media outside the public tree. The root repository license covers only the original MTP-1 additions; vendored DeSTA2.5-Audio remains third-party code with separate local license documentation.
