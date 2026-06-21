# Third-Party Notice: DeSTA2.5-Audio

- Component name: `DeSTA2.5-Audio`
- Upstream repository: `https://github.com/kehanlu/DeSTA2.5-Audio`
- Upstream package name: `desta`
- Upstream license indication: `setup.py` classifier says `License :: OSI Approved :: MIT License`
- Vendored purpose: core dependency for MTP-1 reproducibility and local analysis
- Local role: used for DeSTA2.5-Audio inference and model behavior analysis, MMAU and MMAR evaluation workflows, multilingual prompt experiments, decoder and Q-Former behavior studies, and encoder compatibility experiments

This notice covers only vendored DeSTA2.5-Audio source code. It does not cover model weights, Hugging Face checkpoints, MMAU or MMAR data, translated benchmark derivatives, or any other external dataset.

The local vendored snapshot is kept because DeSTA2.5-Audio is the core implementation component for this MTP-1 repository. The root `LICENSE` applies only to Daksh Goyal's original repository code and documentation, while DeSTA2.5-Audio remains under its own upstream license terms as documented in `LICENSE.upstream`.

## Citation

The vendored DeSTA2.5-Audio README includes the following citation block:

```bibtex
@article{lu2025desta25Audio,
  title={DeSTA2.5-Audio: Toward General-Purpose Large Audio Language Model with Self-Generated Cross-Modal Alignment},
  author={Lu, Ke-Han and Chen, Zhehuai and Fu, Szu-Wei and Yang, Chao-Han Huck and Huang, Sung-Feng and Yang, Chih-Kai and Yu, Chee-En and Chen, Chun-Wei and Chen, Wei-Chih and Huang, Chien-yu and others},
  journal={arXiv preprint arXiv:2507.02768},
  year={2025}
}
```
