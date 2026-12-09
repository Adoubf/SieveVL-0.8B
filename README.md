# SieveVL-0.8B

[简体中文](README.zh-CN.md)

SieveVL-0.8B is a multimodal evidence scorer built on Qwen3.5-0.8B. It supports multi-page document routing, image reranking, query–candidate image verification, and within-page region grounding. A single forward pass produces support and region scores for downstream readers in multimodal retrieval-augmented generation (RAG).

## Downloads

Both weight layouts come from the same trained checkpoint. Choose either ZIP from release `v1.0` on the repository's Releases page. In the extracted review archive, open the guide in the matching directory.

| Package | When to use it | Download | Guide |
| --- | --- | --- | --- |
| Merged weights | Deploy directly with LoRA folded into the BF16 backbone. Inference runs without PEFT. | `SieveVL-0.8B-merged.zip` | [Merged README](SieveVL-0.8B-merged/README.md) |
| Separated weights | Inspect the original LoRA, visual-layer, and scoring-head weights, or export merged weights locally. | `SieveVL-0.8B-separated.zip` | [Separated README](SieveVL-0.8B-separated/README.md) |

For the merged package, run `Get-FileHash -Algorithm SHA256 .\SieveVL-0.8B-merged.zip` in Windows PowerShell or `sha256sum SieveVL-0.8B-merged.zip` on Linux, then compare the result with the corresponding line in the checksum list. Extract the ZIP, open the resulting folder, and follow its guide. [ZIP checksum list](SHA256SUMS.txt)

## License

SieveVL's original inference and evaluation code is licensed under MIT. [MIT License](LICENSE)

The bundled Qwen3.5-0.8B components and Qwen-derived model weights are distributed under Apache-2.0. [Apache-2.0 License](SieveVL-0.8B-merged/LICENSE-Qwen)
