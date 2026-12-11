# Data sources and licenses

The MIT license in [`LICENSE`](LICENSE) covers the code. Model weights follow
the LFM Open License v1.0 ([`LICENSE-LFM`](LICENSE-LFM)). Third-party training
rows keep the license of their source:

| Source | Rows in `v24` SFT (1,781) | License |
| --- | ---: | --- |
| [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | 281 | Apache-2.0 |
| [NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | 140 | Apache-2.0 |
| [lockon/xlam-function-calling-60k](https://huggingface.co/datasets/lockon/xlam-function-calling-60k) | 80 | CC-BY-4.0 |
| [MadeAgents/xlam-irrelevance-7.5k](https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k) | 60 | CC-BY-4.0 |
| [annajuliaasf/tool-calling-traces-ptbr](https://huggingface.co/datasets/annajuliaasf/tool-calling-traces-ptbr) | 60 | `llama3.3` (dataset tag) |
| [nvidia/Nemotron-RL-QA-Abstention-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-QA-Abstention-v1) | 40 | CC-BY-4.0 |
| [Muse-research/UncertaintyGym](https://huggingface.co/datasets/Muse-research/UncertaintyGym) | 20 | Apache-2.0 |
| Own templates and synthetic rows (incl. 534 `Exec-v21` replay rows) | 1,100 | own |

Rows were reformatted to the LFM3 tool-call template and short `<think>` blocks
were added, so they differ from the originals.

About `tool-calling-traces-ptbr`: its card says Llama 3.3 70B generated the
tools and user questions, and Qwen3.6-27B generated the conversations of the
tool-using cases. Only tool-using cases were kept here, so the assistant turns
come from Qwen (Apache-2.0) and the questions and tool schemas from Llama 3.3.

## Not included in this repository

- `data/v20/` and `data/v22/`: built from the author's private notes.
- Rows derived from them in later sets (`exec_v21_replay`, `t3_legacy_orch`),
  and the scripts and tests that exist only to build or check them.
- The `tool-calling-traces-ptbr` rows: get them from the source dataset.

The published `data/v23_t3`, `data/v24_t3` and `data/v25_t3` SFT files are
therefore **subsets**: they do not reproduce the released weights exactly. The
`build_report.json` files describe the full sets used in training. Names of
private projects in examples were replaced by placeholders.
