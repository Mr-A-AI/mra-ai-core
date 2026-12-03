# Mr.A AI (V2)

**A compact, high-intelligence Myanmar/English AI model — built in the open, with the community.**

Mr.A AI (V2) fine-tunes a strong open-source base model (Qwen 2.5) with high-density
Myanmar/English reasoning data, in stages (SFT, then DPO), so the model reasons and
responds well in both languages — and can run on modest hardware.

## Vision

Myanmar deserves AI that truly understands its language. V2 takes the fastest honest
route to a capable model: start from a proven open base, teach it with high-quality
Myanmar/English reasoning data, evaluate in the open, and share the results so the
whole community can build on them.

## Open-source & community-first

This project is public and open-source by policy. We welcome:

- **Dataset contributions** — Myanmar/English reasoning examples (see the dataset repo)
- **Feedback & evaluations** — open an issue with examples where the model fails
- **Code contributions** — training, evaluation and tooling pull requests

## Ownership & license

Mr.A AI is founded and owned by **CEO Mr.A (arkarsoe)**. Code is released under the
Apache License 2.0 and datasets under CC-BY-SA, unless a file states otherwise.
Ownership of the project and its results rests with the CEO; community contributions
are accepted under the same licenses.

## Roadmap

- **Phase 0** — Workspace & core infrastructure (this repo, Hugging Face org, Drive HQ)
- **Stage 1** — Qwen 2.5 **1.5B** 4-bit QLoRA SFT on a 75,000-record Myanmar/English
  dataset, measured against pre-set evaluation gates (Data → SFT → Eval → Publish)
- **Stage 2** — Qwen 2.5 **3B** QLoRA, decided on Stage 1's measured results
- **Later** — DPO stage, expanded datasets, community releases

## Platforms

| Purpose | Platform |
|---|---|
| Code, specs, agent rules | GitHub — this repo (`mra-ai-core`) |
| Datasets & model weights | Hugging Face — org **MrA-AI** |
| Management records & reports | Google Workspace — `MrA_AI_V2_HQ` |

## The team

Mr.A AI (V2) is run by one human and AI agents:

- **CEO — Mr.A (arkarsoe)**: founder; policy and final approval
- **Chief Orchestrator + Operations & Execution Manager — Akar Linn (Muse AI)**:
  coordination, technical blueprints, execution, workflows, reporting

How the agents communicate and work together is defined in [AGENTS.md](AGENTS.md).
