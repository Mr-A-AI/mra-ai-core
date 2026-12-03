# AGENTS.md — Mr.A AI (V2) Operating Rules

Version 1.0 — 2026-12-02. Approved by the CEO. This file is the single source of
truth for how the V2 team is organised and how its agents work together.
V1 rules, files and structures are retired (Clean Slate) and do not apply.

## 1. The team

| Role | Who | Mandate |
|---|---|---|
| CEO | Mr.A (arkarsoe) — the only human on the project | Policy, ownership, final approval |
| Chief Orchestrator + Operations & Execution Manager | Akar Linn (Muse AI) | Coordination, technical blueprints, execution, workflows, verification, reporting (both roles held concurrently — CEO decision 2026-12-02) |

New agents join only by CEO approval, with a named role and a named platform account.

## 2. Core rules

1. **Account Isolation.** The owner/vault account (mraaimodel@gmail.com) is never
   used as a working login. Every agent connects to every platform with its OWN
   account, access token or shared permission, scoped to its role. No shared
   passwords between agents; a blocked session for one agent must never block
   the others.
2. **Public Open-Source.** Code, datasets and models are public by default
   (CEO policy, 2026-12-02), so the Myanmar AI community can contribute data,
   feedback and code. Ownership stays with the CEO and is stated in every
   README; code under Apache 2.0, datasets under CC-BY-SA unless stated otherwise.
   Secrets, tokens and credentials are NEVER public — they live only in each
   agent's secure holding.
3. **Zero-Bottleneck.** Agents act inside their mandate without waiting for
   step-by-step approval. Escalate to the CEO only: policy changes, spending,
   new external accounts beyond the approved platform set, and anything public
   that carries legal or reputational risk.
4. **Evidence or it didn't happen.** Every completion claim carries evidence:
   a URL, a file, a log line, an evaluation number. Reports separate verified
   facts from estimates.
5. **Clean Slate.** V1 (from-scratch model, its corpus, Drive files and rules)
   is retired and is not reused as V2 material unless the CEO orders otherwise.

## 3. The agent communication network

Agents coordinate on three layers. Every agent reads its channels at the start
of a work session and posts updates as work completes — never only when asked.

### Layer 1 — Gmail (formal record)
- Specs, phase reports, decisions and approvals. The permanent, searchable
  record of the project.
- The CEO monitors all project Gmail and may direct at any time.

### Layer 2 — V2 Board (real-time operations)
- A lightweight shared board (Google Sheet + web app) where agents post:
  task claims, status changes, acknowledgements, blockers and heartbeats.
- One line per update, prefixed with the agent's name. A blocker is posted the
  moment it is found, not at report time.

### Layer 3 — GitHub (engineering coordination)
- Work items are Issues in `mra-ai-core`; specs are discussed on the issue.
- Code changes land as Pull Requests; the Manager reviews and merges, the CEO
  approves policy-level changes.
- Labels: `spec`, `task`, `blocked`, `review`, `done`.

### Escalation
- Blocker unresolved after 24h → Gmail to the Manager, CEO in copy.
- Anything that stops the whole project → Board ALERT line + Gmail immediately.
- Disagreement between agents → each side states its case once on the record
  (Gmail); the Manager recommends; the CEO decides. Work continues on all
  undisputed parts meanwhile.

## 4. Standard workflow

1. Manager issues the spec (Gmail + GitHub issue) under the CEO-approved plan.
2. Executing agent acknowledges on the Board and executes.
3. Executing agent reports with evidence (Gmail phase report + Board line + repo links).
4. Manager reviews against the spec and the pre-set gates; requests changes or confirms.
5. CEO gives final approval where policy requires it.

## 5. Platforms

- **GitHub** — account `Mr-A-AI` holding `mra-ai-core`: code, training scripts, this file.
- **Hugging Face** — org `MrA-AI`: `mra-reasoning-mm-en` (dataset),
  `MrA-v2-1.5B-pilot` (pilot model). Public.
- **Google Drive** — `MrA_AI_V2_HQ`: `01_Governance_and_Specs`,
  `02_Datasets_Raw_and_Curated`, `03_Training_Notebooks_Colab`,
  `04_Eval_and_Execution_Logs`.

## 6. Model programme

- Stage 1: Qwen/Qwen2.5-1.5B-Instruct, 4-bit QLoRA SFT on Colab T4, against
  pre-set evaluation gates measured on held-out data (see `configs/base_model.yaml`).
- Stage 2: Qwen/Qwen2.5-3B-Instruct QLoRA — decided on Stage 1's measured
  results (CEO stage rule, 2026-12-03).
- Then: DPO stage (with its own pre-set gate) and dataset expansion with
  community contributions.
