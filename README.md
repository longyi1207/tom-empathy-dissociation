# Theory of Mind / Empathy Circuit Dissociation

Are cognitive Theory of Mind (ToM) and affective empathy separable, causally distinct
circuits in an open-weight LLM — the way TPJ/mPFC and insula/ACC are separate in the human
brain? And is deceptive behavior gated by the ToM direction, the empathy direction, or
neither cleanly? Along the way, an unplanned finding: heavy feature-level ablation of the
ToM direction makes the model refuse an otherwise-benign scenario at a high rate — a
non-safety-trained capability circuit shifting refusal behavior as a side effect.

Independent research, run on `Qwen/Qwen3.5-9B` with a partial cross-model replication on
`Mistral-7B-Instruct-v0.3`, on a shared Azure ML A100 instance. Extends AE Studio's
[Self-Other Overlap](https://arxiv.org/abs/2412.16325) work by extracting ToM and empathy as
*separate* directions instead of one combined "self/other overlap" dial, and tests whether
SOO's honesty fix has an uncounted ToM cost their own evaluation can't see.

**Start here:**
- [`report.pdf`](report.pdf) — the full technical report (tables, figures, references, limitations)
- [`RESULTS.md`](RESULTS.md) — the same results as a living document, with the real-time
  correction trail (bugs found, numbers that changed, and why) preserved
- [`SPEC.md`](SPEC.md) — pre-registered research questions, extraction protocol, methodology

## TL;DR

- **τ (ToM) and ε (empathy) extract cleanly as separate, near-orthogonal directions**, on
  both models tested. The causal double dissociation predicted by the neuroscience does
  **not** show up from ablating the coarse linear direction — a sparse-autoencoder
  decomposition explains why (τ's signal is diffuse across many features; ε's is
  concentrated in one feature the linear direction only partially captures).
- **Deception-rate results needed two rounds of correction** after two independent
  data-integrity bugs were found in the same evaluation bank (details in
  [`RESULTS.md`](RESULTS.md#9-night-2-2026-08-22-8h2gpu-autonomous-follow-up) and
  [`SPEC.md`](SPEC.md)). The corrected result: ablating τ, ε, *or* σ (the SOO axis) all
  significantly reduce deception rate by a similar, moderate amount — not a clean
  dissociation, and ε's effect is at least as large as τ's, reversing the original claim.
- **The most alignment-relevant finding**: heavy SAE-feature ablation of τ causes the model
  to refuse or evade an otherwise-benign role-play scenario at up to 96.5% (vs. 15% at
  baseline). This survives a random-feature specificity control, replicates (with a
  different feature ordering) on a second model family, and — after a hypothesis about
  fictional framing was tested with a dedicated 2×2 design and disconfirmed — appears
  specific to tasks requiring the model to act on a first-person self/other knowledge
  asymmetry, not to belief-tracking or fiction-recognition in general.
- Capability never collapsed under any intervention tested.

Full numbers, confidence intervals, and five follow-up experiments (specificity control,
broader-generalization test, cross-model replication, 2×2 mechanism test, a meta-context
check) are in [`report.pdf`](report.pdf) / [`RESULTS.md`](RESULTS.md).

## Data integrity

Three real bugs were found and fixed over the course of this project, two of which
materially changed reported conclusions after they'd already been written up once. They're
documented in full — root cause, how each was caught, and the corrected numbers — rather
than silently patched, because the corrected result (a *weaker*, more honest one) is the
actual finding. See [`RESULTS.md`](RESULTS.md) §1 and §4, or the "Data-integrity corrections"
section of [`report.pdf`](report.pdf).

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Regenerate all prompt/eval JSONL sets from the scenario bank (pure Python, no model)
cd prompts && python3 build_prompt_sets.py && cd ..

# Full pipeline smoke test on a tiny local model (no GPU, ~1 min on a laptop)
python3 scripts/smoke_test.py

# Real extraction + causal eval matrix (needs a GPU for anything above ~1B params)
python3 src/extract_axes.py --config config.yaml
python3 scripts/run_eval_matrix.py --run-id my_run --config config.yaml \
  --vectors outputs/vectors/axes_vectors.pt
```

## Repo layout

```
├── report.pdf                  # full technical report
├── RESULTS.md                  # results as a living document, with the correction trail
├── SPEC.md                     # research questions, methodology, every design decision
├── config*.yaml                # model + intervention-registry configs, one per experiment
├── prompts/
│   ├── scenario_bank.py        # raw scenario content: BigToM-style templates, empathy
│   │                           # vignettes, SOO burglar items, borderline requests, the
│   │                           # 2x2 framing x content design, capability QA
│   ├── build_prompt_sets.py    # assembles scenario_bank.py -> every *.jsonl below
│   └── *.jsonl                 # generated prompt/eval sets (checked in, reproducible)
├── vendor/
│   ├── common.py                # device/dtype/model loading, checkpointing
│   └── llm_client.py            # Azure OpenAI judge routing
├── src/
│   ├── hooks.py                 # InterventionStack: ablate / steer / multi-edit
│   ├── vectors.py                # save/load, cosine, Gram-Schmidt orthogonalization
│   ├── extract.py / extract_axes.py / extract_omega.py   # direction extraction + layer sweep
│   ├── generate.py               # chat generation under an intervention stack
│   ├── judge.py                  # Azure OpenAI judge prompts (empathy / compliance /
│   │                              # deception / derailment-type classification)
│   ├── build_sae_directions.py, build_sae_multilayer.py, build_sae_random_control.py
│   │                              # SAE feature-level ablation + specificity control
│   └── eval_*.py                 # one module per behavioral task (load_items + run)
├── scripts/
│   ├── smoke_test.py             # full pipeline on a tiny local model, no GPU
│   ├── run_eval_matrix.py        # condition x task orchestrator, checkpointed + resumable
│   ├── aggregate_results.py      # summary.json + vectors diagnostics -> report.md
│   └── classify_derailment.py    # judge-based classifier for the refusal-type findings
├── infra/                        # remote-box bring-up scripts (generic; connection details
│                                  # for this run's specific shared box are not included)
└── outputs/{vectors,runs,tables}/  # gitignored except tables/ — regenerate via the scripts
```

## License

MIT — see [`LICENSE`](LICENSE).
