# Azure GPU — subject-model jobs

Forked from `app/shortcut_forensics/infra/azure.md`. Chat/judges stay on **Azure OpenAI**
(`docs/AZURE.md`, routed via `vendor/llm_client.py`). This file is only for **Qwen + hooks**.

**Preferred (2026-08-20):** Microsoft for Startups **GPU cluster** — see `docs/AZURE.md` § GPU
(LY got allocation ~2 days after apply).

**Active window:** shared AML `scfx-compute` (Italy North, 8×A100) — this project uses **GPUs 6–7**; see `SPEC.md` Locked compute v3 and `infra/config.remote.env`. Re-request cluster for later runs after **2026-08-23**.

**Legacy:** subscription NC ticket `2608140010000317` / `IncidentFox` spot was superseded.

## Defaults

| | |
|---|---|
| Preferred | Startups **GPU cluster** (`docs/AZURE.md`) |
| Subscription (fallback VM) | `AZURE_SUBSCRIPTION_ID` in repo-root `.env` (`27ad7138-6e41-4554-9d72-36eb4502b0bb`) |
| RG | `IncidentFox` |
| Location | `eastus` |
| SKU | A100 80GB-class (same class as shortcut_forensics) |
| Autokill | 8 hours |
| Budget cap | **$50** this project's own envelope (SPEC.md "Locked compute"); confirm with LY before combining into one invoice with shortcut_forensics's separate $600 cap |
| Confirm with LY | PAYG fallback, a 2nd/3rd GPU, any run that would exceed this project's $50, or credits-vs-card unconfirmed at $30 (same gate as shortcut_forensics) |

**Credits gate:** same as shortcut_forensics — GPU is Compute / Startups metered capacity
(Azure for Startups credit pool), not Azure OpenAI credit. After ~$30 estimated spend, confirm
remaining credits cover this or stop and wait for LY.

## Rules

1. `az login` / `az account set --subscription ...` before creating anything.
2. Do not leave GPUs up overnight. Checkpoint → deallocate or delete.
3. tmux session `tomempathy` (distinct from shortcut_forensics's `shortcut` session if both
   run in the same VM lifetime). JSONL append so a kill is resumable.
4. rsync this directory + need `HF` cache on the VM disk.
5. Judge calls stay on laptop hitting Azure OpenAI — the VM is GPU-only, same pattern as
   shortcut_forensics.

## Suggested bring-up

```bash
az vm list-skus --location eastus --size Standard_NC --output table
# then az vm create ... --resource-group IncidentFox ...
```

Write instance id / IP to `infra/.active/<job_id>.env` (gitignored).

## Cost sanity

eastus PAYG A100 ~$3.67/h, spot ~$0.68/h. **Always spot first**
(`--priority Spot --eviction-policy Deallocate`). Estimated total need for the RQ1–RQ4 core
run (SPEC.md "Locked compute" scope decision): $15–45, well under this project's $50 line —
but check in before any single spend crosses it, and before any decision that would push
past it (e.g. escalating to the 14B model, or adding RQ5/omega to this pass).
