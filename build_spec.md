# Build spec: two-step SSIC agent

*Build phase, 14 Dec 2026 to 24 Jan 2027. Repo: ssic-agent*

## Goal
Turn the SSIC script into a two-step agent that picks the main activity correctly.

**Why:** on the 20-row holdout, every valid answer was my primary *or* my secondary code, but 4 of 17 picked the secondary. The agent already finds the right codes. What it gets wrong is the ranking.

## Done when
- **Primary 5-digit code accuracy ≥ 80%** on a **new, untouched test set** (see Eval plan), with the 95% CI reported. With n ≈ 50, the CI is still about ±10 points, so report the interval and don't claim more than it supports.
- **Valid rate ≥ 90%.**
- **Baseline to beat:** one-step agent with retry on = **75%** on the holdout (n = 20, 26 Dec 2026). The earlier 65% was measured with retry off; both agents now run with the same settings.
- The repo runs from a fresh clone with one command, and has tests that pass.

## Design
| Step | Who does it | What |
|---|---|---|
| 1 | Code | Load the 988 valid SSIC codes (`VALID_CODES`) and the lookup table |
| 2 | Model (agent 1: *finder*) | Extract keywords from the description and call `search_ssic_code`. Return **all plausible candidates** (code + title), not just one |
| 3 | Code | Drop candidates not in `VALID_CODES`. Retry once with feedback if none are left |
| 4 | Model (agent 2: *ranker*) | Given the description, the candidates and the coding rules, pick the **primary** and **secondary** code and give a **reason** |
| 5 | Code | Map the codes to section letters. Log the settings, reason and token use |

- Retry and any follow-up turns use `client.chats.create()` + `chat.send_message()`, so the history is kept for me.
- Steps 2 and 4 pass data as a Pydantic schema (the "handoff contract").

## Who checks what
- **Model judges:** which keywords to search (step 2) and **which activity is main** (step 4). Step 4 is the biggest judgement in the system.
- **Code checks:** the codes exist, the schema is valid, the primary ≠ the secondary, and the code → section mapping is right.

## Eval plan
- **Tune set:** the 50 rows plus the 20 holdout rows (I've seen both, so they're for development only).
- **Test set:** 30 to 50 *new* made-up descriptions, labelled blind (primary + secondary). **Not looked at until the final run.**
- **Runs (one change each):**
  1. Baseline: current one-step script on the test set
  2. Two-step agent on the test set
  3. (optional, if quota allows) the same agent with a second model
- **Metrics:** primary accuracy, "primary or secondary" match, valid rate, seconds and tokens per row.
- Paired comparison of runs 1 and 2 with McNemar.
- Both runs use the same settings (rules, retry, search options), so only the agent design differs.

**Development result (26 Dec 2026, holdout 20, not the test set):** two-step 65% vs baseline 75% primary accuracy, McNemar p = 0.63 (no evidence either way). Two-step: 100% valid, but about 1.2 times the requests and 1.4 times the tokens. Of the 7 two-step misses, 4 were search misses (the gold code never reached the ranker) and 3 ranking misses; 5 of 7 picked the wrong activity. Details in plan.md, "Step 5 progress".

## Out of scope
- Operating revenue and value-added amounts as inputs to the classification.
- Real or DOS data. Made-up and public data only.
- A user interface.

## Risks
| Risk | Mitigation |
|---|---|
| Free-tier quota limits | Checkpointing, a small test set, and run 3 only if quota allows |
| Small n | Report CIs and use paired tests |
| Label quality | Blind labels, drafted by a stronger model and checked by me |
| Overfitting rules to rows I've seen | The test set stays untouched until the final run |

---

## What I'll learn this phase
Each topic is tied to the step where I'll use it.

| Topic | What it means | Where it shows up |
|---|---|---|
| **Building with an AI coding assistant** | I write the spec, Claude Code writes most of the code, and I review and test it | All steps. This spec is the input |
| **Multi-step agents and handoffs** | Splitting one job into agents with clear inputs and outputs | Finder → ranker (steps 2 and 4) |
| **Multi-turn chat** | `client.chats.create()` keeps the history, instead of resending context by hand | Retry (step 3), ranker follow-ups |
| **Schemas as contracts** | Pydantic models define what each step must return | Handoff between steps 2 and 4 |
| **MCP basics** | Exposing a tool, such as `search_ssic_code`, in a standard way so any agent can use it | Step 2 (stretch goal) |
| **Retrieval (RAG) basics** | Searching by meaning (embeddings) instead of exact keywords | Possible fix for lookup misses in step 2 |
| **Testing with pytest** | Turning my `assert`s into tests that run with one command | Steps 1, 3 and 5 (the code parts) |
| **Eval harness** | One script that runs a test set and prints all metrics | Eval plan. Prepares for the Evaluate phase |

**Habits to keep from the Restart phase:** one change per run, label blind, every bug becomes a check, Ruff before committing, and no keys or work data in the repo.
