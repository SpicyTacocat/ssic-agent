# SSIC code classifier: an LLM agent with a lookup tool, and an honest evaluation

An LLM pipeline that reads a short business activity description (for example "freight forwarding and transportation") and assigns a **5-digit SSIC 2025 code** (Singapore Standard Industrial Classification). Most of the work went into **measuring how well it does it, and why it fails**.

Built over four weeks (Nov to Dec 2026) as a learning project. It uses made-up data only, with reference to principal activities from publicly available financial statements.

---

## Problem

Coding free-text business descriptions to an industry classification is slow, manual work, and it depends on expert judgement. Can a small, cheap LLM do a first pass reliably? And how would we know?

## Approach

| Piece | What it does | Why |
|---|---|---|
| Model | `gemini-3.5-flash-lite` (google-genai SDK), temperature 0 | Cheapest model that passed my eval. It beat `gemini-3.1-flash-lite` on quality, valid rate and speed |
| Lookup tool | `search_ssic_code(keyword)` searches the public SSIC 2025 list (title, definition, examples) and returns up to 10 candidate codes with titles | The model can't memorise ~1,000 codes. It needs to *look them up* |
| Structured output | Pydantic schema `code: str = Field(pattern=r"^\d{5}$")` | Forces a 5-digit answer |
| Validation | The code must exist in `VALID_CODES` (from the SSIC list) | The schema checks the format and the set checks that the code exists |
| Code → section in Python | `section_for_code()` maps the code to its section letter | It's deterministic work, so code does it, not the LLM. This fixed "right code, wrong section" errors |
| Coding rules in the system prompt | E.g. "If several activities are listed, choose the one that brings the most value" | Writes down the expert judgement the model was missing |
| Reliability | Checkpointing (save per row, skip done rows), 429/503 handling with `retryDelay`, fail-fast `assert`s, Ruff | Free-tier rate limits kept interrupting runs |

## Results

| Step | Change | Result | n |
|---|---|---|---|
| 1 | Baseline: model picks a section from section titles only | Section accuracy **57%** (95% Wilson CI 36–76%) | 21 |
| 2 | Added the lookup tool + schema + Python section mapping. Compared two models | 3.5-flash-lite: section **72%**, 5-digit **60%**, valid codes 82%, 9.9 s/row. 3.1-flash-lite: section 40%, 5-digit 38%, valid codes 42%, 65 s/row | 50 |
| 3 | Same setup run twice at temperature 0 | 86% identical codes. On rows valid in both runs: code **kappa 0.95**, section kappa 1.0. Run-to-run differences were mostly invalid outputs | 50 / 40 |
| 4 | Retry once with feedback when the code is invalid | Valid rate **98%** (up from 82%) | 50 |
| 5 | McNemar test, 3.5 vs 3.1 (paired) | p = 0.25: no significant difference *on the rows both answered*. Low power | ~20 |
| 6 | Error analysis: one cause per wrong row | Main causes: ambiguous descriptions that my own coding rules resolve, and invalid outputs. My own labels were stable (blind relabel of 15 rows: kappa 1.0) | 19 |
| 7 | Added 4 coding rules to the prompt (one change only) | Fixed 7 of 19 wrong rows, broke 0 of 5 correct ones | 24 |
| 8 | **Holdout:** 20 new rows the rules had never seen | Code and section **65%** (13/20), 3 invalid. **All 17 valid answers were my primary *or* secondary code**. Baseline reproduced at 13/20 (18/20 rows identical; the 2 changes were both invalid-output flips). | 20 |

### Key finding

The model reliably **finds** the right candidate codes. Where it goes wrong is **choosing which activity is the main one** when a firm does several things (e.g. supply vs installation, consultancy vs payroll outsourcing). That points the next version at *ranking*, not search.

## What I learned

**LLMs and agents**
- Each API call is stateless. "Memory" is the code resending history.
- Tool use: the model *requests* a function call, and my code runs it. The docstring and type hints are the tool's manual.
- Tools must return plain JSON types (no DataFrames).
- Constrain, then verify: a schema shapes the answer, and a lookup set checks it.
- Give judgement to the LLM and lookups to code.
- Self-reported confidence was useless ("high" for everything).
- Temperature 0 is not fully deterministic.

**Evaluation**
- Label blind, *before* seeing model output.
- Count invalid answers as wrong. Report valid rate separately. Comparing "accuracy among valid answers" across models is biased.
- Change one variable per run.
- Small n needs confidence intervals (Wilson), and paired comparisons need a paired test (McNemar).
- Check the reference labels too: a blind relabel plus Cohen's kappa.
- Rules tuned on error rows must be tested on a **holdout set**.

**Engineering habits**
- Turn every bug into a check (`assert` with a message saying how to fix it).
- Read codes as text (`dtype=str`) so leading zeros survive.
- Checkpoint long runs. Treat 429 (my quota) and 503 (their capacity) differently.
- Lint with Ruff.

## Limitations

- **Small samples** (n = 20 to 50), so CIs are wide and comparisons across steps used different n and methods.
- **One labeller.** Holdout labels were drafted by a stronger model and checked by me ("model vs stronger model, checked by expert").
- The holdout descriptions were written knowing the rules, so they may favour them.
- **No rules-free baseline on the holdout yet**, so the rules' effect on new data is not yet proven.
- Token counts come from the final response only and probably understate tool rounds.

## Next steps

- Have the model return primary + secondary candidates with a reason, then rank them with rules or a second step.
- Use multi-turn chat (`client.chats.create`) for retry-with-feedback.
- Route only hard rows (invalid or unstable) to a larger model.
- Run a rules-free baseline on the holdout, and grow the test set.

## Repo layout

```
src/        classification script
data/       SSIC 2025 lookup list (public), 50-row test set, 20-row holdout (made-up)
results/    run comparisons, error analysis, holdout results
```

## Running it

```bash
pip install google-genai pandas openpyxl pydantic
# set your key as an environment variable, never in code
setx GOOGLE_API_KEY "your-key"      # Windows; restart the terminal after
python src/classify.py
```

## Data

- SSIC 2025 classification: public, from the Singapore Department of Statistics.
- Business descriptions: public ACRA-style descriptions or made-up examples. No confidential data.
