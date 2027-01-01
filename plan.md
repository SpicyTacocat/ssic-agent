# Plan: restructure `src/classify.py` into the two-step SSIC agent

## Context
`src/classify.py` is a one-step script: one Gemini call (with the `search_ssic_code` tool) returns one code. On the holdout, every valid answer matched the labelled primary or secondary code, but 4 of 17 picked the secondary. `build_spec.md` asks for a **finder → ranker** pipeline with Pydantic handoffs, chat-based retry, logging, pytest tests, an eval harness, and a repo that runs from a fresh clone with one command.

Problems in the current file that block this:
- Everything runs at import time (client creation, Excel loading, asserts, the run loop), so nothing can be imported by tests or by an eval script.
- The prompt, the tool, the retry/429 handling, the data selection and the checkpointing loop are all in one file.
- The retry resends context by hand through `generate_content` instead of using a chat.
- The input set is hard-coded (`desc_df_correct` + `desc_df_wrong`), so the script can't be pointed at a new test set.

## Proposed layout

```
pyproject.toml              deps (google-genai, pandas, openpyxl, pydantic, scipy/statsmodels), ruff + pytest config, console script
src/ssic_agent/
  __init__.py
  config.py                 settings in one place
  data.py                   step 1: load SSIC table, VALID_CODES, lookups
  tools.py                  search_ssic_code (the tool the finder calls)
  schemas.py                Pydantic handoff contracts
  prompts.py                finder + ranker system instructions, feedback messages
  llm.py                    Gemini client + 429/503 backoff wrapper
  finder.py                 step 2 + step 3 (agent 1)
  ranker.py                 step 4 (agent 2)
  pipeline.py               steps 1–5 wired together for one description
  baseline.py               current one-step classifier, kept as eval run 1
  run_eval.py               eval harness CLI (checkpointed runs + metrics)
  metrics.py                accuracy, Wilson CI, McNemar
tests/
  conftest.py               small fake SSIC table + fake Gemini client
  test_data.py, test_tools.py, test_schemas.py, test_finder.py,
  test_ranker.py, test_pipeline.py, test_metrics.py, test_llm.py
data/test_set.xlsx          (you add it, labelled blind; not read during development)
```
`src/classify.py` gets deleted once `baseline.py` reproduces it (step 6 in the order of work below).

## Files and functions

### `config.py`
- `Settings` (dataclass): `model_id`, `ranker_model_id` (defaults to the same model, so run 3 only changes this one setting), `temperature=0.0`, `max_wait=120`, `max_attempts=10`, `search_limit=10`, `ssic_path`, `use_rules=True`. Replaces the global flags `USE_RETRY`, `USE_RULES`, `TEMP`, `MODEL_ID_LIST`.
- `Settings.as_dict()`: returns the settings for the run log (step 5).

### `data.py` (step 1, code)
- `load_ssic(path) -> pd.DataFrame`: reads the Excel file with `SSIC_5D` as str and checks that every code has 5 digits (the assert now at line 32). Raises a clear error if the file is missing.
- `SsicIndex` (class built from the DataFrame): holds `valid_codes: frozenset[str]`, `title(code)`, `section(code)`. Replaces `section_for_code` and the global `VALID_CODES`. Built once and passed in, never a module global, so tests can pass in a 5-row table.

### `tools.py`
- `make_search_tool(index, limit) -> Callable[[str], list[dict]]`: returns `search_ssic_code(keyword)`, keeping today's docstring (Gemini reads it) and its Title/Definition/Example `contains` match. It also records every code it returns in `index.seen_codes`/a returned log, so code can check that the finder's candidates really came from the search. The docstring and signature stay MCP-ready for the stretch goal.

### `schemas.py` (the handoff contract)
- `Candidate`: `code: str` (pattern `^\d{5}$`), `title: str`.
- `FinderResult`: `keywords: list[str]`, `candidates: list[Candidate]` (may be empty). Finder → code. An empty list is a valid answer, so finding nothing triggers the retry in `finder.py` instead of a schema error.
- `RankerInput`: `description`, `candidates: list[Candidate]`. Code → ranker; rendered into the ranker prompt.
- `RankerResult`: `primary: str`, `secondary: str | None`, `reason: str`. A model validator rejects `primary == secondary`.
- `Classification`: final row: `primary`, `primary_section`, `secondary`, `secondary_section`, `reason`, `candidates`, `finder_retried`, `ranker_retried`, `seconds`, `tokens_finder`, `tokens_ranker`, `calls_finder`, `calls_ranker`, `calls_total` (`send_message`/`generate_content` calls per row, retries and follow-ups included; `calls_ranker` is 0 for a skipped single-candidate ranker), `requests_total` (actual Gemini API requests per row, including the extra ones the SDK sends after each round of tool calls; this is the number to compare with the quota), `searches` (number of `search_ssic_code` calls), `status` (`ok` / `no_candidates` / `invalid`).

### `prompts.py`
- `FINDER_INSTRUCTION`: role + "extract keywords, call `search_ssic_code`, return **all** plausible candidates with titles". No ranking rules here.
- `RANKER_INSTRUCTION`: role + the 4 coding rules from `classify.py:82-86` + "choose only from the candidates, give primary, secondary (or null) and a reason".
- `finder_retry_message(dropped_codes)`, `ranker_retry_message(error)`: the feedback text for retries.

### `llm.py`
- `make_client() -> genai.Client`: reads the key from the env (no key in repo).
- `get_retry_delay(e, default)`: moved unchanged from `classify.py:69`.
- `with_backoff(fn, settings)`: the 429/503 loop from `classify.py:107-172`, written once and used by both agents and the baseline. Raises `QuotaExhausted` (a `RuntimeError` subclass) when the wait is over `max_wait`, so the eval loop stops cleanly.
- `request_count(response) -> int`: API requests behind one call: 1 + the rounds of automatic tool calls made during that call (from the SDK's automatic function calling history). On a chat, count only the new rounds, not those from earlier turns.
- `token_count(response) -> int`: reads `usage_metadata.total_token_count`, 0 if missing. **To check in step 1:** whether this covers every request in a tool-calling call or only the last one. If only the last, sum the tokens across requests or state the undercount next to the token metrics.

### `finder.py` (steps 2–3)
- `find_candidates(description, client, index, settings) -> tuple[FinderResult, FinderMeta]`:
  1. `chat = client.chats.create(model, config=tools=[search tool], response_schema=FinderResult)`.
  2. `chat.send_message(description)` → parse `FinderResult`.
  3. `filter_valid(candidates, index)` drops codes not in `valid_codes` and fixes titles from the table.
  4. If none are left (the finder returned an empty list, or every code was dropped), **one** `chat.send_message(finder_retry_message(...))` on the same chat (history kept), then filter again.
  5. Returns the valid candidates plus meta (retried, tokens, seconds, dropped codes, `calls` = number of `send_message` calls, `requests` = API requests from `request_count`, `searches` = tool calls counted by the search tool wrapper).
- `filter_valid(candidates, index) -> tuple[list[Candidate], list[str]]`: pure function (kept, dropped); dedupes. This is the main thing tested for step 3.

### `ranker.py` (step 4)
- `rank(description, candidates, client, settings) -> tuple[RankerResult, RankerMeta]`: one chat, no tools, `response_schema=RankerResult`. Then `check_ranking(result, candidates)`. If the check fails, send **one** follow-up on the same chat with the error and check again.
- `check_ranking(result, candidates) -> list[str]`: pure; returns problems: primary not among the candidates, secondary not among the candidates, primary == secondary. Empty means OK.
- If there is only one candidate, skip the model call: primary = that code, secondary = None, reason = "single candidate". This saves quota.

### `pipeline.py` (steps 1–5 together)
- `classify(description, *, client, index, settings) -> Classification`: finder → (stop with `status="no_candidates"` if empty) → ranker → map sections with `index.section` → build `Classification`. Wraps each model call in `with_backoff`.
- `log_run(settings, path)`: writes `settings.as_dict()` + model ids + timestamp to `results/<run>/run.json` (step 5 "log the settings"). Reason and tokens go in each result row.

### `baseline.py` (eval run 1)
- `classify_baseline(description, *, client, index, settings) -> Classification`: today's `classify()` logic (one call, `SSICResult`, retry once if invalid), with `primary` filled and `secondary=None`, so both runs produce the same row format. Prompt text kept the same as now, so the 65% baseline holds.

### `metrics.py`
- `primary_accuracy(df)`, `either_match(df)` (primary ∈ {gold primary, gold secondary}), `valid_rate(df)`, `mean_seconds/tokens(df)`.
- `candidate_recall(df)`: share of rows where the gold primary is among the finder's valid candidates (also reported for gold secondary and for "both"). This is the upper limit on primary accuracy, so it shows whether a miss came from the finder or the ranker. Needs the candidate list stored in each result row (as a `;`-joined string).
- `mean_calls(df)`: mean and max per row, for both `calls_total` and `requests_total`.
- `wilson_ci(k, n, z=1.96)`: 95% CI for accuracy.
- `mcnemar(correct_a, correct_b)`: paired test for runs 1 vs 2 (exact binomial when there are few discordant pairs).
- `summarise(df) -> dict`: all of the above for one run.

### `run_eval.py` (eval harness, one command)
- `load_eval_set(path) -> DataFrame`: needs `ID`, `Business Activity Description`, `Gold primary`, `Gold secondary`. No hard-coded row filtering, unlike lines 176–185 now.
- `run(eval_path, agent: "baseline"|"two_step", settings, out_dir)`: the checkpoint/resume loop from `classify.py:187-216` (load done IDs, append each row, stop on `QuotaExhausted`).
- `report(out_dir, eval_path)`: joins results to gold labels and prints `summarise()` plus the CI; `compare(run_a, run_b)` prints McNemar.
- `main()`: argparse CLI, e.g. `ssic-eval --set data/tune.xlsx --agent two_step`, `ssic-eval --compare results/a results/b`. Registered as a console script in `pyproject.toml`.

### `tests/` (no network, no API key)
- `conftest.py`: a ~6-row fake SSIC table (includes `82304 → O`), and a `FakeClient` whose `chats.create().send_message()` returns scripted parsed objects and token counts.
- `test_data.py`: codes have 5 digits, leading zeros kept, `section("82304") == "O"` (moves the line 67 assert into a test), unknown code handled.
- `test_tools.py`: keyword match across title/definition/example, case-insensitive, limit, empty result message.
- `test_schemas.py`: bad code pattern rejected; empty candidate list accepted; primary == secondary rejected.
- `test_finder.py`: `filter_valid` drops and dedupes; with none valid, exactly one retry on the **same** chat; still none → empty result; an empty list from the finder also triggers the retry.
- `test_ranker.py`: `check_ranking` cases; a bad ranking triggers one follow-up; a single candidate skips the model.
- `test_pipeline.py`: end-to-end with `FakeClient` → correct sections, tokens summed, statuses.
- `test_metrics.py`: Wilson CI and McNemar against known values; `candidate_recall` on a hand-built frame; calls per row counted right (a retry adds 1, a skipped ranker adds 0).
- `test_llm.py`: `request_count` is 1 with no tool calls, 1 + rounds with tool calls, and ignores rounds from earlier chat turns.
- Baseline rows log `calls_total` (1, or 2 with a retry) and `requests_total` too, so both runs can be compared on calls and requests per row.

## Order of work (one change at a time)
1. `pyproject.toml`, package skeleton, `config`/`data`/`tools`/`llm` moved out of `classify.py` with no change in behaviour, plus their tests. **Done 15 Dec 2026, 43 tests passing.** See "Step 1: what changed from the plan".
2. `schemas.py`, `baseline.py` + `run_eval.py` + `metrics.py`; check that the baseline on the holdout still gives about 65%. **Done 16 Dec 2026, baseline confirmed at 65%. Full token count added 17 Dec 2026, 101 tests passing.** See "Step 2: what changed from the plan".
3. `finder.py` + tests. **Done 18 Dec 2026, 118 tests passing.** See "Step 3: what changed from the plan".
4. `ranker.py` + `pipeline.py` + tests. **Done 20 Dec 2026, 150 tests passing.** See "Step 4: what changed from the plan". `ssic-eval --agent two_step` works since 26 Dec 2026.
5. Tune on the tune set (50 rows + holdout 20) only. Start with the two finder fixes, in the order given in "Finder recall check". **In progress.** Title-first search tried 24 Dec (no gain, kept off). All-words search added 28 Dec (off by default; same recall, fewer candidates). Both agents run on the 50 rows with all-words on, 31 Dec. Next fix not chosen yet. See "Step 5 progress".
6. Delete `src/classify.py`; update the README with the one-command setup.
7. Final: runs 1 and 2 (3 if quota allows) on the untouched test set.

## Step 1: what changed from the plan
Where this section and the file descriptions above disagree, this section is right.

**Changed**
- **`request_count(response, chat_turns=None)`**: for a chat, the caller also passes the turns that message added to `chat.get_history()`, because the SDK doesn't put them on the response. `finder.py` must do this in step 3.
- **`make_search_tool(index, limit, log=None)`**: searches are recorded in a list the caller passes in (a new one per description), not in `index.seen_codes`, which would mix up searches from different rows.
- **Version limits**: `google-genai>=2.20,<3` and `pandas>=2.0,<3`. Without them, a fresh clone installs 3.x of both.
- **Fake Gemini in tests**: `FakeGemini` runs the real SDK on a fake network, instead of a `FakeClient` returning scripted objects.
- **Section check**: tested on the fake table, and the `82304 → O` assert also stays in `classify.py`, where it checks the real data.

**Added**
- `Settings.use_retry` (missing from the field list above), `tests/test_config.py`, and `.venv/` and `*.egg-info/` in `.gitignore`.

**Moved to step 2**
- The `ssic-eval` command and scipy/statsmodels in `pyproject.toml`.

**Checked**
- `token_count` covers only the **last** request of a call that uses tools, so tokens per row are too low.
- Old and new `classify.py` behaved the same on fake Gemini replies. The real API was not called.

**To sort out in step 2**
- Decide how to count tokens: add up every request (recommended, but not comparable with earlier results), or keep the current count and report the gap.
- `classify.py` crashes on the real data, and did before step 1: `DESC_PATH` points to a file without the `Run 1 code` columns. They are in `results/results_gemini-3.5_t0_50_compare.xlsx`.
- `data/holdout_20_new.xlsx` has no labels. They are in `results/results_gemini-3.5_t0_20_new.xlsx`, and the 65% baseline check needs them.

## Step 2: what changed from the plan
Where this section and the file descriptions above disagree, this section is right.

**Changed**
- **`schemas.py`** has only `Classification` so far. `Candidate` and `FinderResult` come in step 3, `RankerInput` and `RankerResult` in step 4.
- **`run.json`** is written by `run_eval.py`, not by `log_run` in `pipeline.py`, because resume and `--compare` need it. Resuming a folder with a different agent, eval set or settings is refused.
- **`report(out_dir)`** takes no `eval_path`; it reads it from `run.json`.
- **McNemar** always uses the exact test, so `scipy` was added but not `statsmodels`.
- **Baseline rows** put their calls and tokens in the `_finder` columns. An invalid answer has `primary=None`, with the old "Invalid SSIC, ..." text in `reason`.

**Added**
- **Full token count (17 Dec 2026):** a new `tokens_full` field on each row adds up the tokens of every API request, including those the SDK sends during tool calls. `tokens_finder` and `tokens_ranker` are unchanged (last request of each call only), so they still compare with earlier results.
  - `llm.track_tokens()` collects the counts by listening to each HTTP reply. `make_client()` sets the listener up.
  - The report shows both averages (`mean_tokens_full` and `mean_tokens`).
  - Blank means not recorded. `results/holdout_20_baseline_no_retry` was run before this, so it has no full count and can't be given one afterwards.
  - Like `requests_total`, it covers only the attempt that finished, not attempts restarted after a 429 or 503.
  - An unfinished run saved without this field can't be resumed; use a new `--out` folder.
  - `httpx` is now a normal dependency.
- `--no-retry` in `ssic-eval`. The 65% holdout run had retry off, so the check needs it.
- `Gold primary` and `Gold secondary` columns in `data/holdout_20_new.xlsx`, copied from `results/results_gemini-3.5_t0_20_new.xlsx`.

**Checked**
- `classify.py` and `baseline.py` sent identical requests and gave the same results on fake Gemini replies. Tests pin the two system prompts by hash.
- Real run on the holdout (rules on, no retry, temperature 0), saved in `results/holdout_20_baseline_no_retry`: primary 65% (13/20, 95% CI 43% to 82%), primary or secondary 85%, valid 85%. These match the recorded run, and 18 of 20 rows gave the same outcome.

**To sort out in step 3**
- The 3 invalid rows (107, 112, 114) all stopped at 10 API requests, the SDK's limit for one call, while still searching, so they never gave an answer. The finder uses the same tool and could hit this too. Options: raise the limit, ask for fewer searches, or use the retry to ask for an answer from what was found.

**To do in step 4**
- `pipeline.py` must wrap the finder and ranker calls in one `track_tokens()` block and fill in `tokens_full`, so both agents can be compared on it. Don't compare them on `tokens_finder + tokens_ranker`, which undercounts calls that use tools.

**To do in step 5**
- Add the two gold columns to `data/ssic_description_tagged_50.xlsx`. `ssic-eval` can't read it without them.

## Step 3: what changed from the plan
Where this section and the file descriptions above disagree, this section is right.

**Changed**
- **Prompts:** `FINDER_INSTRUCTION` and the retry feedback (`retry_message`) are in `finder.py`, not `prompts.py`.
- **`find_candidates(description, *, client, index, settings)`**: the arguments after the description are keyword-only, as in the baseline. It doesn't wait out rate limits; `pipeline.py` wraps it in `with_backoff`.
- **Retry feedback** says why the retry happened: the unknown codes by name, no usable candidates (an empty list or an unreadable reply), or the search limit.
- **Keywords** from both answers are kept, without repeats.
- **`schemas.py`** now has `Candidate` and `FinderResult`. One malformed code makes the whole reply unreadable, which triggers the retry. Gemini receives the 5-digit pattern in the schema, so this should be rare.

**Added**
- **Search limit:** this answers step 2's question about the SDK's 10-request limit, using the retry. If the model hits the limit while still searching, the retry first answers the unanswered search with "Not available: the search limit was reached", then asks for candidates from the searches already made. `FinderMeta.hit_limit` records it.
- `FinderMeta`: `retried`, `hit_limit`, `seconds`, `tokens` (last request of each call only), `calls`, `requests`, `searches`, `dropped`.
- `Settings.use_retry=False` turns the finder's retry off too.
- `FakeGemini` records each request's URL path, so tests can check the model id.

**Checked**
- The retry goes on the same chat: a test checks that the retry request carries the first message and the model's own first reply. It fails if the retry is sent as a fresh `generate_content` call.
- `filter_valid` drops unknown codes, removes repeats in order and takes titles from the SSIC table.
- The finder prompt has none of the 4 ranking rules. Convention: any rules added to a prompt go under a "Rules for assigning" heading, which is what the test looks for.
- Everything is checked on fake Gemini replies only. The real API was not called.

**Checked on the real API (20 Dec 2026)**
- Gemini accepts the search-limit retry: all 5 rows that hit the limit got an answer. See "Finder recall check".

**To do in step 4**
- `pipeline.py` puts `track_tokens()` inside `with_backoff`, so `tokens_full` covers only the attempt that finished, as `requests_total` does.

## Step 4: what changed from the plan
Where this section and the file descriptions above disagree, this section is right.

**Changed**
- **`rank(task, *, client, settings)`** takes a `RankerInput`, which needs at least one candidate. It returns no result if the answer is still wrong after the follow-up, and `RankerMeta.problems` says why.
- **Prompts** are in `ranker.py`, not `prompts.py`. The 4 rules are word for word those of the baseline (a test compares them), and `use_rules=False` leaves them out.
- **primary == secondary** is rejected by `RankerResult` only, so `check_ranking` doesn't repeat it. The follow-up still names the problem.
- **Rate limits:** the finder and the ranker each have their own `with_backoff`, with `track_tokens()` inside. A 429 or 503 in the ranker doesn't repeat the finder's searches.
- **`invalid` status:** a row is invalid if the ranking is still wrong after the follow-up, even if only the secondary was wrong. Its candidates are kept, so recall can still be measured.
  - Decided 21 Dec 2026: stay strict for now. If rows are often invalid only because of the secondary, consider keeping the primary and leaving the secondary empty, since the primary matters most.
- **`log_run`** isn't in `pipeline.py`; `run_eval.py` already writes `run.json` (see step 2).
- `Settings.use_retry=False` turns the ranker's follow-up off too.

**Checked**
- Everything is checked on fake Gemini replies only. The real API was not called.

**To do before the first two-step eval run**
- ~~Add `"two_step": classify` to `AGENTS` in `run_eval.py`, with a test. Left out of step 4 on purpose.~~ **Done 26 Dec 2026, 174 tests passing.** Two tests in `test_run_eval.py`: `ssic-eval --agent two_step` runs the real two-step agent, and both agents log the same settings in `run.json`.

## Finder recall check
`scripts/try_finder.py` runs the finder alone on the first holdout rows, using the real API. It shows whether the gold primary reaches the ranker, which can only choose from the finder's candidates.

- **Run:** `python scripts/try_finder.py --title-first off` or `--title-first on` (all 20 rows by default; `--rows` uses fewer). Each command starts the next run for that setting, numbered from 1. If a run stops early, the same command continues it.
- **Saved** in `results/finder_recall/` (changed 24 Dec 2026; `--label` is gone):
  - `finder_recall_title_first_<on|off>_run<N>.csv`: one line per row, with `title_first`, and `attempts`, `waits_429` and `waits_503`, counting the attempts restarted after a rate limit or a 503.
  - `finder_recall_title_first_<on|off>_run<N>.json`: the settings, eval set, number of rows, git commit, and start and finish times.
  - `summary_title_first.csv`: one line per finished run. At the end, the script also prints the mean recall over all finished runs for each setting.
- **`--all-words on|off` (added 29 Dec 2026, default `off`):** sets `all_words` for the finder. It is saved in the `.json` settings, as an `all_words` column in the run CSV and the summary, and in the file name when on (`finder_recall_title_first_<on|off>_all_words_on_run<N>`). Off keeps the old names, so off runs continue their numbering. The summary's older rows got `all_words` False the first time it was written to. The final printout groups by both settings.
- **Abandoned runs (added 29 Dec 2026):** a run whose `.json` has an `"abandoned"` key is skipped like a finished one, so the next command starts a new number. It is not added to the summary.
- **`on_run2` is abandoned (29 Dec 2026):** it stopped after 2 of 20 rows on 24 Dec, and its `.json` was saved before `all_words` existed, so continuing it was refused ("different settings"). Its `.json` now has `"abandoned"` and a reason; its 2-row CSV is kept. The next `--title-first on` run is `on_run3`.
- **`before_fixes` is "off" run 1.** `before_fixes.csv` and `summary.csv` are kept as they were. `finder_recall_title_first_off_run1.*` was rebuilt from them on 24 Dec 2026, with attempts counted from the run's console output (38 over 20 rows); its `.json` explains this, and has no start time.
- **Tracked together:** recall and candidates per row (mean and max). A finder that returns everything it sees gets high recall without being any better, and leaves more for the ranker to sort out.

**First real run (19 Dec 2026, rows 101 to 103, before outputs were saved):** recall 2/3, with 3, 15 and 22 candidates, 4 to 6 requests a row, no retries and no unknown codes.
- **103 missed its gold code `46595`** because no search returned it. The finder searched "security systems"; "security" would have found it.
- **On 102 and 103 the finder returned every code it saw.** Broad words fill the list: "wholesale" has 102 matches, and the search returns the first 10 in table order.

**Before any fixes (20 Dec 2026, all 20 rows, label `before_fixes`):** recall 17/20 (85%). The ranker can only choose from these candidates, so the two-step agent can score at most 85% on this set until the finder improves. The baseline scores 65%.
- **Secondary code:** found in 12 of the 13 rows that have one (missed on 113).
- **Candidates per row:** mean 14.55, median 14, max 46 (row 109).
- **API requests per row:** mean 7.7, not counting attempts restarted after a 429 or 503.
- **Search limit:** 5 rows hit it (104, 105, 107, 109, 119), and 3 of them still found the gold primary. They average 25 candidates, against 11 for the other rows. Of the baseline's three invalid rows, only 107 hit it again; 112 and 114 found their gold codes.

**Why three rows missed** (final keywords replayed offline; no search returned the gold code):
- **103 (`46595`, security equipment):** searched phrases like "security system". "security" finds it, in 6th place.
- **107 (`85509`, training courses n.e.c.):** searched "tuition" and "school", but the table says "training courses".
- **119 (`46499`, other household goods n.e.c.):** searched for cleaning supplies, which this catch-all code never mentions. "household" matches it, but in 21st place, and the search returns 10.

**Fixes in step 5, one at a time, with a recall check on all 20 rows after each (the "before" run is done):**
1. **Search:** codes that match in the title come before codes that match only in the definition or example.
   - Test: searching "security" returns the title-match codes before codes that match only in the definition.
   - The baseline uses the same search tool, so this must be an option that only the finder turns on. Otherwise the 65% baseline changes.
   - This won't fix 103, 107 or 119 by itself, because their keywords don't match the gold codes. It does move `46499` from 21st to 10th for "household", so it could help 119 once the keywords improve.
2. **Prompt:** search short, single-word product keywords ("security", not "security systems"), and return only codes that really fit.
   - Short keywords should help 103, but not 107 or 119. Suggested addition: also try the official wording ("training courses" for tuition) and broader product groups, for the "n.e.c." codes.

## Two-step agent check
`scripts/try_pipeline.py` runs the full two-step agent (`pipeline.classify`) on rows 101 to 103, using the real API, and prints the results without saving them.

**First real run (21 Dec 2026):** primary 2/3, secondary 1/3. Every ranking was valid on the first try.
- **101:** primary right (`56112`). The secondary was `47213` (retail of bakery products), where the gold label is `10712` (bakery manufacturing). Both readings of "selling bread, cakes" are reasonable, so this looks like a labelling judgement, not a bug.
- **102:** primary right (`46302`), and no secondary, as in the gold labels.
- **103:** this time the finder searched "security" and found the gold code `46595`, but the ranker swapped primary and secondary: it chose `43210` (electrical works) as primary, against rule 3 (lean towards the sales activity).

**What this shows**
- **The finder varies between runs** even at temperature 0: 103 missed its gold code in both finder runs, but found it here. One run of 3 rows proves little; compare on all 20 rows.
- **A ranker problem, separate from the finder fixes:** the swap on 103. Watch whether it happens again on the 20 rows before changing the ranker prompt.
- **503 waits cost more than `requests_total` shows.** On 103, five "High demand" waits each restarted the finder from scratch. The finished attempt shows 8 requests, but the failed ones used roughly 30 more. Only the finished attempt is counted, as planned, so the quota use is higher than the results show.

## Step 5 progress

**Title-first search (24 Dec 2026, finder alone, 20 holdout rows):** recall off 17/20, on 16/20.
- Paired: 0 rows gained, 1 lost (116). Both settings missed 103, 107 and 119.
- 116 lost because the model searched different keywords on the "on" run (long phrases such as "wholesale construction materials"), not because of the reordering. That is run-to-run noise.
- Candidates per row: median 14 (off) vs 12.5 (on).
- **Decision:** keep `title_first=False` (the default). No evidence it helps. The switch stays, so nothing needs undoing.

**Wiring test (24 Dec 2026):** `test_search_order_follows_the_title_first_setting` checks what Gemini receives in the function response. It fails when `title_first=settings.title_first` is removed from `finder.py`. 167 tests passing.

**Two-step vs baseline (26 Dec 2026, holdout 20, same settings: rules on, retry on, title_first off, temperature 0):**

| | Baseline, retry off (16 Dec) | Baseline, retry on | Two-step |
|---|---|---|---|
| Primary accuracy | 65% | 75% (95% CI 53-89%) | 65% (95% CI 43-82%) |
| Primary or secondary | 100% | 90% | 85% |
| Valid rate | 85% | 95% | 100% |
| API requests per row | - | 6.8 | 8.2 |
| Tokens per row (every request) | - | 8,536 | 12,239 |

- Paired: only the baseline right on 3 rows (106, 109, 114), only two-step right on 1 (113). McNemar p = 0.63, so no evidence either way on 20 rows.
- Retry alone explains the baseline's gain over 16 Dec (fixed 112 and 114, broke nothing). **The fair baseline is now 75%.**
- Two-step costs more (about 1.2 times the requests, 1.4 times the tokens). Its one clear gain is the 100% valid rate.

**Two-step misses (7), sorted by cause:**

| Row | Agent primary | Gold primary | Gold in candidates | Cause |
|---|---|---|---|---|
| 103 | 43292 | 46595 | No | Search miss: multi-word phrases ("security systems"); "supply" could have been read as wholesale |
| 107 | 85609 | 85509 | No | Search miss: grey case; 856 is support other than teaching, so teaching goes to 855. The model doesn't compare codes in the same group |
| 114 | 95120 | 47411 | No | Search miss (found on Thursday's run, so it varies) |
| 119 | 81211 | 46499 | No | Search miss: multi-word phrase ("wholesale of household equipment"), and the reason shows the model also ignored rule 3 |
| 106 | 46639 | 46541 | Yes | Ranking miss: wrong pick |
| 109 | 46461 | 46213 | Yes | Ranking miss: swap |
| 115 | 96040 | 82303 | Yes | Ranking miss: swap |

- **5 of 7 misses are the wrong activity:** in 103, 114 and 119 the agent's primary is the gold secondary (the finder found only the side activity), and 109 and 115 are swaps.
- **Rule 3 ignored twice** (103 in the 21 Dec smoke test, 119 here). Watch on the 50 rows; if it recurs, rule 3's wording in the ranker prompt is the next ranker fix.
- `results.csv` saved candidates but not keywords, so Thursday's finder recall CSVs were used for the keyword review.

**Next fix (chosen 27 Dec 2026): all-words search match.** A multi-word keyword matches a row when all its words appear, in any order (so "wholesale construction materials" finds "Wholesale of construction materials"). Behind a setting, off by default, tested offline. Evidence: 2 of the 3 reviewed search misses (103, 119) were multi-word phrases.

**All-words search (28 Dec 2026):** `all_words` setting, off by default. A multi-word keyword matches when every word appears anywhere in the row (across fields), after dropping stopwords. Single words unchanged.

**Offline replay (28 Dec 2026, no API):** the keywords logged in the 3 finder recall runs, replayed on the real table for 103, 107, 114 and 119.

| Row | Off | On | Note |
|---|---|---|---|
| 103 | 1/3 runs | 1/3 runs | Found only via single words ("security", "safety equipment"); rank 2 → 4 on, still top 10 |
| 107 | 0/3 | 0/3 | "tuition", "school", "enrichment" never appear in 85509's text |
| 114 | 3/3 | 3/3 | Already found with it off |
| 119 | 0/3 | 1/3 | "wholesale household" finds 46499 at rank 4 with it on |

- **Result:** a small, safe gain (+1, 0 lost).
- **Remaining misses are a vocabulary gap**, not matching: the model's words differ from SSIC's ("tuition" vs "training courses", "security systems" vs "security and safety equipment"). Word matching can't bridge that.
- **Next big finder candidate (after the 50-row run): search by meaning (embeddings)**, as listed in the build spec under RAG basics.
- The replay reuses old keywords only. A live run can change later searches, so Thursday's live off/on check still runs.
- **Live check command (29 Dec 2026):** `python scripts/try_finder.py --title-first off --all-words on`, compared with `off_run1` and `off_run2`. See "Finder recall check" for the option and the abandoned `on_run2`.

**All-words live run (29 Dec 2026, finder alone, 20 holdout rows, title_first off, run `off_all_words_on_run1`):** recall 17/20, the same as both off runs.

| | off run 1 | off run 2 | all_words on |
|---|---|---|---|
| Recall | 17/20 | 17/20 | 17/20 |
| Candidates per row (mean / median / max) | 14.55 / 14 / 46 | 12.3 / 13.5 / 27 | 8.95 / 6 / 32 |
| Requests per row | 7.7 | 7.75 | 6.1 |
| Rows that hit the search limit | 5 | 6 | 3 |

- **Same 3 misses (103, 107, 119).** 103: "security systems" and "alarm systems"; the gold row says "security and safety equipment" (off run 2 found it only via "security"). 107: 32 candidates from "tuition", "school" and similar; none is in 85509. 119: the model didn't search "wholesale household" this time, so the replay's +1 didn't happen live.
- **112** was found here and in off run 1 but not off run 2: run-to-run noise.
- **Real effect: fewer candidates and requests at the same recall** (median 14 → 6). A shorter list for the ranker.
- One run of 20 rows, so weak evidence. The misses are a vocabulary gap, which word matching can't fix.
- The run stopped once at row 107 (10 × 503) and was continued with the same command.

**Search flags in `ssic-eval` (31 Dec 2026):** `--all-words on|off` and `--title-first on|off`, both default `off`, passed into `Settings` and saved in `run.json`. The defaults in `config.py` are unchanged, so past runs still reproduce. The default folder name doesn't include these flags, so an "on" run needs its own `--out`. 211 tests passing.

**50 rows, both agents, all_words on (29-31 Dec 2026, rules on, retry on, title_first off, temperature 0):** folders `results/ssic_description_tagged_50_baseline_all_words` and `results/ssic_description_tagged_50_two_step_all_words`.

| | Baseline | Two-step |
|---|---|---|
| Primary accuracy | 38/50 = 76.0% (95% CI 62.6-85.7%) | 35/50 = 70.0% (95% CI 56.2-80.9%) |
| Primary or secondary | 84% | 80% |
| Valid rate | 100% | 100% |
| Candidate recall, primary | - | 92% |
| API requests per row | 4.72 | 6.40 |
| Tokens per row (every request) | 6,537 | 11,422 |

- Paired: only the baseline right on 8 rows (5, 9, 15, 22, 23, 33, 37, 44), only two-step right on 5 (16, 28, 29, 32, 41), both wrong on 7. McNemar p = 0.58: no evidence either way. Same direction as the holdout (75% vs 65%).
- In all 8 rows only the baseline got right, the gold code was in the two-step's candidates: ranker errors. The baseline's 5 misses there were close neighbours (same 4-digit group).
- Two-step costs about 1.4 times the requests and 1.7 times the tokens. Neither agent reaches 80%.

**Two-step misses on the 50 rows (15), sorted by cause:**
- **Search misses (4):**
  - Vocabulary gap (2): 35 ("mobile communications" vs "telecommunication"), 47 ("business management", "holding company" vs "head office", "managing of related company").
  - Top-10 cut (2): 26 ("training" has 19 matches, 85509 is 14th; 10th with title_first), 39 ("consultancy" has 28 matches, 71129 is 21st).
- **Swaps, gold secondary picked as primary (4):** 15, 22, 30, 48. 47 is also one, counted above.
- **Wrong picks (7):** 5 (18112 printing; the notes accept it if printing dominates), 9 and 33 (sibling codes), 23, 31, 37, 44. In 9, 37 and 44 the gold primary was picked as the secondary.
- **Rule 3 not ignored:** in 9, 22 and 31 a sales code was picked, just the wrong one. Rule 2 broken once (22: "distribution and retail supply" picked as retail).
- **Rule 4 (n.e.c. only when no specific code fits) ignored 4 times:** 23, 30, 33 and 37 picked an n.e.c. code over a specific one in the list. 46541 was passed over in 30 and 33, as in holdout 106.
- **So:** the ranker is the main gap (finder recall 92%, accuracy 70%). A ranker fix on rule 4 and on order would target about 9 of 15 misses. On the finder side, the search limit matters as much as vocabulary.

**To do before the next eval run:**
- ~~Save `keywords` in the two-step results, with a test.~~ Done 27 Dec 2026.
- ~~Run both agents on the 50 rows.~~ Done 31 Dec 2026 with all_words on. Still to do: both agents with all_words off (default folders), for the off-vs-on comparison.

**Parked ideas (not now):**
- **Check the neighbours:** in code, add the sibling codes (same 4-digit group) of each candidate, so the ranker compares within the group (from 107).
- **Synonyms:** a small mapping in code, e.g. "supply" to "wholesale" (from 103).

## Verification
- `pytest` passes offline; `ruff check .` is clean.
- Fresh clone: `pip install -e .` (or `uv sync`), then `ssic-eval --set data/holdout_20_new.xlsx --agent baseline --no-retry` reproduces about 65%, which shows the refactor didn't change behaviour.
- `ssic-eval --agent two_step` on the tune set writes rows with primary, secondary, reason and tokens, and writes `run.json` with the settings.
- Interrupt a run (or force a `QuotaExhausted`) and rerun to check that it resumes without duplicate rows.

## Decisions (confirmed)
- `secondary` may be `None` when a business has only one activity.
- The ranker may choose only from the finder's valid candidates. It can't add new codes.
- Gold labels go in new `Gold primary` / `Gold secondary` columns. The holdout/50-row files get those columns added or mapped from `My code`.
- Packaging is `pyproject.toml` + pip (switching to uv is easy if you prefer it).
