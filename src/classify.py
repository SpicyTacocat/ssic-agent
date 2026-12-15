import os
import time

import pandas as pd
from google import genai
from pydantic import BaseModel, Field

from ssic_agent.config import Settings
from ssic_agent.data import SsicIndex, load_ssic
from ssic_agent.llm import make_client, token_count, with_backoff
from ssic_agent.tools import make_search_tool

settings = Settings()  # change settings here, e.g. Settings(use_rules=False)
DESC_PATH = "data/ssic_description_tagged_50.xlsx"
assert os.path.exists(DESC_PATH), f"{DESC_PATH} not found; run from the repo root"

class SSICResult(BaseModel):
    code: str = Field(pattern=r"^\d{5}$")   # exactly 5 digits

MODEL_ID_LIST = [settings.model_id]
# Not using "gemini-3.1-flash-lite"
print(f"Using model(s): {MODEL_ID_LIST}")
print(f"Using temperature: {settings.temperature}")
print(f"Using retry: {settings.use_retry}")
print(f"Using rules: {settings.use_rules}")

client = make_client()
index = SsicIndex(load_ssic(settings.ssic_path))
search_ssic_code = make_search_tool(index, settings.search_limit)

# Fail fast test for the section lookup before running model
assert index.section("82304") == "O", "Issue with section lookup, expected 'O' for code '82304'"

if settings.use_rules:
    inst = '''
    You are an employee of the Singapore Department of Statistics. You are tasked with providing the appropriate Singapore Standard Industrial Classification (SSIC) code for a given principal activity.
    You will pick crucial keywords from the principal activities and use search_ssic_code tool to find the most appropriate 5 digit SSIC code (e.g. '82304') for the given principal activity. 

    Rules for assigning SSIC codes:
    1. If several activities are listed, choose the code for the activity that brings the most value.
    2. Sales to businesses = wholesale (46xxx). Sales to the public = retail (47xxx). If unclear, assume sales to businesses.
    3. If sales are stated with other activities, lean towards the sales activity as it is usually the most significant.
    4. Use an "n.e.c." code only when no specific code fits.
    '''
else:
    inst = '''
    You are an employee of the Singapore Department of Statistics. You are tasked with providing the appropriate Singapore Standard Industrial Classification (SSIC) code for a given principal activity.
    You will pick crucial keywords from the principal activities and use search_ssic_code tool to find the most appropriate 5 digit SSIC code (e.g. '82304') for the given principal activity. 
    '''

config = genai.types.GenerateContentConfig(
    temperature=settings.temperature,
    system_instruction=inst,
    tools=[search_ssic_code,],
    response_mime_type="application/json",
    response_schema=SSICResult,
)

def classify(principal_activity, model_id) -> tuple[str, str, float, int]:
    """
    Classify the principal activity description into its respective SSIC 5 digit code, section letter, also how long it took and the number of tokens used.
    Returns a tuple of (code, section, seconds, tokens).
    """
    return with_backoff(lambda: classify_once(principal_activity, model_id), settings)

def classify_once(principal_activity, model_id) -> tuple[str, str, float, int]:
    """Make one attempt at classify(), without waiting out rate limits."""
    start_time = time.perf_counter()
    response = client.models.generate_content(
        model=model_id,
        config=config,
        contents=f'Provide a possible SSIC code for the given principal activity: "{principal_activity}"',
    )
    print(response.text)
    end_time = time.perf_counter()
    seconds = round(end_time - start_time,2)

    result = response.parsed
    code = result.code if result else None
    tokens = token_count(response)

    if code not in index.valid_codes and settings.use_retry:

        start_time = time.perf_counter()
        response = client.models.generate_content(
            model=model_id,
            config=config,
            contents=f'For principal activity: "{principal_activity}", your previous answer SSIC {code} is not a valid SSIC 2025 code. Use search_ssic_code and return a code that appears in its results.',
        )
        print(f'Response: {response.text}')
        end_time = time.perf_counter()
        seconds += round(end_time - start_time,2)
        result = response.parsed
        code = result.code if result else None
        tokens += token_count(response)

    if code not in index.valid_codes:
        code, section = f"Invalid SSIC, {code}", "NA"
    else:
        section = index.section(code)

    return code, section, seconds, tokens

# Checking own data for consistency between my_ssic and my_section

desc_df = pd.read_excel(DESC_PATH, dtype=str)
for col in ["Run 1 code", "Run 2 code", "My code"]:
    desc_df[col] = desc_df[col].str.strip()  # Remove leading/trailing whitespace
    if col == 'My code':
        assert desc_df[col].str.len().eq(5).all(), "Some SSIC codes are not 5 characters; check leading zeros"
desc_df = desc_df[["ID", "Run 1 code", "Run 2 code", "My code", 'Run 1 code match', 'Run 2 code match', 'Business Activity Description']]
desc_df_correct = desc_df.loc[(desc_df['Run 1 code match'].str.lower() == "true") & (desc_df['Run 2 code match'].str.lower() == "true"), :].head(5)
desc_df_wrong = desc_df.loc[(desc_df['Run 1 code match'].str.lower() == "false") | (desc_df['Run 2 code match'].str.lower() == "false"), :]
desc_df_concat = pd.concat([desc_df_correct, desc_df_wrong], ignore_index=True)
desc_df = desc_df_concat.copy()

for model in MODEL_ID_LIST:
    model_name = model.split('-')[0] + '-' + model.split('-')[1]
    out_file = f"results_{model_name}_t0_modified_rules.csv"

    # 1. Load what's already done (if anything)
    if os.path.exists(out_file):
        done = pd.read_csv(out_file, dtype={"code": str})
        assert not done["code"].str.startswith(("Limit", "Failed"), na=False).any(), \
        f"{out_file} has failed rows saved as done; delete those rows and rerun"
        done_ids = set(done["ID"])
    else:
        done_ids = set()

    # 2. Only process rows not yet done
    todo = desc_df[~desc_df["ID"].isin(done_ids)]
    print(f"{model_name}: {len(done_ids)} done, {len(todo)} to go")

    for _, row in todo.iterrows():
        try:
            print(f'>>> Running {model_name}...')
            code, section, seconds, tokens = classify(row["Business Activity Description"], model_id=model)
        except RuntimeError as e:          # your "quota exhausted" error
            print(e)
            break                          # stop this model; saved rows are safe

        # 3. Save this one row immediately (append)
        pd.DataFrame([{
            "ID": row["ID"], "code": code, "section": section,
            "seconds": seconds, "tokens": tokens,
        }]).to_csv(out_file, mode="a", header=not os.path.exists(out_file), index=False)
        

# Close the sync client to release resources.
client.close()

