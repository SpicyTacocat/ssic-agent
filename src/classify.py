import os
import time

import pandas as pd
from google import genai
from google.genai import errors
from pydantic import BaseModel, Field

MAX_WAIT = 120  # seconds
USE_RETRY = True   # set False to reproduce the no-retry experiments (steps 7–8)
TEMP = 0.0
USE_RULES = True  # set False to reproduce the no-rules experiments (steps 1-6)
SSIC_PATH = "data/ssic2025-cleaned.xlsx"
assert os.path.exists(SSIC_PATH), f"{SSIC_PATH} not found; run from the repo root"
DESC_PATH = "data/ssic_description_tagged_50.xlsx"
assert os.path.exists(DESC_PATH), f"{DESC_PATH} not found; run from the repo root"

class SSICResult(BaseModel):
    code: str = Field(pattern=r"^\d{5}$")   # exactly 5 digits

# All models can be found here: https://aistudio.google.com/docs/models
MODEL_ID_LIST = ["gemini-3.5-flash-lite"]  # Replace with your desired model ID
# Not using "gemini-3.1-flash-lite"
print(f"Using model(s): {MODEL_ID_LIST}")
print(f"Using temperature: {TEMP}")
print(f"Using retry: {USE_RETRY}")
print(f"Using rules: {USE_RULES}")

client = genai.Client()

ssic_5d = pd.read_excel(SSIC_PATH, dtype={"SSIC_5D": str})  # Load the SSIC 5-digit data
assert ssic_5d["SSIC_5D"].str.len().eq(5).all(), "Some SSIC codes are not 5 characters; check leading zeros"
VALID_CODES = set(ssic_5d["SSIC_5D"])

def search_ssic_code(keyword: str) -> list[dict]:
    '''
    Use this function when requested for the SSIC 5-digit codes based on a keyword search.
    Returns a dictionary of SSIC 5-digit codes that match the provided keyword in their title, definition, or example.
    '''
    print(keyword)
    possible_ssic_5d = ssic_5d.loc[lambda x:
                               (x['Title'].str.contains(keyword, case=False, na=False, regex=False))
                              | (x['Definition'].str.contains(keyword, case=False, na=False, regex=False))
                              | (x['Example'].str.contains(keyword, case=False, na=False, regex=False)),
                              :]
    possible_ssic_5d = possible_ssic_5d.head(10)

    if possible_ssic_5d.empty:
        return [{"SSIC_5D": "No matching SSIC", "Section": "NA", "Title": "No matching SSIC 5-digit codes found, try a broader word", "Definition": "No matching SSIC 5-digit codes found, try a broader word", "Example": ""}]
    else:
        return possible_ssic_5d.to_dict(orient="records")

def section_for_code(code: str) -> str:
    """
    Use this function when requested for the section letter of the found SSIC 5-digit code from search_ssic tool.
    Returns the section letter for a given SSIC 5-digit code.
    """
    section = ssic_5d.loc[ssic_5d['SSIC_5D'] == code, 'Section'].values
    if len(section) > 0:
        print(f"Section for SSIC 5-digit code {code}: {section[0]}")
        return section[0]
    else:
        print(f"No section found for SSIC 5-digit code {code}")
        return "No Matching Section"

# Fail fast test for section_for_code function before running model
assert section_for_code("82304") == "O", "Issue with section_for_code function, expected 'O' for code '82304'"

def get_retry_delay(e, default=20.0):
    items = e.details.get("error", {}).get("details", [])
    for item in items:
        if item.get("@type", "").endswith("RetryInfo"):
            delay = item.get("retryDelay", "")       # e.g. "8s"
            return float(delay.rstrip("s")) + 1      # 9.0
    return default    

if USE_RULES:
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
    temperature=TEMP,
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
    for attempt in range(10):              # try at most 10 times
        try:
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

            usage = response.usage_metadata 
            tokens = usage.total_token_count

            retried = False
            if code not in VALID_CODES and USE_RETRY:

                start_time = time.perf_counter()
                response = client.models.generate_content(
                    model=model_id,
                    config=config,
                    contents=f'For principal activity: "{principal_activity}", your previous answer SSIC {code} is not a valid SSIC 2025 code. Use search_ssic_code and return a code that appears in its results.',
                )
                retried = True
                print(f'Response: {response.text}')
                end_time = time.perf_counter()
                seconds += round(end_time - start_time,2)
                result = response.parsed
                code = result.code if result else None

                usage = response.usage_metadata 
                tokens += usage.total_token_count

                if code not in VALID_CODES:
                    code, section = f"Invalid SSIC, {code}", "NA"
                else:
                    section = section_for_code(code)

            elif code not in VALID_CODES:
                code, section = f"Invalid SSIC, {code}", "NA"
            else:
                section = section_for_code(code)

            return code, section, seconds, tokens
        
        except errors.ClientError as e:
            if e.code == 429:
                delay = get_retry_delay(e)
                if delay > MAX_WAIT:
                    raise RuntimeError(f"Quota exhausted, retry in {delay/3600:.1f} h. Save progress and rerun later.")
                else:
                    print(f"Rate limit exceeded. Retrying in {delay:.1f} seconds...")
                    time.sleep(delay)
            else:
                raise
        except errors.APIError as e:
            if e.code == 503:
                print("High demand. Retrying in 60 seconds...")
                time.sleep(60)
            else:
                raise  
    raise RuntimeError("Past 10th retry, save progress and rerun later.")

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

