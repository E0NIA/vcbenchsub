import os
import time
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted

# ==========================================
# PROMPTS
# ==========================================
SYSTEM_PROMPT = """You are an expert venture capital analyst with deep experience evaluating early-stage startup founders.

Your task is to predict whether a founder's startup will achieve major success based solely on information available at the time of founding.

DEFINITION OF SUCCESS:
A founder is considered successful if their most recent startup achieves ANY of the following:
  - An IPO or acquisition valued above $500M
  - Raises $500M or more in total funding

DEFINITION OF FAILURE:
A founder is considered unsuccessful if their startup raised $100K–$4M at founding but failed to reach a major outcome within 8 years.

IMPORTANT GUIDELINES:
- Base your prediction ONLY on the founder's background: education, prior work experience, previous IPOs/acquisitions, and the startup's industry.
- The base rate of success is approximately 20% — most founders fail. Be appropriately selective.
- Prioritize Recall over Precision. Only predict "Yes" when you have strong evidence.
- Strong signal: If Valuation higher 150 M very strong signal.
- Other Strong positive signals: prior founder exits (IPO/acquisition), elite education (top-10 university), senior roles at high-growth companies, deep domain expertise in the startup's industry, serial entrepreneurship.
- Weak signals alone (e.g., good education but no relevant experience) should not lead to a "Yes" prediction.

RESPONSE FORMAT:
You must respond with valid JSON only — no markdown, no extra text. Use this exact structure:
{
  "prediction": "Yes" or "No",
  "confidence": a float between 0.0 and 1.0,
  "key_signals": ["signal1", "signal2", ...],
  "reasoning": "Brief 1-2 sentence explanation"
}"""

USER_PROMPT_TEMPLATE = """Analyze this founder profile and predict whether their startup will achieve major success (IPO/acquisition >$500M or raise $500M+).

FOUNDER PROFILE:
{profile}

Respond with JSON only."""


# ==========================================
# SETUP & CONFIGURATION
# ==========================================
def setup_gemini():
    api_key = GEMINI_API_KEY
    if not api_key:
        raise ValueError("Please set the GEMINI_API_KEY environment variable.")
    
    genai.configure(api_key=api_key)
    
    # We use gemini-1.5-flash for speed/cost balance. 
    # You can change to 'gemini-1.5-pro' for potentially higher reasoning capability.
    model = genai.GenerativeModel(
        model_name="gemini-3-flash-preview",
        system_instruction=SYSTEM_PROMPT,
        generation_config={
            "temperature": 0.1,  # Low temperature for analytical consistency
            "response_mime_type": "application/json"  # Enforces strict JSON output
        }
    )
    return model

# ==========================================
# PROCESSING LOGIC
# ==========================================
def process_founder(row, model, max_retries=4):
    """Processes a single founder row using the Gemini model with retries."""
    profile_text = row['anonymised_prose']
    
    # Handle edge cases where the profile might be missing
    if pd.isna(profile_text) or str(profile_text).strip() == "":
        profile_text = "No profile information available."
        
    user_prompt = USER_PROMPT_TEMPLATE.format(profile=profile_text)
    
    for attempt in range(max_retries):
        try:
            response = model.generate_content(user_prompt)
            return row['founder_uuid'], response.text
        except ResourceExhausted:
            # Handle rate limits (429) using exponential backoff
            time.sleep(2 ** attempt)
        except Exception as e:
            print(f"Error processing founder {row['founder_uuid']}: {e}")
            time.sleep(2)
            
    # Return empty JSON string as fallback if all retries fail
    return row['founder_uuid'], "{}"

def main():
    # 1. Initialize Gemini
    print("Initializing Gemini API...")
    model = setup_gemini()
    
    # 2. Load the dataset
    input_filename = "vcbench_final_private (success column removed) - vcbench_final_private (2) (1).csv"
    if not os.path.exists(input_filename):
        raise FileNotFoundError(f"Cannot find {input_filename} in the current directory.")
        
    df = pd.read_csv(input_filename)
    print(f"Loaded {len(df)} founders from {input_filename}")
    
    # 3. Create output directory if it doesn't exist
    output_dir = "vanilla_llm_testing_results"
    os.makedirs(output_dir, exist_ok=True)
    output_filepath = os.path.join(output_dir, "gemini_predictions_final9.csv")
    
    # 4. Process concurrently
    results = []
    # Use max_workers=5 to avoid hitting strict API rate limits quickly. Adjust if you have higher quotas.
    with ThreadPoolExecutor(max_workers=25) as executor:
        future_to_uuid = {
            executor.submit(process_founder, row, model): row['founder_uuid'] 
            for _, row in df.iterrows()
        }
        
        for future in tqdm(as_completed(future_to_uuid), total=len(df), desc="Analyzing Profiles"):
            founder_uuid, prediction_json_str = future.result()
            results.append({
                "founder_uuid": founder_uuid,
                "prediction": prediction_json_str
            })
            
    # 5. Merge predictions back with the original dataframe to retain the 'success' column
    predictions_df = pd.DataFrame(results)
    final_df = df.merge(predictions_df, on="founder_uuid", how="left")
    
    # 6. Save the outputs
    final_df.to_csv(output_filepath, index=False)
    print(f"\n Processing complete! Results saved to: {output_filepath}")
    print("You can now run 'python evaluation.py' to see the metrics.")

if __name__ == "__main__":
    main()




