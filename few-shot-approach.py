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

STRICT RULES FOR EVALUATION:
1. The base rate of success is approximately 9% — most founders fail. Prioritize PRECISION. Only predict "Yes" when you have overwhelming evidence.
2. DOMAIN MISMATCH RULE: If a founder is launching a startup in an industry where they have absolutely zero prior experience or academic background, you MUST predict "No".
3. LACK OF LEADERSHIP RULE: If the founder has only held junior roles (e.g., Analyst, Intern, basic Engineer) for short stints (<2 years), predict "No".
4. EDUCATION TRAP RULE: An elite education (QS Rank 1-50) is a positive signal, but without relevant domain experience or prior exits, it is NOT enough to predict "Yes". Predict "No".
5. STRONG SIGNALS (Predict "Yes" if present): Prior founder exits (Acquisitions/IPOs), C-level/VP roles at massive companies (10000+ employees) in the exact same domain, or decades of deep specialized expertise (e.g., Chief Medical Officer founding a healthcare startup).

RESPONSE FORMAT:
You must respond with valid JSON only. Use Chain of Thought reasoning by filling out the steps BEFORE the prediction:
{
  "step_1_domain_expertise_analysis": "Analyze if past roles directly match the new startup's industry.",
  "step_2_seniority_and_track_record": "Analyze leadership experience, duration of roles, and any prior exits/IPOs.",
  "step_3_education_signal": "Evaluate if the education provides a meaningful advantage.",
  "step_4_final_synthesis": "Synthesize the previous steps against the STRICT RULES.",
  "confidence": <float between 0.0 and 1.0>,
  "prediction": "Yes" or "No"
}

--- FEW-SHOT EXAMPLES ---

EXAMPLE 1 (SUCCESSFUL):
Profile:
This founder leads a startup in the Telecommunications Services industry.
Professional experience:
* Founder
* Investor
* VP (Product & Business Development)
* Director (Marketing)
* Executive in Residence / Partner in the `Venture Capital & Private Equity` industry
 They have overseen one acquisition as a founder: one Undisclosed in value.
Output:
{
  "step_1_domain_expertise_analysis": "Founder has previous executive and VP-level experience in product and marketing.",
  "step_2_seniority_and_track_record": "Exceptional track record. Has served as an Executive in Residence/Partner at a VC firm, and crucially, has successfully overseen a prior acquisition as a founder.",
  "step_3_education_signal": "No education data provided, but prior exit supersedes education.",
  "step_4_final_synthesis": "Prior successful exit as a founder combined with VC partnership experience is one of the strongest possible signals for future success.",
  "confidence": 0.95,
  "prediction": "Yes"
}

EXAMPLE 2 (UNSUCCESSFUL - EDUCATION TRAP):
Profile: This founder leads a startup in Research Services. Education: PhD in Ecology (QS rank 10). Professional experience: Scientist for 2-3 years.
Output:
{
  "step_1_evaluation": "Elite education, but lacks senior leadership or prior exits. Education alone is not enough. Default 'No'.",
  "prediction": "No"
}

EXAMPLE 3 (UNSUCCESSFUL):
Profile:
This founder leads a startup in the Electronic & Precision Equipment Manufacturing industry.
Education:
* in Geography (Institution QS rank 200+)
Professional experience:
* Director (Photography) for <2 years
* Director (Photography) for <2 years
Output:
{
  "step_1_domain_expertise_analysis": "Extreme domain mismatch. A photography background provides no technical or network advantage in Electronic & Precision Equipment Manufacturing.",
  "step_2_seniority_and_track_record": "Short stints (<2 years) in roles unrelated to the startup.",
  "step_3_education_signal": "Low-ranked (200+) degree in Geography is completely unrelated to electronics.",
  "step_4_final_synthesis": "Fails the DOMAIN MISMATCH RULE. Founder lacks relevant education, experience, and network for this industry.",
  "confidence": 0.95,
  "prediction": "No"
}

EXAMPLE 4 (UNSUCCESSFUL):
Profile:
This founder leads a startup in the Building Materials, Construction & Architecture industry.
Education:
* (Institution QS rank 200+)
Professional experience:
* VP for 2-3 years in the `Financial Services` industry (10001+ employees)
* VP for 4-5 years in the `Financial Services` industry (5001-10000 employees)
* Analyst for <2 years in the `Financial Services` industry (10001+ employees)
Output:
{
  "step_1_domain_expertise_analysis": "Complete domain mismatch. Entire career is in Financial Services, but startup is in Building Materials/Construction.",
  "step_2_seniority_and_track_record": "Good corporate seniority (VP at large financial firms), but no startup or construction industry experience.",
  "step_3_education_signal": "Low-ranked education (200+).",
  "step_4_final_synthesis": "Despite corporate VP titles, this fails the DOMAIN MISMATCH RULE. Financial services experience does not easily translate to construction materials success without prior founder exits.",
  "confidence": 0.90,
  "prediction": "No"
}
"""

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
    
    if pd.isna(profile_text) or str(profile_text).strip() == "":
        profile_text = "No profile information available."
        
    user_prompt = USER_PROMPT_TEMPLATE.format(profile=profile_text)
    
    for attempt in range(max_retries):
        try:
            response = model.generate_content(user_prompt)
            return row['founder_uuid'], response.text
        except ResourceExhausted:
            time.sleep(2 ** attempt)
        except Exception as e:
            print(f"Error processing founder {row['founder_uuid']}: {e}")
            time.sleep(2)
            
    # Return a safe fallback valid JSON 
    fallback_json = '{"prediction": "No", "confidence": 0.0, "step_4_final_synthesis": "API Failure fallback"}'
    return row['founder_uuid'], fallback_json

def main():
    print("Initializing Gemini API with Chain of Thought and Few-Shot prompting...")
    model = setup_gemini()
    
    input_filename = "VCBench-Starter-Kit/vcbench_final_public.csv"
    if not os.path.exists(input_filename):
        raise FileNotFoundError(f"Cannot find {input_filename} in the current directory.")
        
    df = pd.read_csv(input_filename)
    print(f"Loaded {len(df)} founders from {input_filename}")
    
    output_dir = "vanilla_llm_testing_results"
    os.makedirs(output_dir, exist_ok=True)
    output_filepath = os.path.join(output_dir, "gemini_optimized_predictions.csv")
    
    results = []
    # Using 5 workers limits the risk of hitting Gemini's free tier quotas too quickly
    with ThreadPoolExecutor(max_workers=5) as executor:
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
            
    predictions_df = pd.DataFrame(results)
    final_df = df.merge(predictions_df, on="founder_uuid", how="left")
    
    final_df.to_csv(output_filepath, index=False)
    
    print(f"\n[SUCCESS] Processing complete! Results saved to: {output_filepath}")
    print("You can now run 'python evaluation.py' to see the newly improved metrics.")

if __name__ == "__main__":
    main()