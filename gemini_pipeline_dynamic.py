import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted
from tqdm import tqdm


STRICT_SYSTEM_PROMPT = """You are an expert venture capital analyst with deep experience evaluating early-stage startup founders.

Your task is to predict whether a founder's startup will achieve major success based solely on information available at the time of founding.

DEFINITION OF SUCCESS:
A founder is considered successful if their most recent startup achieves ANY of the following:
  - An IPO or acquisition valued above $500M
  - Raises $500M or more in total funding

DEFINITION OF FAILURE:
A founder is considered unsuccessful if their startup raised $100K-$4M at founding but failed to reach a major outcome within 8 years.

STRICT RULES FOR EVALUATION:
1. The base rate of success is approximately 9% - most founders fail. Prioritize PRECISION over recall.
2. Education alone is not enough to predict "Yes".
3. Predict "Yes" only when there is strong evidence such as prior exits, exceptional domain fit, repeated founder success, or highly relevant senior leadership.
4. Domain mismatch is a major negative signal unless offset by unusually strong founder outcomes.
5. Weak or ambiguous evidence should default to "No".

You may use the evolving playbook supplied by the user prompt, but only if it is consistent with these core rules.

RESPONSE FORMAT:
You must respond with valid JSON only using this structure:
{
  "prediction": "Yes" or "No",
  "confidence": a float between 0.0 and 1.0,
  "key_signals": ["signal1", "signal2"],
  "reasoning": "Brief 1-2 sentence explanation"
}"""


INITIAL_PLAYBOOK = """# Dynamic VC Prediction Playbook

This file is an evolving set of heuristics learned from labeled founder profiles.

## Stable Core Rules
- Default to `No` unless evidence for exceptional founder quality is strong.
- Prior exits, repeated founder success, and direct domain expertise matter most.
- Elite education can support a thesis, but should not be enough by itself.
- Leadership seniority is helpful only when it appears relevant to the startup domain or reflects rare founder quality.

## What To Update
- Add compact, evidence-backed heuristics from labeled examples.
- Prefer generalizable rules over one-off anecdotes.
- Note important false-positive and false-negative patterns.
- Keep the playbook concise and organized.
"""


PREDICTION_PROMPT_TEMPLATE = """Use the strict system rules plus the evolving playbook below.

EVOLVING PLAYBOOK:
{playbook}

FOUNDER PROFILE:
{profile}

Return JSON only."""


MEMORY_UPDATE_PROMPT_TEMPLATE = """You are maintaining a markdown playbook that distills lessons from labeled venture prediction examples.

Update the playbook using the new batch of labeled examples. Keep it concise, concrete, and generalizable.
Do not include chain-of-thought. Do not quote long profile text. Preserve useful existing rules.
Focus on:
- signals that strongly support `Yes`
- signals that should still remain `No`
- common traps
- calibration notes that improve precision

CURRENT PLAYBOOK:
{playbook}

BATCH OF NEW LABELED EXAMPLES
{batch_examples}

Return markdown only. Keep it under 500 words."""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sequential Gemini pipeline that learns an evolving markdown playbook from labeled train data."
    )
    parser.add_argument(
        "--train",
        default="VCBench-Starter-Kit/vcbench_final_public.csv",
        help="Labeled training CSV used to refine the markdown playbook.",
    )
    parser.add_argument(
        "--test",
        default="VCBench-Starter-Kit/vcbench_final_public_sample100.csv",
        help="Local test CSV scored after training. Defaults to the public sample file.",
    )
    parser.add_argument(
        "--output-dir",
        default="vanilla_llm_testing_results",
        help="Directory where predictions and learned markdown are saved.",
    )
    parser.add_argument(
        "--memory-file",
        default=None,
        help="Optional explicit path for the evolving markdown playbook.",
    )
    parser.add_argument(
        "--model",
        default="gemini-3-flash-preview",
        help="Gemini model name.",
    )
    parser.add_argument(
        "--mode",
        choices=["train_test", "infer_only"],
        default="train_test",
        help="train_test builds/updates memory from train before testing; infer_only reuses a saved memory file.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help="Number of train rows to predict before refreshing the playbook.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        help="Parallel workers used inside each prediction batch.",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional cap for train rows, useful for quick experiments.",
    )
    parser.add_argument(
        "--max-test-rows",
        type=int,
        default=None,
        help="Optional cap for test rows, useful for quick experiments.",
    )
    return parser.parse_args()


def setup_gemini(model_name: str):
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY before running.")

    genai.configure(api_key=api_key)
    return genai.GenerativeModel(
        model_name=model_name,
        system_instruction=STRICT_SYSTEM_PROMPT,
        generation_config={
            "temperature": 0.1,
            "response_mime_type": "application/json",
        },
    )


def setup_markdown_model(model_name: str):
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY before running.")

    genai.configure(api_key=api_key)
    return genai.GenerativeModel(
        model_name=model_name,
        generation_config={
            "temperature": 0.1,
        },
    )


def load_csv(path: str, require_label: bool = False) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot find CSV: {path}")

    df = pd.read_csv(csv_path)
    required_columns = {"founder_uuid", "anonymised_prose"}
    if require_label:
        required_columns.add("success")

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    return df


def normalize_profile(value) -> str:
    if pd.isna(value) or str(value).strip() == "":
        return "No profile information available."
    return str(value)


def extract_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse JSON from model response: {raw_text[:200]}")
        data = json.loads(match.group())

    prediction = str(data.get("prediction", "No")).strip().capitalize()
    if prediction not in {"Yes", "No"}:
        prediction = "No"

    confidence = data.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    key_signals = data.get("key_signals", [])
    if not isinstance(key_signals, list):
        key_signals = [str(key_signals)]

    return {
        "prediction": prediction,
        "confidence": max(0.0, min(1.0, confidence)),
        "key_signals": [str(signal) for signal in key_signals],
        "reasoning": str(data.get("reasoning", "")).strip(),
        "raw_response": raw_text,
    }


def generate_with_retries(model, prompt: str, max_retries: int = 4):
    for attempt in range(max_retries):
        try:
            return model.generate_content(prompt)
        except ResourceExhausted:
            time.sleep(2 ** attempt)
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(2 ** attempt)


def predict_founder(row, prediction_model, playbook_markdown: str) -> dict:
    profile_text = normalize_profile(row["anonymised_prose"])
    prompt = PREDICTION_PROMPT_TEMPLATE.format(
        playbook=playbook_markdown,
        profile=profile_text,
    )

    response = generate_with_retries(prediction_model, prompt)
    parsed = extract_json(response.text)
    parsed["founder_uuid"] = row["founder_uuid"]
    parsed["profile"] = profile_text
    return parsed


def format_batch_examples(batch_rows: list[dict]) -> str:
    formatted_examples = []
    for item in batch_rows:
        formatted_examples.append(
            "\n".join(
                [
                    f"- Founder UUID: {item['founder_uuid']}",
                    f"- True label: {item['true_label']}",
                    f"- Model prediction: {item['prediction']}",
                    f"- Model confidence: {item['confidence']}",
                    f"- Model reasoning: {item['reasoning'] or 'None'}",
                    f"- Key signals: {', '.join(item['key_signals']) or 'None'}",
                    f"- Founder profile: {item['profile']}",
                ]
            )
        )
    return "\n\n".join(formatted_examples)


def update_playbook(batch_rows: list[dict], markdown_model, current_playbook: str) -> str:
    prompt = MEMORY_UPDATE_PROMPT_TEMPLATE.format(
        playbook=current_playbook,
        batch_examples=format_batch_examples(batch_rows),
    )

    response = generate_with_retries(markdown_model, prompt)
    updated = response.text.strip()
    return updated if updated else current_playbook


def predict_rows_in_parallel(rows: list[dict], prediction_model, playbook: str, workers: int) -> list[dict]:
    predictions = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(predict_founder, row, prediction_model, playbook): row
            for row in rows
        }
        for future in as_completed(futures):
            row = futures[future]
            try:
                prediction = future.result()
            except Exception as exc:
                prediction = {
                    "founder_uuid": row["founder_uuid"],
                    "profile": normalize_profile(row["anonymised_prose"]),
                    "prediction": "No",
                    "confidence": 0.0,
                    "key_signals": [],
                    "reasoning": "",
                    "raw_response": "",
                    "error": str(exc),
                }
            predictions.append(prediction)

    predictions_by_id = {str(item["founder_uuid"]): item for item in predictions}
    ordered_predictions = [predictions_by_id[str(row["founder_uuid"])] for row in rows]
    return ordered_predictions


def run_training_loop(
    train_df: pd.DataFrame,
    prediction_model,
    markdown_model,
    playbook_path: Path,
    batch_size: int,
    workers: int,
) -> tuple[list[dict], str]:
    playbook = INITIAL_PLAYBOOK
    training_rows = []
    train_records = train_df.to_dict("records")

    for batch_start in tqdm(
        range(0, len(train_records), batch_size),
        total=(len(train_records) + batch_size - 1) // batch_size,
        desc="Training batches",
        unit="batch",
    ):
        batch_rows = train_records[batch_start: batch_start + batch_size]
        batch_predictions = predict_rows_in_parallel(
            rows=batch_rows,
            prediction_model=prediction_model,
            playbook=playbook,
            workers=workers,
        )

        memory_batch_rows = []
        for row, prediction in zip(batch_rows, batch_predictions):
            training_rows.append({
                "founder_uuid": row["founder_uuid"],
                "true_label": row["success"],
                "prediction": prediction["prediction"],
                "confidence": prediction["confidence"],
                "key_signals": json.dumps(prediction["key_signals"]),
                "reasoning": prediction["reasoning"],
            })
            memory_batch_rows.append({
                "founder_uuid": row["founder_uuid"],
                "true_label": row["success"],
                "prediction": prediction["prediction"],
                "confidence": prediction["confidence"],
                "key_signals": prediction["key_signals"],
                "reasoning": prediction["reasoning"],
                "profile": prediction["profile"],
            })

        playbook = update_playbook(memory_batch_rows, markdown_model, playbook)
        playbook_path.write_text(playbook, encoding="utf-8")

    return training_rows, playbook


def run_test_loop(
    test_df: pd.DataFrame,
    prediction_model,
    playbook: str,
    seen_train_ids: set[str],
    workers: int,
) -> list[dict]:
    test_rows = []
    test_records = test_df.to_dict("records")
    predictions = []
    for batch_start in tqdm(
        range(0, len(test_records), workers),
        total=(len(test_records) + workers - 1) // workers,
        desc="Testing with learned playbook",
        unit="batch",
    ):
        batch_rows = test_records[batch_start: batch_start + workers]
        predictions.extend(
            predict_rows_in_parallel(
                rows=batch_rows,
                prediction_model=prediction_model,
                playbook=playbook,
                workers=workers,
            )
        )

    for row, prediction in zip(test_records, predictions):
        test_rows.append({
            "founder_uuid": row["founder_uuid"],
            "seen_in_train": str(row["founder_uuid"]) in seen_train_ids,
            "prediction": prediction["prediction"],
            "confidence": prediction["confidence"],
            "key_signals": json.dumps(prediction["key_signals"]),
            "reasoning": prediction["reasoning"],
        })
    return test_rows


def maybe_limit_rows(df: pd.DataFrame, max_rows: int | None) -> pd.DataFrame:
    if max_rows is None:
        return df
    return df.head(max_rows).copy()


def exclude_test_rows_from_train(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    test_ids = {str(value) for value in test_df["founder_uuid"].astype(str)}
    filtered_train_df = train_df[~train_df["founder_uuid"].astype(str).isin(test_ids)].copy()
    removed_count = len(train_df) - len(filtered_train_df)
    return filtered_train_df, removed_count


def build_prediction_json(row: pd.Series) -> str:
    payload = {
        "prediction": row["prediction"],
        "confidence": row["confidence"],
        "key_signals": json.loads(row["key_signals"]) if isinstance(row["key_signals"], str) else row["key_signals"],
        "reasoning": row["reasoning"],
    }
    return json.dumps(payload)


def save_eval_compatible_output(source_df: pd.DataFrame, predictions_df: pd.DataFrame, output_path: Path):
    merged = source_df.merge(predictions_df, on="founder_uuid", how="left")
    merged["prediction_json"] = merged.apply(build_prediction_json, axis=1)
    merged["prediction_label"] = merged["prediction"]
    merged["prediction"] = merged["prediction_json"]
    merged.to_csv(output_path, index=False)
    return merged


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    playbook_path = Path(args.memory_file) if args.memory_file else output_dir / "gemini_dynamic_playbook.md"
    prediction_model = setup_gemini(args.model)
    print(f"Mode: {args.mode}")
    print(f"Playbook path: {playbook_path}")

    if args.mode == "train_test":
        markdown_model = setup_markdown_model(args.model)
        print("Loading train and test datasets...")
        train_df = load_csv(args.train, require_label=True)
        test_df = maybe_limit_rows(load_csv(args.test, require_label=False), args.max_test_rows)
        train_df, removed_overlap = exclude_test_rows_from_train(train_df, test_df)
        train_df = maybe_limit_rows(train_df, args.max_train_rows)
        print(f"Training rows: {len(train_df)}")
        print(f"Test rows: {len(test_df)}")
        print(f"Removed overlapping test rows from train: {removed_overlap}")
        print(f"Batch size: {args.batch_size}")
        print(f"Workers: {args.workers}")

        print("Running batched training loop with periodic playbook updates...")
        training_rows, learned_playbook = run_training_loop(
            train_df=train_df,
            prediction_model=prediction_model,
            markdown_model=markdown_model,
            playbook_path=playbook_path,
            batch_size=args.batch_size,
            workers=args.workers,
        )

        train_output_path = output_dir / "gemini_dynamic_train_predictions.csv"
        training_predictions_df = pd.DataFrame(training_rows)
        training_predictions_df.to_csv(train_output_path, index=False)
        print(f"Saved training predictions to: {train_output_path}")
        train_eval_output_path = output_dir / "gemini_dynamic_train_predictions_eval.csv"
        save_eval_compatible_output(train_df, training_predictions_df, train_eval_output_path)
        print(f"Saved evaluation-compatible train predictions to: {train_eval_output_path}")
        seen_train_ids = {str(value) for value in train_df["founder_uuid"].astype(str)}
    else:
        if not playbook_path.exists():
            raise FileNotFoundError(
                f"Memory file not found for infer_only mode: {playbook_path}"
            )
        print("Loading test dataset for inference-only mode...")
        test_df = maybe_limit_rows(load_csv(args.test, require_label=False), args.max_test_rows)
        learned_playbook = playbook_path.read_text(encoding="utf-8")
        seen_train_ids = set()
        print(f"Test rows: {len(test_df)}")
        print(f"Workers: {args.workers}")

    print("Running test loop using the learned playbook...")
    test_rows = run_test_loop(
        test_df=test_df,
        prediction_model=prediction_model,
        playbook=learned_playbook,
        seen_train_ids=seen_train_ids,
        workers=args.workers,
    )

    test_output_path = output_dir / "gemini_dynamic_sample_predictions.csv"
    test_predictions_df = pd.DataFrame(test_rows)
    test_predictions_df.to_csv(test_output_path, index=False)
    print(f"Saved test predictions to: {test_output_path}")
    if "success" in test_df.columns:
        test_eval_output_path = output_dir / "gemini_dynamic_sample_predictions_eval.csv"
        save_eval_compatible_output(test_df, test_predictions_df, test_eval_output_path)
        print(f"Saved evaluation-compatible test predictions to: {test_eval_output_path}")
    print("Finished dynamic Gemini pipeline.")


if __name__ == "__main__":
    main()
