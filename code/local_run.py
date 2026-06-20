"""
local_run.py — Run Multi-Modal Claim verification locally on GPU (Colab/Kaggle)
=============================================================================
This script runs the entire 44-claim test set using Qwen2.5-VL-7B-Instruct
loaded locally on a GPU (e.g. Google Colab free T4, Kaggle free T4x2).
This completely avoids Groq or Gemini API daily token limits and rate limits.

Prerequisites on Colab/Kaggle:
    pip install -q transformers accelerate bitsandbytes qwen-vl-utils pillow pandas

Usage:
    python code/local_run.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image

# -- add code/ dir to path --------------------------------------------------
CODE_DIR = Path(__file__).parent
sys.path.insert(0, str(CODE_DIR))

import config as CFG
import main

# -----------------------------------------------------------------------------
# LOCAL VISION CLIENT
# -----------------------------------------------------------------------------

class LocalVisionClient:
    """Runs Qwen2.5-VL-7B-Instruct locally in 4-bit precision."""
    def __init__(self):
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        
        print("\n[LOCAL VLM] Loading Qwen2.5-VL-7B-Instruct in 4-bit precision...")
        t_start = time.time()
        
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-7B-Instruct",
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_4bit=True
        )
        self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
        
        print(f"[LOCAL VLM] Loaded model in {time.time() - t_start:.1f}s")

    def call(self, system: str, user_text: str, image_paths: list[Path]) -> str:
        import torch
        from qwen_vl_utils import process_vision_info
        
        # Format message content for Qwen2.5-VL
        content = []
        for p in image_paths:
            if p.exists():
                content.append({"type": "image", "image": str(p)})
            else:
                print(f"  [LOCAL VLM WARN] Image path not found: {p}")
                
        # Append system prompt and user prompt
        full_text = system + "\n\n" + user_text
        content.append({"type": "text", "text": full_text})
        
        messages = [{"role": "user", "content": content}]
        
        # Prepare inputs
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        )
        inputs = inputs.to("cuda")
        
        # Generate prediction
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=600)
            
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return output_text[0].strip()


# -----------------------------------------------------------------------------
# LOCAL PROCESSOR
# -----------------------------------------------------------------------------

class LocalClaimProcessor:
    def __init__(self, local_client: LocalVisionClient):
        self._vlm = local_client
        
        ev_csv  = CFG.DATASET_DIR / "evidence_requirements.csv"
        smp_csv = CFG.DATASET_DIR / "sample_claims.csv"
        self._ev_matcher  = main.EvidenceRequirementMatcher(ev_csv)
        self._few_shot    = main.FewShotSelector(smp_csv)
        
        self.stats = {
            "total_claims": 0,
            "vlm_calls": 0,
            "injections_detected": 0,
            "start_time": time.time(),
        }

    def process(self, row: pd.Series, hist: pd.Series) -> dict:
        self.stats["total_claims"] += 1
        
        claim_object   = str(row.claim_object).lower().strip()
        image_paths_str = str(row.image_paths)
        user_claim_str  = str(row.user_claim)
        history_flags   = str(hist.get("history_flags", "none"))
        history_summary = str(hist.get("history_summary", "No prior claim history"))
        past_count      = int(hist.get("past_claim_count", 0))
        rejected        = int(hist.get("rejected_claim", 0))
        last_90         = int(hist.get("last_90_days_claim_count", 0))
        
        image_ids = main.get_image_ids(image_paths_str)
        
        # -- Step 1: Detect prompt injection
        injection = main.detect_injection(user_claim_str)
        if injection:
            self.stats["injections_detected"] += 1
            print(f"  [!] Prompt injection detected in claim text")
            
        # -- Step 2: Match evidence requirements
        issue_kws = ["dent", "scratch", "crack", "broken", "missing",
                     "torn", "crushed", "water", "stain", "label", "contents",
                     "screen", "keyboard", "hinge", "glass"]
        evidence_req = self._ev_matcher.match(claim_object, issue_kws)
        
        # -- Step 3: Select few-shot examples
        few_shots = self._few_shot.select(claim_object, n=3)
        
        # -- Step 4: Build prompt
        prompt_text = main.build_prompt(
            user_claim      = user_claim_str,
            claim_object    = claim_object,
            image_ids       = image_ids,
            history_summary = history_summary,
            history_flags   = history_flags,
            past_claim_count= past_count,
            rejected_claim  = rejected,
            last_90_days    = last_90,
            evidence_requirement = evidence_req,
            few_shot_examples    = few_shots,
            injection_detected   = injection,
        )
        
        # -- Step 5: Gather image paths
        image_paths: list[Path] = []
        for p_str in image_paths_str.split(";"):
            p_str = p_str.strip()
            if not p_str:
                continue
            image_paths.append(CFG.DATASET_DIR / p_str)
            
        # -- Step 6: Call Local VLM
        try:
            raw_text = self._vlm.call(main.SYSTEM_PROMPT, prompt_text, image_paths)
            self.stats["vlm_calls"] += 1
        except Exception as e:
            print(f"  [LOCAL VLM ERROR] Model invocation failed: {e}")
            return main.fallback_output(history_flags, injection, image_ids)
            
        # -- Step 7: Parse & Validate
        try:
            parsed = main.parse_json_response(raw_text)
        except Exception as parse_err:
            print(f"  [PARSE ERROR] Could not parse JSON from VLM output. Raw:\n{raw_text[:200]}")
            return main.fallback_output(history_flags, injection, image_ids)
            
        return main.validate_output(parsed, history_flags, injection, image_ids)


# -----------------------------------------------------------------------------
# MAIN PIPELINE RUNNER
# -----------------------------------------------------------------------------

def run_local_pipeline():
    print("\n" + "="*60)
    print("  Local Multi-Modal Claim Verification Pipeline")
    print("  Running with local Qwen2.5-VL-7B-Instruct")
    print("="*60)
    
    # Initialize VLM Client
    vlm_client = LocalVisionClient()
    processor  = LocalClaimProcessor(vlm_client)
    
    # Run test set
    test_csv  = CFG.DATASET_DIR / "claims.csv"
    output_csv = CFG.OUTPUT_CSV
    
    claims  = pd.read_csv(test_csv)
    history = main.load_user_history(CFG.DATASET_DIR / "user_history.csv")
    total   = len(claims)
    
    print(f"\nProcessing {total} claims locally -> {output_csv.name}...")
    
    progress_file = CFG.BASE_DIR / "progress_local.txt"
    progress_file.write_text(f"Starting LOCAL pipeline run ({time.strftime('%Y-%m-%d %H:%M:%S')})\n", encoding="utf-8")
    
    output_rows = []
    for i, (_, row) in enumerate(claims.iterrows(), 1):
        uid = str(row.user_id)
        obj = str(row.claim_object)
        msg_start = f"[{i:02d}/{total}] user={uid} | object={obj} -> processing..."
        print(msg_start)
        with open(progress_file, "a", encoding="utf-8") as pf:
            pf.write(msg_start + "\n")
            
        hist = history.get(uid, pd.Series({
            "user_id": uid, "past_claim_count": 0, "accept_claim": 0,
            "manual_review_claim": 0, "rejected_claim": 0,
            "last_90_days_claim_count": 0, "history_flags": "none",
            "history_summary": "No prior claim history",
        }))
        
        result = processor.process(row, hist)
        
        output_rows.append({
            "user_id":                      uid,
            "image_paths":                  str(row.image_paths),
            "user_claim":                   str(row.user_claim),
            "claim_object":                 obj,
            "evidence_standard_met":        result.get("evidence_standard_met", "false"),
            "evidence_standard_met_reason": result.get("evidence_standard_met_reason", ""),
            "risk_flags":                   result.get("risk_flags", "none"),
            "issue_type":                   result.get("issue_type", "unknown"),
            "object_part":                  result.get("object_part", "unknown"),
            "claim_status":                 result.get("claim_status", "not_enough_information"),
            "claim_status_justification":   result.get("claim_status_justification", ""),
            "supporting_image_ids":         result.get("supporting_image_ids", "none"),
            "valid_image":                  result.get("valid_image", "false"),
            "severity":                     result.get("severity", "unknown"),
        })
        
        msg_finish = (f"  -> {result.get('claim_status')} | "
                      f"part={result.get('object_part')} | "
                      f"issue={result.get('issue_type')} | "
                      f"severity={result.get('severity')}")
        print(msg_finish)
        with open(progress_file, "a", encoding="utf-8") as pf:
            pf.write(f"[{i:02d}/{total}] user={uid} | object={obj} -> {result.get('claim_status')} | part={result.get('object_part')} | issue={result.get('issue_type')} | severity={result.get('severity')}\n")

    out_df = pd.DataFrame(output_rows, columns=CFG.OUTPUT_COLUMNS)
    out_df.to_csv(output_csv, index=False)
    print(f"\n[OK] Wrote {len(out_df)} rows to {output_csv}")
    
    elapsed = time.time() - processor.stats["start_time"]
    print(f"\n{'='*60}")
    print(f"  LOCAL RUN SUMMARY")
    print(f"{'='*60}")
    print(f"  Total claims processed : {processor.stats['total_claims']}")
    print(f"  VLM model calls        : {processor.stats['vlm_calls']}")
    print(f"  Injections detected    : {processor.stats['injections_detected']}")
    print(f"  Total runtime          : {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Output written to      : {output_csv}")
    
    with open(progress_file, "a", encoding="utf-8") as pf:
        pf.write(f"\n[OK] Wrote {len(out_df)} rows to {output_csv}\nFinished in {elapsed:.1f}s at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")


if __name__ == "__main__":
    run_local_pipeline()
