import json
import re
from pathlib import Path
from typing import List, Tuple

import fasttext
import numpy as np
from tqdm import tqdm
from transformers import GPT2TokenizerFast

# ────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────
RAW_DIR = Path("data/raw")                # where unzipped files live
PROCESSED_DIR = Path("data/processed")    # output folder
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MIN_DOC_LEN = 128          # characters — discard very short junk
MIN_EN_SCORE = 0.70        # fastText English probability threshold (0.6–0.8 common)

# fastText language ID model (downloads ~126 MB on first run)
FASTTEXT_MODEL = fasttext.load_model("lid.176.bin")   # auto-downloads if missing

TOKENIZER = GPT2TokenizerFast.from_pretrained("gpt2")
VOCAB_SIZE = TOKENIZER.vocab_size  # should be 50257

# ────────────────────────────────────────────────
# Cleaning functions
# ────────────────────────────────────────────────
def basic_clean(text: str) -> str:
    """Minimal cleaning: normalize whitespace, remove control chars, boilerplate patterns."""
    # Replace multiple newlines/spaces with single space
    text = re.sub(r'\n{2,}', '\n', text)
    text = re.sub(r'\s{2,}', ' ', text)
    
    # Remove URLs, emails, very common junk
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    
    # Strip leading/trailing junk
    text = text.strip()
    
    # Remove very short or empty after cleaning
    if len(text) < MIN_DOC_LEN:
        return ""
    
    return text


def is_english(text: str) -> Tuple[bool, float]:
    """Use fastText to detect English with confidence score."""
    if not text.strip():
        return False, 0.0
    
    # fastText expects one line → we take first ~500 chars or whole if short
    sample = text[:1000].replace('\n', ' ')
    
    labels, probs = FASTTEXT_MODEL.predict(sample, k=1)
    lang_label = labels[0]          # e.g. '__label__en'
    score = probs[0]
    
    is_en = lang_label == '__label__en' and score >= MIN_EN_SCORE
    return is_en, score


# ────────────────────────────────────────────────
# Main processing loop
# ────────────────────────────────────────────────
def preprocess_file(input_path: Path, tokenizer) -> List[int]:
    """Process one file → return flat list of all tokens from English docs."""
    all_tokens = []
    
    print(f"Processing {input_path.name} ...")
    
    with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
        # Assume one document per line (common in OpenWebText subsets)
        # If your files are JSONL → adapt accordingly
        for line in tqdm(f, desc=input_path.name, unit="doc"):
            line = line.strip()
            if not line:
                continue
            
            # If JSONL format ({"text": "..."}):
            try:
                doc = json.loads(line)['text']
            except (json.JSONDecodeError, KeyError):
                doc = line  # fallback: treat whole line as text
            
            cleaned = basic_clean(doc)
            if not cleaned:
                continue
            
            is_en, score = is_english(cleaned)
            if not is_en:
                # Optional: log rejected for EDA
                # print(f"Rejected ({score:.3f}): {cleaned[:80]}...")
                continue
            
            # Tokenize
            tokens = tokenizer.encode(cleaned, add_special_tokens=False)
            all_tokens.extend(tokens)
    
    return all_tokens


def main():
    # Find all text files in raw dir (adapt glob if needed: *.txt, *.jsonl, etc.)
    files = list(RAW_DIR.glob("**/*.txt")) + list(RAW_DIR.glob("**/*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No text/JSONL files found in {RAW_DIR}")
    
    print(f"Found {len(files)} files to process.")
    
    all_tokens: List[int] = []
    
    for file_path in files:
        tokens = preprocess_file(file_path, TOKENIZER)
        all_tokens.extend(tokens)
    
    if not all_tokens:
        raise ValueError("No tokens after filtering — check cleaning / language thresholds")
    
    print(f"Total English tokens collected: {len(all_tokens):,}")
    
    # Split ~90/10 train/val (or whatever ratio you want)
    split_idx = int(0.9 * len(all_tokens))
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]
    
    # Save as uint16 binary (GPT-2 vocab fits in uint16)
    def save_bin(tokens_list: List[int], name: str):
        arr = np.array(tokens_list, dtype=np.uint16)
        out_path = PROCESSED_DIR / f"{name}.bin"
        arr.tofile(out_path)
        print(f"Saved {name}: {len(tokens_list):,} tokens → {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)")
    
    save_bin(train_tokens, "train")
    save_bin(val_tokens, "val")
    
    # Optional: save small text sample for manual inspection
    sample_text = TOKENIZER.decode(train_tokens[:2048])
    (PROCESSED_DIR / "sample_decoded.txt").write_text(sample_text)


if __name__ == "__main__":
    main()