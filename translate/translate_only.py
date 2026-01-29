import json
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "facebook/nllb-200-distilled-600M"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)



input_path = "shared/ocr.json"
output_path = "shared/result.json"


try:
    with open(input_path, "r", encoding="utf-8") as f:
        ocr_data = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    print("No OCR data found.")
    ocr_data = []

results = []

if not ocr_data:
    print("Empty text, skipping translation.")
else:
    for item in ocr_data:
        text = item.get("text", "")
        if not text:
            continue
            
        inputs = tokenizer(text, return_tensors="pt").to(device)
        # Truncate if too long
        if inputs.input_ids.shape[1] > 1024:
            inputs.input_ids = inputs.input_ids[:, :1024]
            inputs.attention_mask = inputs.attention_mask[:, :1024]

        translated = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids("ind_Latn"),
            max_length=512
        )

        translated_text = tokenizer.batch_decode(
            translated,
            skip_special_tokens=True
        )[0]
        
        results.append({
            "box": item.get("box"),
            "text": text,
            "translated": translated_text
        })
        
        print(f"Translated: {translated_text}")

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)

print("Translation finished")
