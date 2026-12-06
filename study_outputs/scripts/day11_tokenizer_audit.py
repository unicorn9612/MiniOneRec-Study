import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-0.5B"

INDEX_PATH = Path(
    "data/Amazon/index/Industrial_and_Scientific.index.json"
)

OUTPUT_DIR = Path("study_outputs/day11")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load the original model and tokenizer
print("Loading model and tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME, local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16,
    local_files_only=True
).to("cuda")

model.eval()

old_vocab = len(tokenizer)
old_vocab_dict = tokenizer.get_vocab()

old_input_shape = list(
    model.get_input_embeddings().weight.shape
)

old_output_shape = list(
    model.get_output_embeddings().weight.shape
)

old_params = sum(p.numel() for p in model.parameters())


# 2. Load SID index
with INDEX_PATH.open("r", encoding="utf-8") as f:
    indices = json.load(f)

# Same extraction logic as TokenExtender.get_new_tokens()
sid_tokens = sorted({
    token
    for item_sid in indices.values()
    for token in item_sid
})

print("Number of items:", len(indices))
print("Unique SID tokens:", len(sid_tokens))


# 3. Extend tokenizer vocabulary
existing_tokens = [
    token for token in sid_tokens
    if token in old_vocab_dict
]

added_count = tokenizer.add_tokens(sid_tokens)
new_vocab = len(tokenizer)

tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

assert new_vocab - old_vocab == added_count

print("Existing SID tokens:", len(existing_tokens))
print("Actual added tokens:", added_count)
print("Old vocabulary:", old_vocab)
print("New vocabulary:", new_vocab)


# 4. Validate individual SID tokens
failed_tokens = []

for token in sid_tokens:
    token_id = tokenizer.convert_tokens_to_ids(token)

    encoded = tokenizer.encode(
        token, add_special_tokens=False
    )

    decoded = tokenizer.decode(
        encoded,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False
    )

    if encoded != [token_id] or decoded != token:
        failed_tokens.append(token)

print("Failed individual tokens:", len(failed_tokens))


# Validate complete item SID sequences
failed_items = []

for item_id, tokens in indices.items():

    sid = "".join(tokens)

    expected_ids = tokenizer.convert_tokens_to_ids(tokens)

    actual_ids = tokenizer.encode(
        sid, add_special_tokens=False
    )

    decoded = tokenizer.decode(
        actual_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False
    )

    if actual_ids != expected_ids or decoded != sid:
        failed_items.append(item_id)

print("Failed complete SIDs:", len(failed_items))


# 5. Resize model embeddings
model.resize_token_embeddings(len(tokenizer))

new_input_shape = list(
    model.get_input_embeddings().weight.shape
)

new_output_shape = list(
    model.get_output_embeddings().weight.shape
)

new_params = sum(p.numel() for p in model.parameters())

sid_ids = tokenizer.convert_tokens_to_ids(sid_tokens)

range_ok = all(
    0 <= token_id < min(
        new_input_shape[0], new_output_shape[0]
    )
    for token_id in sid_ids
)

print("Input embedding before:", old_input_shape)
print("Input embedding after:", new_input_shape)
print("Output embedding before:", old_output_shape)
print("Output embedding after:", new_output_shape)
print("Parameters before:", old_params)
print("Parameters after:", new_params)
print("Parameter difference:", new_params - old_params)
print("SID ID range:", min(sid_ids), max(sid_ids))
print("Token ID range check:", range_ok)


# 6. Save experimental results
with (OUTPUT_DIR / "sid_token_list.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(sid_tokens, f, indent=2, ensure_ascii=False)

audit = f"""# DAY11 Tokenizer Audit

- Base model: {MODEL_NAME}
- Model revision: {getattr(model.config, '_commit_hash', None)}
- Dataset: Industrial and Scientific
- Item count: {len(indices)}
- Unique SID tokens: {len(sid_tokens)}
- Existing SID tokens: {len(existing_tokens)}
- Actual added tokens: {added_count}
- Original vocabulary: {old_vocab}
- Extended vocabulary: {new_vocab}
- BOS ID: {tokenizer.bos_token_id}
- EOS ID: {tokenizer.eos_token_id}
- PAD ID: {tokenizer.pad_token_id}
- Padding side: {tokenizer.padding_side}
- Failed individual tokens: {len(failed_tokens)}
- Failed complete SIDs: {len(failed_items)}
- Failed token examples: {failed_tokens[:10]}
- Failed item examples: {failed_items[:10]}
"""

(OUTPUT_DIR / "tokenizer_audit.md").write_text(
    audit, encoding="utf-8"
)

resize_report = f"""# DAY11 Embedding Resize Check

- Input embedding before: {old_input_shape}
- Input embedding after: {new_input_shape}
- Output embedding before: {old_output_shape}
- Output embedding after: {new_output_shape}
- Original parameters: {old_params}
- Extended parameters: {new_params}
- Parameter difference: {new_params - old_params}
- Actual added tokens: {added_count}
- Embedding row difference: {new_input_shape[0] - old_input_shape[0]}
- Minimum SID ID: {min(sid_ids)}
- Maximum SID ID: {max(sid_ids)}
- Token ID range check: {range_ok}
- Config vocabulary: {model.config.vocab_size}
- GPU: {torch.cuda.get_device_name(0)}
- Model dtype: {next(model.parameters()).dtype}
"""

(OUTPUT_DIR / "embedding_resize_check.md").write_text(
    resize_report, encoding="utf-8"
)

assert not failed_tokens, "Individual token validation failed"
assert not failed_items, "Complete SID validation failed"
assert range_ok, "SID IDs exceed model vocabulary"
assert new_input_shape[0] == new_vocab
assert new_output_shape[0] == new_vocab
assert new_input_shape[1] == old_input_shape[1]

# Save the extended tokenizer for DAY12
tokenizer.save_pretrained(
    "/workspace/checkpoints/day11_extended_tokenizer"
)

print("\nDAY11 validation: PASS")
print("Reports saved to:", OUTPUT_DIR)
print("Extended tokenizer saved successfully.")