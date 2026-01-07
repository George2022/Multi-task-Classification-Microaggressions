# repack_encoder.py
import torch
import json
import shutil
from pathlib import Path
from transformers import AutoConfig

# EDIT these paths as needed
wrapper_ckpt = Path("outputs/multitask/roberta_reweight/checkpoint-11500/pytorch_model.bin")
# optional: tokenizer source (e.g., training final dir)
tokenizer_src = Path("outputs/multitask/roberta_reweight/final")  # update if your tokenizer lives elsewhere
out_encoder_dir = Path("outputs/multitask/roberta_reweight/checkpoint-11500_encoder_for_hf")

if not wrapper_ckpt.exists():
    raise SystemExit(f"Wrapper checkpoint not found: {wrapper_ckpt}")

sd = torch.load(wrapper_ckpt, map_location="cpu")
# Unwrap if saved as {'model_state_dict': ...}
if isinstance(sd, dict) and "model_state_dict" in sd:
    sd = sd["model_state_dict"]

# extract encoder keys (strip 'enc.' prefix)
enc_sd = {k[len("enc."):]: v for k, v in sd.items() if k.startswith("enc.")}

if not enc_sd:
    raise SystemExit("No encoder keys prefixed with 'enc.' found in wrapper checkpoint. Abort.")

# infer embedding sizes
pos_size = None
type_vocab = None
if "embeddings.position_embeddings.weight" in enc_sd:
    pos_size = int(enc_sd["embeddings.position_embeddings.weight"].shape[0])
if "embeddings.token_type_embeddings.weight" in enc_sd:
    type_vocab = int(enc_sd["embeddings.token_type_embeddings.weight"].shape[0])

print("Inferred encoder sizes: max_position_embeddings =", pos_size, "type_vocab_size =", type_vocab)

# Build config starting from a base (use roberta-base as safe default)
cfg = AutoConfig.from_pretrained("roberta-base")
if pos_size is not None:
    cfg.max_position_embeddings = pos_size
if type_vocab is not None:
    # some RoBERTa variants use type_vocab_size=1
    cfg.type_vocab_size = type_vocab

# write out encoder folder
out_encoder_dir.mkdir(parents=True, exist_ok=True)
torch.save(enc_sd, out_encoder_dir / "pytorch_model.bin")
cfg.save_pretrained(out_encoder_dir)

# copy tokenizer files if available (optional)
for fn in ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"]:
    src = tokenizer_src / fn
    if src.exists():
        shutil.copy(src, out_encoder_dir / fn)

print("Wrote encoder-only HF folder to", out_encoder_dir)