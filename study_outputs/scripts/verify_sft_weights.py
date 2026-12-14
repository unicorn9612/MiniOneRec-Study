import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "/workspace/hf_cache/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987"
FINAL = "/workspace/checkpoints/day13_pilot/final_checkpoint"

t0 = AutoTokenizer.from_pretrained(BASE)
t1 = AutoTokenizer.from_pretrained(FINAL)

m0 = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.bfloat16
)
m1 = AutoModelForCausalLM.from_pretrained(
    FINAL, torch_dtype=torch.bfloat16
)

w0 = m0.get_input_embeddings().weight.detach()
w1 = m1.get_input_embeddings().weight.detach()

n = len(t0)
end = min(w0.shape[0], w1.shape[0])

print("Original vocab:", len(t0))
print("Final vocab:", len(t1))
print("Original embedding:", w0.shape)
print("Final embedding:", w1.shape)

print("Original embeddings unchanged:",
      torch.equal(w0[:n], w1[:n]))

diff = w1[n:end].float() - w0[n:end].float()

print("Comparable SID rows:", end - n)
print("Changed SID rows:",
      (diff != 0).any(dim=1).sum().item())
print("Mean absolute change:", diff.abs().mean().item())

p0 = dict(m0.model.named_parameters())
p1 = dict(m1.model.named_parameters())

changed = [
    k for k in p0
    if k != "embed_tokens.weight"
    and not torch.equal(p0[k], p1[k])
]

print("Changed non-embedding tensors:", changed)

print("Weight tying:",
      w1.data_ptr() ==
      m1.get_output_embeddings().weight.data_ptr())

print("All embeddings finite:",
      torch.isfinite(w1).all().item())

print("Verification finished.")