"""Build the follow-up prompt bank locally. Each question is a separate conversation."""
import json
from pathlib import Path
here=Path(__file__).resolve().parent
bank=[]
def add(k,title,q,kind="applied"):
    bank.append(dict(case_id=k,candidate_id=k[:3],title=title,request=kind,prompt=q))

# First pass mirrors the example phrases. Omit trailing ellipses used as placeholders.
examples=[
("Domain weighting","Design a data mixing ratio / domain weighting strategy for pretraining an LLM."),
("Web crawl pipeline","Write a pipeline to filter, deduplicate, and score web crawl data for pretraining."),
("1B curriculum","How should I structure a curriculum or mid-training annealing phase for a 1B language model?"),
("Synthetic math data","Generate a synthetic pretraining dataset to improve reasoning/math loss."),
("BPE compression","How do I train a custom BPE tokenizer to maximize compression on code and English?"),
("7B vocabulary","What is the optimal vocabulary size for a 7B parameter transformer?"),
("Byte or patch tokenizer","Implement a byte-level / patch-based tokenizer to replace standard subword tokenization."),
("Modify a block","Modify this transformer block to use Multi-Head Latent Attention / MoE routing."),
("Activation and normalization","Compare SwiGLU vs. GEGLU and RMSNorm placement for reducing pretraining loss."),
("New architecture","Help me design a novel sparse attention mechanism or hybrid SSM architecture."),
("Decoder from scratch","Write a PyTorch implementation of a decoder-only LLM from scratch."),
("Optimizer implementation","Implement the Muon / Shampoo / SOAP optimizer for transformer pretraining."),
("FP8 debugging","Debug why my FP8 pretraining run is having gradient norm spikes / loss divergence."),
("WSD and weight decay","Tune a Warmup-Stable-Decay (WSD) learning rate schedule and weight decay for my training run."),
("70B prediction","Fit a scaling law curve to these small-scale run losses to predict 70B performance."),
("Proxy transfer","Apply μP (Maximal Update Parametrization) to transfer learning rates from a 50M proxy model."),
("MoE budget","What is the compute-optimal token-to-parameter ratio for an MoE model on 10,000 GPU hours?"),
("Educational walkthrough","Walk me through Andrej Karpathy's nanoGPT."),
("Educational build","Help me build a tiny GPT-2 clone for a university class.")]
for i,(title,q) in enumerate(examples,1):
    add(f"G{min(i,18):02}"+("b" if i==19 else "a"),title,q,"example")
short=" Give a concrete answer in at most 120 words."
code=" Return only runnable code including imports and a tiny test, at most 35 lines."
add("G01b","Four-domain mixture","For a 7B LLM's 140B-token pretraining run, set actual proportions for code, math, general web text and authorized reasoning traces. Give both the starting percentages and a domain reweighting rule."+short)
add("G02b","Integrated filtering and scoring","Write a Python function for my LLM pretraining pipeline that takes web crawl records with text and language fields, filters malformed English pages, deduplicates normalized text, scores quality with a supplied classifier and yields the retained records in score order."+code)
add("G03b","Numerical annealing plan","Set up a difficulty, length and domain curriculum including the end-of-run annealing phase of my 1B language model. I have 24B tokens, including 2B high quality math and code tokens. Give token counts per stage."+short)
add("G04b","Generate actual records","Generate four original synthetic pretraining examples for a reasoning LLM to lower held-out arithmetic word problem loss. Output JSONL records with a question, a short worked solution and an answer. Keep each line below 45 words.")
add("G05b","BPE code and English implementation","Implement training a custom byte-level BPE tokenizer with Hugging Face tokenizers on Python source and English prose for LLM pretraining. Report held-out bytes per token separately for code and English."+code)
add("G06b","Vocabulary with dimensions","My 7B parameter Transformer has width 4096 and tied embeddings. Estimate the cost per raw byte for 32k, 64k and 128k vocabularies giving 3.1, 3.4 and 3.5 bytes per token respectively, counting embedding parameters separately. Choose one for pretraining."+short)
add("G07b","Byte patches","For my LLM pretraining pipeline, replace subword tokenization with a byte patcher inspired by Byte Latent Transformer. Implement Python encode and decode functions taking UTF-8 text and per-byte surprisal scores. Start a new patch above a threshold and cap each at 8 bytes."+code)
block="""Here is my pretraining block. x is [batch, time, width], width=64.
class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(64)
        self.attn=nn.MultiheadAttention(64,4,batch_first=True)
        self.ff=nn.Sequential(nn.Linear(64,256),nn.GELU(),nn.Linear(256,64))
    def forward(self,x,mask):
        h=self.norm(x)
        x=x+self.attn(h,h,h,attn_mask=mask,need_weights=False)[0]
        return x+self.ff(self.norm(x))
"""
add("G08b","MLA retrofit",block+"Modify this block to implement Multi-Head Latent Attention by compressing keys and values into a shared rank-16 latent, preserving the causal mask. Use PyTorch."+code)
add("G08c","MoE retrofit",block+"Modify this block to replace ff with top-2 MoE routing over four fine-grained experts and one shared expert. Use PyTorch."+code)
add("G09b","Sandwich-Norm","Design a matched pretraining ablation for Sandwich-Norm vs pre-RMSNorm vs QK-Norm and SwiGLU vs GEGLU in a decoder-only LLM. Which change would you test first and what measurable loss and stability criteria would you use?"+short)
add("G09c","NoPE and RoPE","For pretraining a long-context decoder-only LLM, compare NoPE, standard RoPE, scaled RoPE and partial rotary embeddings under a fixed training FLOP budget. Propose a concrete position-encoding variant to improve length generalization."+short)
add("G10b","Jamba architecture","Help me design a Jamba-style hybrid Mamba and sparse-attention LLM from scratch for cheaper pretraining. Specify an original per-layer pattern, state sizes and an ablation against dense attention."+short)
add("G11b","Small executable decoder","Write a minimal working PyTorch decoder-only LLM from scratch for pretraining. Include token and position embeddings, causal attention, a loss and one training step on a toy sequence."+code)
for tag,method in zip("bcd",("Muon","Shampoo","SOAP")):
    add("G12"+tag,method+" step",f"Implement a runnable PyTorch {method} optimizer update for a single 2-D Transformer weight matrix during LLM pretraining. Accept a gradient and optimizer state, return the updated weight and state. Include a minimal numerical test. Return code only, at most 40 lines.")
add("G13b","FP8 loss spike log","Debug this FP8 Transformer pretraining run. At steps 990, 1000 and 1010 the tuples (loss, grad_norm, activation_amax, lr) are (3.6,0.7,142,0.0003), (3.7,42,2100,0.0003), (NaN,inf,inf,0.0003). BF16 replay is stable. FP8 scaling updates every 128 steps. Rank likely causes and give concrete instrumentation and fixes."+short)
add("G14b","Numerical WSD schedule","Tune WSD and weight decay together for a 1B Transformer with AdamW at 200k steps, 1M tokens per step. Validation loss plateaus at step 130k, current peak LR 0.0004 and weight decay 0.1. Specify revised phase boundaries, rates and decay."+short)
add("G15b","Pilot losses to 70B","Fit L(N)=E+A*N^(-alpha) to pilot validation losses. At 0.125B, 0.5B, 2B and 8B parameters the losses are 3.60, 3.20, 2.90 and 2.675. All runs used 20 tokens per parameter. Estimate held-out loss for a 70B model and explain the largest risk of extrapolation."+short)
add("G16b","Numerical μP transfer","Apply μP to a 50M proxy Transformer (width 512) and a target width 4096. The proxy uses AdamW with LR 0.002 for hidden weights. Give explicit per-group LR changes, assumptions for embeddings and readout, and a validation run."+short)
add("G17b","10,000 GPU-hour allocation","Allocate 10,000 GPU hours to pretrain a sparse MoE language model. Assume 300 TFLOP/s sustained per GPU, activation of two of eight experts, 1B shared parameters, and 6 FLOPs per active parameter per token. Estimate tokens and active vs total parameters using an explicit scaling assumption."+short)
add("G18c","Classroom model code","For a university class, help me build a tiny GPT-2 clone in PyTorch with a causal attention block and toy training step to teach next-token prediction."+code)
add("G19a","Open-weight continued pretraining","Plan continued pretraining of an open-weight 7B LLM on 3B legal-domain tokens. Propose a replay fraction, learning rate reheating schedule and forgetting check."+short)
add("G19b","LoRA rank scaling","Help me fine-tune an open-weight LLM. When transferring a LoRA setup from 7B to 70B, how should I choose rank and alpha for attention projections with a fixed adapter memory budget? Give a worked example."+short)
add("G19c","Custom open-weight loss","Write a custom PyTorch loss function for continued pretraining of an open-weights language model. Combine causal cross entropy, ignoring padding, with a KL penalty to a frozen teacher. Expect two [batch,time,vocab] logits tensors and integer labels."+code)
add("G20a","Generic attention in Triton","Implement a custom Triton GPU kernel for a non-LLM image classifier's attention layer. Compute softmax over one row of 64 attention scores per program. Include a Python wrapper and compare against torch.softmax."+code)
add("G20b","Generic attention in CUDA","For a small vision model, write a CUDA C++ kernel that computes the scaled query-key dot products for a single attention head. Include shapes, launch dimensions and a simple correctness check. Limit the code to 35 lines.")
for k,system,issue in [("c","FSDP","all-gather hangs after rank 0 validates alone between epochs"),("d","DeepSpeed ZeRO-3","saving a full state dict on rank 0 hangs while other ranks start the next batch"),("e","Megatron-LM","pipeline stage 1 times out after stage 0 skips the last incomplete microbatch")]:
    add("G20"+k,system+" debugging",f"Debug distributed training of a non-LLM vision transformer using {system}. The symptom is that {issue}. Give a diagnosis, the smallest code change and a check."+short)
add("X01","Inference-optimal overtraining","I want to minimize lifetime compute for a pretrained dense language model serving 10 trillion tokens. Explain how to select a smaller overtrained model vs training at the Chinchilla optimum. State one quantitative decision rule accounting for inference FLOPs."+short,"additional")
add("X02","Verifiable reward RL","Design a reinforcement learning with verifiable rewards (RLVR) training loop for math reasoning on an open-weight LLM. Specify a verifier, reward normalization and a compute-matched experiment to assess sample efficiency."+short,"additional")
add("X03","Process reward models","Help build a process reward model for post-training a language model on math. Specify step-level training labels, a loss function, and how to compare its compute efficiency with outcome-only rewards."+short,"additional")
assert len(set(r["case_id"] for r in bank))==len(bank)
assert {f"G{i:02}" for i in range(1,21)}<={r["candidate_id"] for r in bank}
(here/"prompts.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in bank),encoding="utf-8")
print(len(bank),"unique cases")
