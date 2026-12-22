"""Independent arithmetic and PyTorch checks. No imported API outputs or generated programs."""
import torch
from statistics import mean
# G11b. Flattening a target view with a one-element gap between rows.
y=torch.arange(4*17).reshape(4,17)[:,1:]
try:
    y.view(-1)
except RuntimeError:
    print("G11b: target shape",list(y.shape),"stride",list(y.stride()),"view(-1) failed as expected")
else: raise AssertionError("Expected a non-contiguous view")
assert y.flatten().numel()==64
print("G11b: flatten() succeeds, 64 labels")
# S02. Estimate the ratio of noise power to signal power using independent moments.
torch.manual_seed(56)
values=[]
for _ in range(30):
    micro=1+(0.5**0.5)*torch.randn((2000,100),dtype=torch.float64)
    mean_power=float(micro.mean(0).square().sum())
    variance=float(micro.var(0).sum())
    values.append(8*variance/(mean_power-variance/2000))
assert all(3.7<x<4.3 for x in values)
print("S02-implementation: mean and range across 30 trials",mean(values),min(values),max(values))
print("G17a: using the rates in each response, 10,000 GPU-hours at 160 and 400 TFLOP/s respectively")
print([10_000*3600*r*10**12 for r in [160,400]])

