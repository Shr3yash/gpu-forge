# nsys profile -o forge_trace python labs/profile.py
import torch
x=torch.randn(1024,1024,device='cuda')
for _ in range(5): y=x@x
torch.cuda.synchronize()
torch.cuda.nvtx.range_push('matmul loop')
for _ in range(20): y=x@x
torch.cuda.synchronize();torch.cuda.nvtx.range_pop()
