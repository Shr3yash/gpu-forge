import torch, triton, triton.language as tl
@triton.jit
def add(a,b,c,n,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    tl.store(c+i,tl.load(a+i,i<n,other=0)+tl.load(b+i,i<n,other=0),i<n)
a=torch.randn(1003,device='cuda'); b=torch.randn_like(a); c=torch.empty_like(a)
add[(triton.cdiv(a.numel(),256),)](a,b,c,a.numel(),256)
torch.testing.assert_close(c,a+b)
print(triton.testing.do_bench(lambda:add[(triton.cdiv(a.numel(),256),)](a,b,c,a.numel(),256)))
