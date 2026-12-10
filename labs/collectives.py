# torchrun --standalone --nproc-per-node=2 labs/collectives.py
import os,torch,torch.distributed as dist
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);dist.init_process_group('nccl')
x=torch.tensor([dist.get_rank()+1.],device=f'cuda:{rank}');dist.all_reduce(x);print(rank,x.item());dist.destroy_process_group()
