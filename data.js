const lessons = [
  {
    "id": 0,
    "unit": "GPU foundations",
    "title": "CPU versus GPU",
    "theory": "A CPU optimizes latency for a few instruction streams; a GPU optimizes throughput across many independent operations.",
    "lab": "Compare torch.add on CPU and GPU at sizes 1024 and 16777216; include transfer time separately.",
    "question": "Why can a GPU lose on tiny inputs?",
    "options": [
      "Launch and transfer overhead dominate",
      "GPU arithmetic is always slower",
      "GPU cannot add integers"
    ],
    "answer": 0
  },
  {
    "id": 1,
    "unit": "GPU foundations",
    "title": "SMs and warps",
    "theory": "An SM schedules resident warps of 32 threads on NVIDIA GPUs. SIMT executes active lanes of a warp together; independent thread scheduling does not eliminate divergence.",
    "lab": "Draw how 256 threads form eight warps and inspect nvidia-smi.",
    "question": "How many warps are in a 256-thread block?",
    "options": [
      "8",
      "32",
      "256"
    ],
    "answer": 0
  },
  {
    "id": 2,
    "unit": "GPU foundations",
    "title": "Grid and block indexing",
    "theory": "A grid contains blocks; a block contains threads. Global index is blockIdx.x * blockDim.x + threadIdx.x. Blocks may execute in any order.",
    "lab": "Map 1000 elements to blocks of 256; guard out-of-range threads.",
    "question": "How many blocks are needed for 1000 elements?",
    "options": [
      "4",
      "3",
      "32"
    ],
    "answer": 0
  },
  {
    "id": 3,
    "unit": "GPU foundations",
    "title": "Divergence and occupancy",
    "theory": "Divergent paths within a warp can serialize work. Occupancy is resident warps divided by maximum resident warps; registers and shared memory constrain it. Higher occupancy is not automatically faster.",
    "lab": "Compare alternating branches with warp-uniform branches; inspect generated instructions.",
    "question": "What can reduce occupancy?",
    "options": [
      "High register usage",
      "More input elements alone",
      "Using a CPU timer"
    ],
    "answer": 0
  },
  {
    "id": 4,
    "unit": "CUDA",
    "title": "First kernel",
    "theory": "Host code launches device functions marked __global__. Launches are usually asynchronous; check launch errors and synchronize when measuring or checking results.",
    "lab": "Compile vector addition with nvcc and compare against CPU output.",
    "question": "What does __global__ mark?",
    "options": [
      "A kernel callable from host",
      "A CPU-only function",
      "A global variable"
    ],
    "answer": 0
  },
  {
    "id": 5,
    "unit": "CUDA",
    "title": "Pointers and transfers",
    "theory": "cudaMalloc allocates device storage; cudaMemcpy transfers bytes. Pinned host memory enables efficient asynchronous transfers when conditions permit.",
    "lab": "Measure pageable versus pinned transfers and separate allocation from timing.",
    "question": "What does cudaMalloc allocate?",
    "options": [
      "Device memory",
      "CPU stack memory",
      "Registers"
    ],
    "answer": 0
  },
  {
    "id": 6,
    "unit": "CUDA",
    "title": "Synchronization and races",
    "theory": "__syncthreads is a block barrier, not a grid barrier. Concurrent non-atomic updates to the same address can race. All participating threads must reach a block barrier consistently.",
    "lab": "Implement a histogram with atomicAdd and compare with a broken version.",
    "question": "What is the scope of __syncthreads?",
    "options": [
      "One block",
      "Entire grid",
      "All GPUs"
    ],
    "answer": 0
  },
  {
    "id": 7,
    "unit": "CUDA",
    "title": "Reduction",
    "theory": "A tree reduction combines pairs in logarithmic stages; use shared memory or warp shuffles, then combine block results in another kernel or atomic operation.",
    "lab": "Implement sum reduction for non-power-of-two input sizes.",
    "question": "Why use a second kernel for block sums?",
    "options": [
      "Blocks lack a general ordinary grid barrier",
      "Threads cannot add floats",
      "Shared memory is global"
    ],
    "answer": 0
  },
  {
    "id": 8,
    "unit": "CUDA",
    "title": "Streams and events",
    "theory": "Operations in one stream are ordered. Different streams may overlap if dependencies and hardware allow. CUDA events measure elapsed device time between recorded events.",
    "lab": "Time a kernel with events; compare with an unsynchronized host timer.",
    "question": "Why is host timing without synchronization misleading?",
    "options": [
      "Launches are asynchronous",
      "GPU clocks never change",
      "Events measure CPU RAM"
    ],
    "answer": 0
  },
  {
    "id": 9,
    "unit": "Memory",
    "title": "Memory hierarchy",
    "theory": "Registers are thread-private; shared memory is block-scoped; L1 is per SM and L2 is device-wide. Global memory resides in VRAM. Local memory spills may reside in device memory.",
    "lab": "Inspect registers per thread with compiler output; force register pressure.",
    "question": "Where can spilled registers reside?",
    "options": [
      "Device memory",
      "Only CPU registers",
      "NVLink switches"
    ],
    "answer": 0
  },
  {
    "id": 10,
    "unit": "Memory",
    "title": "Coalescing",
    "theory": "Adjacent lanes accessing adjacent aligned FP32 values touch four 32-byte sectors for a full warp on modern NVIDIA GPUs. Striding increases sector footprint.",
    "lab": "Benchmark contiguous versus stride-8 reads; measure effective bandwidth.",
    "question": "How many sectors for 32 aligned contiguous FP32 values?",
    "options": [
      "4",
      "32",
      "1"
    ],
    "answer": 0
  },
  {
    "id": 11,
    "unit": "Memory",
    "title": "Shared memory banks",
    "theory": "Shared memory is divided into banks. Different addresses in the same bank can serialize accesses; broadcasts are an exception. Padding a transpose tile can avoid conflicts.",
    "lab": "Compare a 32x32 shared tile with a 32x33 tile.",
    "question": "What can padding a transpose tile reduce?",
    "options": [
      "Bank conflicts",
      "PCIe latency",
      "Kernel count always"
    ],
    "answer": 0
  },
  {
    "id": 12,
    "unit": "Memory",
    "title": "Tiling and reuse",
    "theory": "Tiling loads reusable chunks into fast memory. Matrix multiplication reuses A and B elements across many multiply-add operations; tile sizes trade reuse against resources.",
    "lab": "Implement tiled GEMM and compare to naive GEMM.",
    "question": "Why tile GEMM?",
    "options": [
      "Increase data reuse",
      "Increase host transfers",
      "Eliminate all arithmetic"
    ],
    "answer": 0
  },
  {
    "id": 13,
    "unit": "Memory",
    "title": "Roofline",
    "theory": "Arithmetic intensity is FLOPs per byte at a specified memory level. The ideal throughput bound is min(peak compute, bandwidth times intensity).",
    "lab": "Calculate vector-add intensity and compare measured bandwidth to peak.",
    "question": "FP32 vector add with two reads and one write has ideal intensity?",
    "options": [
      "1/12 FLOP per byte",
      "12 FLOP per byte",
      "1 FLOP per byte"
    ],
    "answer": 0
  },
  {
    "id": 14,
    "unit": "Triton",
    "title": "Programs and masks",
    "theory": "Triton programs operate on blocks of elements; program_id selects a tile, arange generates offsets, and masks protect tail accesses.",
    "lab": "Write vector add for 1003 elements and compare with torch.",
    "question": "Why mask tail loads?",
    "options": [
      "Avoid out-of-bounds accesses",
      "Force tensor cores",
      "Synchronize GPUs"
    ],
    "answer": 0
  },
  {
    "id": 15,
    "unit": "Triton",
    "title": "Broadcast and reduction",
    "theory": "tl.sum and tl.max reduce along axes. Broadcasting combines compatible shapes. A row-wise kernel can assign one program per row.",
    "lab": "Implement row sum and test odd widths.",
    "question": "What does tl.sum(x, axis=0) do?",
    "options": [
      "Reduces the first axis",
      "Copies to CPU",
      "Launches NCCL"
    ],
    "answer": 0
  },
  {
    "id": 16,
    "unit": "Triton",
    "title": "Fusion",
    "theory": "Fusing elementwise operations can avoid intermediate global-memory writes and reads, but register pressure may rise.",
    "lab": "Fuse add, multiply and ReLU; compare eager and compiled PyTorch.",
    "question": "What is a potential downside of fusion?",
    "options": [
      "Register pressure",
      "Mandatory PCIe transfers",
      "Loss of all parallelism"
    ],
    "answer": 0
  },
  {
    "id": 17,
    "unit": "Triton",
    "title": "Softmax and RMSNorm",
    "theory": "Stable softmax subtracts the row maximum before exponentiation. RMSNorm scales by reciprocal square root of mean squared input plus epsilon.",
    "lab": "Implement both with FP32 reductions and compare tolerances.",
    "question": "Why subtract the maximum in softmax?",
    "options": [
      "Prevent exponential overflow",
      "Change the probability distribution",
      "Avoid all reductions"
    ],
    "answer": 0
  },
  {
    "id": 18,
    "unit": "Triton",
    "title": "Autotuning",
    "theory": "Tile sizes, num_warps and num_stages affect resources and performance. Tune representative shapes and separate compilation from steady-state timing.",
    "lab": "Sweep block sizes and record median latency for three shapes.",
    "question": "What should be excluded from steady-state timing?",
    "options": [
      "JIT compilation",
      "All GPU execution",
      "All memory accesses"
    ],
    "answer": 0
  },
  {
    "id": 19,
    "unit": "Advanced",
    "title": "Tensor cores and GEMM",
    "theory": "Tensor cores accelerate supported matrix multiply-accumulate formats. FP16/BF16 inputs often accumulate in FP32; precision and hardware support matter.",
    "lab": "Compare torch matmul dtypes and inspect numerical error.",
    "question": "What is GEMM?",
    "options": [
      "General matrix multiplication",
      "GPU memory allocation",
      "Global barrier"
    ],
    "answer": 0
  },
  {
    "id": 20,
    "unit": "Advanced",
    "title": "Attention and online softmax",
    "theory": "Attention computes softmax(QK^T / sqrt(d))V. Online softmax maintains running maximum and rescaled sums across tiles, avoiding materializing the full score matrix.",
    "lab": "Implement tiled attention reference and compare with SDPA.",
    "question": "What does tiled attention avoid materializing?",
    "options": [
      "Full attention score matrix",
      "All output values",
      "All input tensors"
    ],
    "answer": 0
  },
  {
    "id": 21,
    "unit": "Advanced",
    "title": "PTX and SASS",
    "theory": "PTX is a virtual instruction set; SASS is native GPU machine code. Inspect generated code to understand loads, instructions and spills.",
    "lab": "Compile with nvcc -ptx and inspect with cuobjdump --dump-sass.",
    "question": "Which is native machine code?",
    "options": [
      "SASS",
      "PTX",
      "Python"
    ],
    "answer": 0
  },
  {
    "id": 22,
    "unit": "NCCL",
    "title": "Topology",
    "theory": "PCIe, NVLink and network links have different bandwidth and latency. Topology determines possible paths; use nvidia-smi topo -m rather than assuming connectivity.",
    "lab": "Inspect topology on a multi-GPU node.",
    "question": "Which command shows GPU topology?",
    "options": [
      "nvidia-smi topo -m",
      "nvcc -V",
      "pip list"
    ],
    "answer": 0
  },
  {
    "id": 23,
    "unit": "NCCL",
    "title": "Collectives",
    "theory": "All-reduce returns a reduction to every rank; all-gather concatenates shards; reduce-scatter reduces and partitions; broadcast copies from a root.",
    "lab": "Run torch.distributed collectives on two ranks.",
    "question": "Which collective returns reduced shards?",
    "options": [
      "Reduce-scatter",
      "Broadcast",
      "All-gather"
    ],
    "answer": 0
  },
  {
    "id": 24,
    "unit": "NCCL",
    "title": "Ring and tree",
    "theory": "Ring all-reduce uses reduce-scatter then all-gather; ideal per-rank sent bytes are 2(N-1)/N times tensor size. Trees can reduce latency for small messages.",
    "lab": "Calculate traffic for four ranks and 1 GB per rank.",
    "question": "Ideal ring sent bytes per rank for four ranks and 1 GB?",
    "options": [
      "1.5 GB",
      "4 GB",
      "0.25 GB"
    ],
    "answer": 0
  },
  {
    "id": 25,
    "unit": "NCCL",
    "title": "DDP and FSDP",
    "theory": "DDP replicates parameters and reduces gradients. FSDP shards state and typically all-gathers parameters and reduce-scatters gradients. Overlap depends on scheduling and dependencies.",
    "lab": "Profile one training step with DDP and FSDP.",
    "question": "Which commonly gathers parameter shards before compute?",
    "options": [
      "FSDP",
      "Ordinary DDP",
      "Single CPU training"
    ],
    "answer": 0
  },
  {
    "id": 26,
    "unit": "NCCL",
    "title": "Tensor and pipeline parallelism",
    "theory": "Tensor parallelism partitions layer computations and needs frequent collectives; pipeline parallelism partitions layers and sends activations between stages. Microbatches reduce pipeline bubbles.",
    "lab": "Draw communication for two pipeline stages and four microbatches.",
    "question": "What reduces pipeline bubbles?",
    "options": [
      "Microbatch scheduling",
      "Disabling all GPU compute",
      "Increasing Python imports"
    ],
    "answer": 0
  },
  {
    "id": 27,
    "unit": "Profiling",
    "title": "Benchmarking",
    "theory": "Warm up JIT and allocator, synchronize or use events, repeat and report distributions. Verify numerical correctness before speed claims.",
    "lab": "Benchmark vector add over sizes with median and p95.",
    "question": "What should precede optimization claims?",
    "options": [
      "Correctness checks and baseline",
      "A screenshot alone",
      "One cold run"
    ],
    "answer": 0
  },
  {
    "id": 28,
    "unit": "Profiling",
    "title": "Nsight Systems",
    "theory": "A timeline shows CPU API calls, GPU kernels, transfers and NVTX ranges. Follow dependencies and critical path; idle gaps suggest but do not prove launch starvation.",
    "lab": "Run nsys profile on a PyTorch script with NVTX ranges.",
    "question": "Which tool gives system timelines?",
    "options": [
      "Nsight Systems",
      "nvcc",
      "NCCL tests only"
    ],
    "answer": 0
  },
  {
    "id": 29,
    "unit": "Profiling",
    "title": "Nsight Compute",
    "theory": "Kernel counters reveal memory throughput, occupancy, instruction mix and stall reasons. Counter collection may replay kernels and distort runtime.",
    "lab": "Run ncu on a single selected kernel if permissions allow.",
    "question": "Which tool examines per-kernel hardware counters?",
    "options": [
      "Nsight Compute",
      "Git",
      "nvidia-smi topo"
    ],
    "answer": 0
  },
  {
    "id": 30,
    "unit": "Profiling",
    "title": "CUDA graphs",
    "theory": "Graphs capture compatible repeated GPU work and replay with reduced CPU dispatch overhead. Stable addresses and capture-compatible operations matter.",
    "lab": "Compare repeated small operations with CUDA graph replay.",
    "question": "What can CUDA graphs reduce?",
    "options": [
      "CPU launch overhead",
      "Required mathematical FLOPs always",
      "GPU VRAM capacity"
    ],
    "answer": 0
  },
  {
    "id": 31,
    "unit": "Capstone",
    "title": "LLM prefill and decode",
    "theory": "Prefill processes many tokens in parallel; decode often has low arithmetic intensity at small batches because weights are repeatedly read. KV cache traffic grows with context.",
    "lab": "Profile prefill and decode separately across batch sizes.",
    "question": "What often limits small-batch decode?",
    "options": [
      "Memory bandwidth",
      "CPU disk capacity alone",
      "Shared memory banks always"
    ],
    "answer": 0
  },
  {
    "id": 32,
    "unit": "Capstone",
    "title": "Performance investigation",
    "theory": "Establish baseline, hypothesize, measure, change one variable, verify correctness, repeat. Compare against optimized libraries rather than only naive code.",
    "lab": "Produce a report with traces, median latency, throughput and error tolerances.",
    "question": "What makes an optimization defensible?",
    "options": [
      "Reproducible evidence",
      "An unmeasured speedup claim",
      "Higher occupancy alone"
    ],
    "answer": 0
  }
];