/* Module 1: GPU Hardware & Execution Model */
window.STUDY_LESSONS = window.STUDY_LESSONS || [];
(function (D) {
  const M = { module: 1, moduleTitle: "GPU Hardware & Execution Model" };
  const add = (lesson) => STUDY_LESSONS.push({ ...M, ...lesson });

  add({
    id: "m1-why-gpus",
    title: "Why GPUs exist",
    minutes: 16,
    html: `
<p class="lede">A CPU spends transistors on latency: large caches, deep speculation, and a few wide cores that finish one thread quickly. A GPU spends transistors on throughput: many simpler lanes that retire a huge number of independent operations per clock.</p>
<h3>Latency versus throughput</h3>
<p>Latency is the time to finish one job. Throughput is jobs finished per second. A 4 GHz CPU core that misses in DRAM may stall for hundreds of cycles waiting on one load. That is acceptable when the program is a single control-heavy thread. It is a poor use of silicon when the program is “do the same arithmetic on 50 million pixels / matrix entries / tokens.”</p>
<p>GPUs hide those stalls instead of eliminating them. While warp A waits on HBM, the SM issues warp B. The machine stays busy if, and only if, there is enough parallel work and enough resident warps.</p>
<h3>CPU and GPU architecture, side by side</h3>
<table class="study-table">
<tr><th></th><th>CPU</th><th>GPU</th></tr>
<tr><td>Design target</td><td>Low latency for mixed, branchy code</td><td>High throughput for data-parallel code</td></tr>
<tr><td>Cores / SMs</td><td>Few complex cores</td><td>Tens to hundreds of SMs, each with many ALUs</td></tr>
<tr><td>Control</td><td>Per-thread program counters, heavy speculation</td><td>SIMT: one instruction stream drives a warp of 32 threads</td></tr>
<tr><td>Caches</td><td>Large private L1/L2 per core</td><td>Smaller per-SM L1, large shared L2, explicit shared memory</td></tr>
<tr><td>Memory</td><td>DDR, hundreds of GB/s on a big socket</td><td>HBM, ~1.5–3.3 TB/s on datacenter parts</td></tr>
<tr><td>When it wins</td><td>Tiny batches, serial decisions, OS work</td><td>Large arrays, GEMM, reductions, convolutions</td></tr>
</table>
<div class="worked">
<h4>Worked example: when the GPU loses</h4>
<p>Suppose a kernel launch plus a host-device sync costs ~5–10 µs, and PCIe transfer of a 4 KB buffer costs a few more microseconds. Adding 1,024 FP32 values is 1,024 FLOPs. Even a laptop GPU can do that arithmetic in well under a microsecond. The launch and transfer dominate, so <code>torch.add</code> on CPU wins. At 16 million elements the arithmetic and HBM traffic dominate, and the GPU wins if the data already lives on device.</p>
<p>Always separate three times: host launch overhead, bytes moved, and device compute. A single wall-clock number hides which one you paid.</p>
</div>
<h3>What “from scratch” means here</h3>
<p>You do not need the CUDA runtime to understand the machine. You need four pictures: (1) many ALUs, (2) warps of 32, (3) a memory hierarchy with HBM at the bottom, (4) a roofline that tells you whether more math or fewer bytes is the lever. The rest of this module builds those pictures.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Calling a GPU “faster” without naming the problem size and whether data is already on device.</li>
<li>Assuming more FLOP/s always helps. Many inference kernels never reach the compute roof.</li>
<li>Comparing CPU and GPU without warmup, synchronization, or a matching dtype.</li>
</ul>
</div>`,
    quiz: [
      { q: "A kernel adds 512 floats and the data starts on the host. Why can the CPU win?", a: "Launch overhead and host-device transfer dominate. The GPU’s arithmetic advantage never appears because the working set is tiny and starts off-device." },
      { q: "What does a GPU do with a warp that is stalled on HBM?", a: "The SM switches to another resident warp that is ready. Latency hiding replaces the CPU strategy of huge caches and speculation." },
      { q: "Throughput-oriented design spends transistors on what, instead of one thread’s latency?", a: "Many ALUs and many in-flight warps, so aggregate operations per second stay high even when individual loads are slow." },
    ],
  });

  add({
    id: "m1-sms",
    title: "Streaming multiprocessors",
    minutes: 14,
    html: `
<p class="lede">The SM is the GPU’s scheduling and execution unit. Host code launches a grid of thread blocks; the hardware maps each block onto one SM for its lifetime. An SM never splits a block across SMs.</p>
<h3>What sits on an SM</h3>
<ul>
<li>Warp schedulers that pick a ready warp each cycle.</li>
<li>FP32 / INT32 ALUs, load-store units, special-function units, and Tensor Cores.</li>
<li>A register file (64K 32-bit registers per SM on recent NVIDIA datacenter GPUs).</li>
<li>Combined L1 / shared memory, configurable in capacity.</li>
<li>A slice of the device-wide L2 and HBM path.</li>
</ul>
<p>A100 has 108 SMs. H100 SXM has 132. Those counts matter because occupancy math is per SM, then multiplied by SM count for device-wide residency.</p>
<div class="worked">
<h4>Worked example: covering the device</h4>
<p>You launch 108 blocks on an A100. If each block is large enough to fill one SM, the grid can occupy the whole chip once. If you launch 8 blocks, at most 8 SMs do useful work and 100 sit idle, unless each block is tiny and the scheduler can... no: a block still occupies one SM, and 8 blocks occupy 8 SMs. Small grids underfill the GPU. That is why a 256-element vector add looks “slow” even after data is on device: you paid launch overhead to wake a fraction of the chip.</p>
</div>
<h3>Blocks are the unit of independence</h3>
<p>Blocks may run in any order. They cannot assume another block has finished unless the host launches a second kernel or you use a grid-wide sync primitive that you should treat as advanced. Shared memory is visible inside one block. Global memory is the usual channel between blocks.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Launching fewer blocks than SMs and then blaming the kernel math.</li>
<li>Assuming two blocks can communicate through shared memory. They cannot.</li>
<li>Reading SM counts from a laptop spec sheet and using them for A100 occupancy homework.</li>
</ul>
</div>`,
    quiz: [
      { q: "Can one thread block run on two SMs at once?", a: "No. A block is resident on a single SM for its lifetime. Parallelism across SMs comes from many blocks." },
      { q: "You launch 16 blocks on an H100 with 132 SMs. What is idle?", a: "Most SMs. At most 16 SMs receive a block. The rest have no work from this grid." },
      { q: "Where does a block’s shared memory live?", a: "On the SM that runs the block. It is not a device-wide scratchpad." },
    ],
  });

  add({
    id: "m1-warps",
    title: "Warps, SIMT, divergence, predication",
    minutes: 18,
    html: `
<p class="lede">NVIDIA GPUs schedule threads in warps of 32. SIMT means the warp shares an instruction stream while each lane keeps its own registers and predicate mask.</p>
${D.warpSimt()}
<h3>What a warp actually is</h3>
<p>Threads 0–31 of a block form warp 0, threads 32–63 form warp 1, and so on. A 256-thread block is exactly 8 warps. The hardware issues an instruction to the warp; each lane executes it on its own registers. Inactive lanes are masked off.</p>
<h3>Divergence</h3>
<p>If lanes in one warp take different branches, the SM serializes the paths. First it runs the taken path with the other lanes disabled, then the other path. A branch that depends on <code>threadIdx.x % 2</code> splits every warp. A branch that depends on <code>blockIdx.x</code> is uniform inside the warp and does not diverge.</p>
<h3>Predication</h3>
<p>Short if-statements often compile to predicated instructions rather than a full branch. The warp still issues the instruction; lanes whose predicate is false skip the write. Predication avoids branch overhead for tiny bodies. It does not recover the lost issue slots when half the lanes are idle, and it does not help when the two sides are long.</p>
<div class="worked">
<h4>Worked example: counting serialized work</h4>
<p>A warp evaluates <code>if (lane &lt; 16) heavyA(); else heavyB();</code>. Both sides cost 40 cycles of math. A convergent warp would pay 40 cycles. This divergent warp pays about 80 cycles of issue, plus reconvergence. Occupancy did not change. Useful ALU utilization halved.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Writing <code>if (threadIdx.x == 0)</code> around a long serial tail and leaving 31 lanes idle.</li>
<li>Assuming Volta+ independent thread scheduling removes divergence cost. It changes reconvergence rules; it does not make two long paths free.</li>
<li>Debugging “slow warp” problems at block scope. Divergence is per warp.</li>
</ul>
</div>`,
    quiz: [
      { q: "How many warps are in a 256-thread block?", a: "8. 256 / 32 = 8." },
      { q: "Does if (blockIdx.x &gt; 0) diverge a warp?", a: "No. Every thread in a block sees the same blockIdx.x, so the warp stays convergent." },
      { q: "What does predication do for a short if?", a: "The warp issues the instruction with a per-lane mask. False lanes skip the side effect. It avoids a full branch, but idle lanes still waste issue bandwidth." },
    ],
  });

  add({
    id: "m1-hierarchy",
    title: "Thread, block, and grid hierarchy",
    minutes: 15,
    html: `
<p class="lede">CUDA exposes three nested index spaces. You write one thread’s program; the launch configuration stamps that program across a grid.</p>
<h3>The three levels</h3>
<ul>
<li><b>Thread</b>: one lane of execution. Sees <code>threadIdx</code>, <code>blockIdx</code>, <code>blockDim</code>, <code>gridDim</code>.</li>
<li><b>Block</b>: up to 1024 threads on current NVIDIA GPUs. Shares shared memory. Can <code>__syncthreads()</code>.</li>
<li><b>Grid</b>: all blocks of one launch. Blocks communicate through global memory or a later kernel.</li>
</ul>
<p>1-D indexing for element <code>i</code> of an array is the identity you will write a hundred times:</p>
<div class="formula">i = blockIdx.x * blockDim.x + threadIdx.x</div>
<div class="worked">
<h4>Worked example: 1000 elements, 256 threads per block</h4>
<p>Blocks needed = ceil(1000 / 256) = 4. Launch <code>&lt;&lt;&lt;4, 256&gt;&gt;&gt;</code>. The grid has 1024 threads. Threads with <code>i &gt;= 1000</code> must return without writing. Those 24 idle threads sit in the last warp of the last block: lanes 8–31 of that warp are masked. That is tail predication, not a correctness problem, as long as the guard exists.</p>
</div>
<h3>2-D and 3-D launches</h3>
<p>Images and matrices use <code>threadIdx.x/y</code> and <code>blockIdx.x/y</code>. Keep the fastest-moving index on <code>x</code> so consecutive threads walk consecutive addresses. A 16×16 block is 256 threads and 8 warps, same occupancy arithmetic as a 1-D 256-thread block.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Forgetting the <code>i &lt; n</code> guard on the tail block.</li>
<li>Using <code>threadIdx.x</code> alone as a global index, which aliases every block onto the same 256 elements.</li>
<li>Launching 1025 threads in a block. The hardware rejects it.</li>
</ul>
</div>`,
    quiz: [
      { q: "Write the 1-D global index.", a: "i = blockIdx.x * blockDim.x + threadIdx.x" },
      { q: "How many blocks of 256 threads cover 1000 elements?", a: "4 blocks, 1024 threads, 24 of which must be guarded off." },
      { q: "Why put the contiguous matrix column on threadIdx.x?", a: "Consecutive x indices become consecutive lanes, which is the starting point for coalesced loads." },
    ],
  });

  add({
    id: "m1-occupancy",
    title: "Occupancy and latency hiding",
    minutes: 18,
    html: `
<p class="lede">Occupancy is resident warps divided by the SM’s maximum resident warps. It is a latency-hiding budget, not a score to maximize.</p>
<h3>What limits residency</h3>
<ul>
<li>Registers per thread × threads per block.</li>
<li>Shared memory per block.</li>
<li>Block size and the SM’s warp / block slot limits.</li>
</ul>
<p>On A100 and H100 an SM can hold 64 warps. The register file holds 65,536 32-bit registers. Shared memory capacity is architecture- and carve-out-dependent (A100 up to 164 KB per SM, H100 up to 228 KB).</p>
<div class="worked">
<h4>Worked example: registers</h4>
<p>Block size 256 threads = 8 warps. The compiler reports 32 registers/thread. Registers per block = 256 × 32 = 8,192. Blocks per SM from registers = floor(65,536 / 8,192) = 8. Warps per SM = 8 × 8 = 64. Occupancy = 64/64 = 100%, if shared memory and block slots also allow 8 blocks.</p>
<p>Now the compiler spills to 64 registers/thread. Registers per block = 16,384. Blocks per SM = 4. Warps = 32. Occupancy = 50%. The kernel may still be fast if each thread has enough independent math to hide latency. It may also stall if every thread immediately waits on HBM.</p>
</div>
<h3>Latency hiding, numerically</h3>
<p>HBM hit latency is hundreds of cycles. An SM issues a handful of warps per cycle. If only 4 warps are resident, a long stall empties the issue pipeline. If 48–64 warps are resident, the scheduler usually finds a ready warp. Past the point where the pipeline stays full, extra occupancy does not raise throughput and can hurt if it was bought by cutting per-thread registers and causing spills.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Chasing 100% occupancy on a compute-heavy kernel that already saturates Tensor Cores at 50%.</li>
<li>Ignoring register spills. A spill turns a register read into a local-memory round trip through L1/HBM.</li>
<li>Using a huge shared-memory tile that drops residency to one block per SM and then missing latency hiding.</li>
</ul>
</div>`,
    quiz: [
      { q: "Define occupancy.", a: "Resident warps on an SM divided by the maximum warps that SM can hold." },
      { q: "256 threads, 32 registers/thread, 65,536 registers/SM. How many such blocks fit from registers alone?", a: "8 blocks, because 256×32=8,192 and 65,536/8,192=8." },
      { q: "Why is higher occupancy not automatically faster?", a: "Once enough warps are resident to hide latency, extra occupancy can reduce registers per thread, cause spills, or shrink tiles that were buying reuse." },
    ],
  });

  add({
    id: "m1-memory",
    title: "Memory hierarchy",
    minutes: 18,
    html: `
<p class="lede">Every GPU performance argument eventually becomes a memory argument. Know who owns each level, how large it is, and what it costs to miss.</p>
${D.memoryHierarchy()}
<h3>Registers</h3>
<p>Private to a thread. Fastest storage on the chip. The compiler assigns them. If live values exceed the budget, values spill to local memory, which is thread-private but backed by the same path as global memory.</p>
<h3>Shared memory</h3>
<p>On-chip, allocated per block, visible to every thread in that block. Use it as a software-managed cache for tiles. It is divided into 32 banks. Bank conflicts are the shared-memory analogue of uncoalesced HBM access; the next lesson treats them with coalescing.</p>
<h3>L1 and L2</h3>
<p>L1 sits with shared memory on the SM and caches global/local accesses. L2 is device-wide: A100 40 MB, H100 50 MB. A working set that misses L2 pays HBM. A working set that hits L2 can look far less memory-bound than a cold HBM roofline predicts.</p>
<h3>HBM global memory</h3>
<p>Device DRAM. Large (40–80 GB on common datacenter cards) and high bandwidth, still hundreds of cycles away. All blocks see it. This is where tensors live.</p>
<div class="worked">
<h4>Worked example: bytes on the chip</h4>
<p>A 128×128 FP32 tile is 128×128×4 = 65,536 bytes = 64 KB. That fits in shared memory on modern SMs. The full 8192×8192 FP32 matrix is 256 MB, which misses L2 and lives in HBM. Tiling exists so each SM works on the 64 KB piece while the 256 MB stays downstairs.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Treating local memory as “on chip” because the CUDA qualifier says local. Spills are DRAM-backed.</li>
<li>Assuming L2 will save a streaming kernel that touches each byte once.</li>
<li>Putting a tile in shared memory and then accessing it with a bank-conflicted pattern that throws away the win.</li>
</ul>
</div>`,
    quiz: [
      { q: "Where can spilled registers reside?", a: "Local memory, which is backed by the same device-memory path as global memory and may hit L1/L2 or HBM." },
      { q: "Who shares a block’s shared memory?", a: "Only threads in that block, on that SM." },
      { q: "A kernel streams 2 GB once. Will the 40 MB L2 turn it into a cache-bound kernel?", a: "No. Each byte is used once, so the working set never rehits. Expect HBM bandwidth to dominate." },
    ],
  });

  add({
    id: "m1-coalescing",
    title: "Coalescing, strided access, bank conflicts",
    minutes: 20,
    html: `
<p class="lede">HBM likes wide, aligned bursts. Shared memory likes one address per bank. Both rules are about a warp’s 32 lanes touching memory together.</p>
${D.coalescing()}
<h3>Coalesced global access</h3>
<p>If lane <code>k</code> reads <code>a[base + k]</code> and <code>a</code> is FP32, the warp wants 128 contiguous bytes. On recent NVIDIA GPUs that is four 32-byte sectors. If the 128-byte segment is aligned, the memory system can satisfy the warp with those four sectors. If lane <code>k</code> reads <code>a[base + 8k]</code>, the addresses scatter and the sector count climbs toward 32. Useful bandwidth collapses even though the kernel still issues 32 loads.</p>
<div class="worked">
<h4>Worked example: sector math</h4>
<p>Aligned contiguous FP32 warp load: 32 × 4 = 128 B useful, 4 sectors × 32 B = 128 B fetched, efficiency 100%.</p>
<p>Stride-8 FP32: addresses span 32 × 8 × 4 = 1024 B of address range, and each 4 B value can sit in its own 32 B sector. Fetched bytes can approach 32 × 32 = 1024 B for 128 B useful, efficiency 12.5%. Measured GB/s will look terrible next to the HBM spec sheet.</p>
</div>
<h3>Shared-memory banks</h3>
<p>Shared memory has 32 banks, typically 4 bytes wide. Successive 32-bit words map to successive banks. If 32 lanes read 32 consecutive floats, each lane hits a different bank and the access completes in one pass. If every lane reads the same address, the hardware broadcasts. If two lanes read different addresses in the same bank, those accesses serialize.</p>
<p>A classic failure is a 32×32 tile stored without padding. A warp walking a column hits addresses 32 floats apart. 32 floats × 4 B = 128 B = exactly 32 banks, so every lane lands in the same bank: a 32-way conflict. Store the tile as 32×33. Column stride becomes 33, banks rotate, and the conflict disappears.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Blaming HBM bandwidth when the real bug is stride-2 or stride-8 indexing.</li>
<li>Padding global matrices instead of shared tiles. Padding belongs in the on-chip layout.</li>
<li>Forgetting that 64-bit accesses change the bank mapping; re-check conflicts when you switch to FP64 or <code>float2</code>.</li>
</ul>
</div>`,
    quiz: [
      { q: "How many 32-byte sectors does an aligned contiguous FP32 warp load touch?", a: "Four. 128 bytes / 32 = 4." },
      { q: "Why pad a 32×32 shared tile to 32×33 for a column read?", a: "A stride of 32 words maps every lane onto the same bank. Stride 33 rotates the bank index and removes the 32-way conflict." },
      { q: "What is a broadcast in shared memory?", a: "Many lanes reading the same address. The bank returns the value once and fans it out; this is not a conflict." },
    ],
  });

  add({
    id: "m1-roofline",
    title: "The Roofline model",
    minutes: 20,
    html: `
<p class="lede">Roofline tells you the ceiling. Arithmetic intensity tells you which ceiling you hit. Optimization without that pair is guesswork.</p>
${D.roofline()}
<h3>Definitions</h3>
<div class="formula">arithmetic intensity I = FLOPs / bytes moved at a stated memory level</div>
<div class="formula">attainable FLOP/s ≤ min(peak FLOP/s, bandwidth × I)</div>
<p>The ridge point is peak FLOP/s divided by bandwidth. Left of the ridge, the kernel is memory-bound: raise intensity or raise achieved bandwidth. Right of the ridge, the kernel is compute-bound: raise math throughput, use Tensor Cores, or cut instruction overhead.</p>
<div class="worked">
<h4>Worked example: FP32 vector add on A100</h4>
<p>Each output does 1 add. The kernel reads two FP32 values and writes one: 12 bytes if nothing hits cache. I = 1/12 ≈ 0.083 FLOP/byte.</p>
<p>Use 19.5 TFLOP/s FP32 and 1.555 TB/s HBM2 on a 40 GB A100. Ridge = 19.5e12 / 1.555e12 ≈ 12.5 FLOP/byte. Vector add sits far left. Memory roof = 1.555e12 × 0.083 ≈ 0.130 TFLOP/s, about 0.7% of peak FP32. Buying a GPU with more Tensor Core FLOP/s will not move this kernel. Fusing a later consumer so the sum never writes back to HBM will.</p>
</div>
<div class="worked">
<h4>Worked example: square GEMM intensity</h4>
<p>Naive C = A B for N×N FP32 reads A and B and writes C: 3 N² values, 12 N² bytes, 2 N³ FLOPs (mul+add). I = 2 N³ / 12 N² = N/6. For N = 1024, I ≈ 171 FLOP/byte, well right of the ridge if the math units can keep up. Naive GEMM still runs slowly because it re-reads A and B from HBM instead of tiles; the algorithmic intensity assumes perfect reuse. Roofline uses the bytes you actually move. Count traffic after tiling, not the textbook minimum, until the kernel achieves that minimum.</p>
</div>
<h3>Memory-bound versus compute-bound in practice</h3>
<p>Nsight Compute reports DRAM throughput, L2 hit rates, and pipe utilization. A kernel at 80% of DRAM peak and 10% of FMA peak is memory-bound even if a back-of-envelope intensity looked high. A kernel at 70% Tensor Core utilization is compute-bound even if it also moves a lot of bytes.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Computing intensity from algorithmic bytes while the kernel writes huge temporaries.</li>
<li>Using FP16 Tensor Core peaks on a roofline drawn for an FP32 CUDA-core kernel.</li>
<li>Declaring victory because occupancy is high. Occupancy is not a roofline axis.</li>
</ul>
</div>`,
    quiz: [
      { q: "FP32 vector add, two reads and one write, no reuse. What is I?", a: "1 FLOP / 12 bytes = 1/12 FLOP/byte." },
      { q: "Peak 20 TFLOP/s, bandwidth 2 TB/s. Where is the ridge?", a: "20e12 / 2e12 = 10 FLOP/byte." },
      { q: "A kernel sits at I = 0.5 FLOP/byte. Which lever matters first?", a: "Bytes: coalescing, fusion, tiling, fewer temporaries. Extra peak FLOP/s will not raise the memory roof." },
    ],
  });
})(StudyDiagrams);
