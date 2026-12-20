/* Module 3: Core Parallel Patterns & Kernels */
window.STUDY_LESSONS = window.STUDY_LESSONS || [];
(function (D) {
  const M = { module: 3, moduleTitle: "Core Parallel Patterns & Kernels" };
  const add = (lesson) => STUDY_LESSONS.push({ ...M, ...lesson });

  add({
    id: "m3-vector-add",
    title: "Vector add and the bandwidth-bound baseline",
    minutes: 16,
    html: `
<p class="lede">Vector add is the first kernel because it has almost no reuse. It measures whether you can feed HBM, not whether you can do arithmetic.</p>
<pre><code>__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i &lt; n) c[i] = a[i] + b[i];
}</code></pre>
<ol class="annot">
<li>One thread owns one index. The tail guard keeps the last block in bounds.</li>
<li>Lane k and lane k+1 touch adjacent addresses: coalesced if the arrays are contiguous.</li>
<li>No shared memory, no sync, no atomics. The kernel is a pure streaming map.</li>
</ol>
<div class="worked">
<h4>Performance analysis</h4>
<p>n = 16,777,216 FP32. Bytes = 3 × n × 4 = 192 MB. FLOPs = n = 16.8e6. I = 16.8e6 / 192e6 ≈ 0.087 FLOP/byte.</p>
<p>If the kernel takes 0.15 ms, achieved bandwidth = 0.192 GB / 0.00015 s = 1,280 GB/s. Compare with the device HBM spec. If you see 200 GB/s, the grid is too small, the pointers are misaligned, or you included memcpy in the timer. If you see 1.4 TB/s on a 1.555 TB/s part, stop: this is the baseline other streaming kernels should approach.</p>
</div>
<h3>What this baseline is for</h3>
<p>Any later kernel that streams three arrays and does a handful of FLOPs should land near this bandwidth. Softmax that writes three temporaries will not. Fusion is how you beat vector-add traffic, not by rewriting the add.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Reporting GFLOP/s for vector add. Bandwidth is the honest metric.</li>
<li>Including <code>cudaMalloc</code> in the timed region.</li>
<li>Using n so small that launch overhead dominates the measurement.</li>
</ul>
</div>`,
    quiz: [
      { q: "Why is vector add a bandwidth baseline?", a: "It performs one FLOP per 12 bytes with no reuse, so runtime is almost entirely memory traffic." },
      { q: "n = 1e7 FP32 adds. How many bytes move if A, B, and C miss cache?", a: "3 × 1e7 × 4 = 120 MB." },
      { q: "The kernel achieves 15% of HBM peak. Name two likely causes.", a: "A tiny grid that underfills the GPU, or uncoalesced / misaligned accesses. Launch overhead in the timer is a third." },
    ],
  });

  add({
    id: "m3-reduction",
    title: "Parallel reduction",
    minutes: 22,
    html: `
<p class="lede">A reduction folds an array to one value. The naive tree works; the addressing pattern decides whether warps diverge and whether shared memory conflicts.</p>
<h3>Stage 1: interleaved addressing, divergent</h3>
<pre><code>__shared__ float tile[256];
tile[threadIdx.x] = in[i];
__syncthreads();
for (int s = 1; s &lt; blockDim.x; s *= 2) {
  if (threadIdx.x % (2 * s) == 0)
    tile[threadIdx.x] += tile[threadIdx.x + s];
  __syncthreads();
}</code></pre>
<p>The <code>if</code> diverges every warp: only even, then every fourth, then every eighth lane stays active. Shared-memory traffic also strides.</p>
<h3>Stage 2: sequential addressing</h3>
<pre><code>for (int s = blockDim.x / 2; s &gt; 0; s &gt;&gt;= 1) {
  if (threadIdx.x &lt; s)
    tile[threadIdx.x] += tile[threadIdx.x + s];
  __syncthreads();
}</code></pre>
<ol class="annot">
<li>Active threads are a contiguous prefix, so warps stay convergent until fewer than 32 threads remain.</li>
<li>Each step halves the live set. After s = 32, one warp finishes the block.</li>
<li>Still needs a barrier each step because threads communicate through shared memory.</li>
</ol>
<h3>Stage 3: warp shuffle finish</h3>
<pre><code>float val = tile[threadIdx.x];
// ... sequential addressing down to 32 ...
if (threadIdx.x &lt; 32) {
  val = tile[threadIdx.x];
  for (int d = 16; d &gt; 0; d /= 2)
    val += __shfl_down_sync(0xffffffff, val, d);
}
if (threadIdx.x == 0) partial[blockIdx.x] = val;</code></pre>
<p>The last warp no longer needs shared memory or <code>__syncthreads</code>. A second kernel, or a single atomic per block, combines <code>partial[]</code>.</p>
<div class="worked">
<h4>Performance analysis</h4>
<p>Reduction reads n floats and writes one. Bytes ≈ 4n. FLOPs ≈ n. I ≈ 0.25 FLOP/byte, still memory-bound. The win from sequential addressing and shuffles is lower overhead and fewer stalled warps, which raises achieved bandwidth toward the vector-add baseline. For n = 16M, expect the same order of runtime as a streaming read of 64 MB, not a compute-bound GEMM time.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Leaving the modulo-based divergent loop in production code.</li>
<li>Forgetting a second kernel for non-power-of-two n or multi-block grids.</li>
<li>Letting every thread atomicAdd into one global sum.</li>
</ul>
</div>`,
    quiz: [
      { q: "Why is sequential addressing better than interleaved addressing?", a: "Active threads stay contiguous, warps diverge less, and shared-memory accesses stay compact." },
      { q: "Why finish the last 32 elements with shuffles?", a: "One warp can reduce in registers without block barriers or shared-memory round trips." },
      { q: "Why is a second kernel often used for block sums?", a: "Ordinary blocks have no grid-wide barrier. The first kernel writes one partial per block; the second reduces those partials." },
    ],
  });

  add({
    id: "m3-scan",
    title: "Parallel prefix sum (scan)",
    minutes: 22,
    html: `
<p class="lede">Scan writes the running combine of an array. Inclusive scan of [3, 1, 4, 1] is [3, 4, 8, 9]. Exclusive scan is [0, 3, 4, 8]. Compaction, radix sort, and CSR builds all sit on this primitive.</p>
<h3>Hillis–Steele</h3>
<p>Each step, thread i adds the value from i − offset. Offsets double: 1, 2, 4, …. Depth is log n. Work is O(n log n), more adds than the sequential O(n) scan. It maps cleanly onto a block and is easy to write.</p>
<pre><code>// inclusive Hillis–Steele in shared memory, n = blockDim
for (int offset = 1; offset &lt; n; offset *= 2) {
  float t = tile[tid];
  if (tid &gt;= offset) t += tile[tid - offset];
  __syncthreads();
  tile[tid] = t;
  __syncthreads();
}</code></pre>
<p>The extra barrier is required because every thread reads neighbors and then writes its own slot. Without the second sync, a fast thread can overwrite a value another thread still needs.</p>
<h3>Blelloch</h3>
<p>Blelloch is work-efficient: O(n) adds. An upsweep builds partial sums in a tree; a downsweep pushes exclusive prefixes back down. Depth is still O(log n). The indexing is fussier, and a naive implementation bank-conflicts unless you pad or change the layout.</p>
<div class="worked">
<h4>Worked example: Hillis–Steele on 8 values</h4>
<p>Input: 1 2 3 4 5 6 7 8</p>
<p>offset 1: 1 3 5 7 9 11 13 15</p>
<p>offset 2: 1 3 6 10 14 18 22 26</p>
<p>offset 4: 1 3 6 10 15 21 28 36</p>
<p>That last row is the inclusive scan. Sequential adds would have done 7 additions; Hillis–Steele did 4+4+4 = 12.</p>
</div>
<h3>Device-wide scan</h3>
<p>Scan each block, store the block total, scan the block totals, then add each block’s exclusive prefix to its elements. Three kernels, or one kernel plus a decoupled look-back scan in modern libraries. CUB and Thrust already implement this; write your own to learn the dependencies, then call the library in production.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Using one <code>__syncthreads</code> in Hillis–Steele and racing the read/write of <code>tile</code>.</li>
<li>Confusing inclusive and exclusive outputs in a compaction test.</li>
<li>Expecting scan to be compute-bound. It is another low-intensity memory kernel.</li>
</ul>
</div>`,
    quiz: [
      { q: "Inclusive scan of [3, 1, 4, 1]?", a: "[3, 4, 8, 9]." },
      { q: "Why does Hillis–Steele do O(n log n) work?", a: "Each of log n steps performs up to n adds. Blelloch reduces the add count to O(n)." },
      { q: "Why two barriers per Hillis–Steele step?", a: "Threads read neighbor values, then write their slot. The second barrier prevents a write from racing a still-pending read." },
    ],
  });

  add({
    id: "m3-gemm",
    title: "Matrix multiplication and GEMM",
    minutes: 24,
    html: `
<p class="lede">GEMM is the kernel that pays for tiling. Naive code is HBM-bound. Shared-memory tiles, conflict-free layouts, register tiles, and Tensor Cores are successive answers to the same reuse problem.</p>
${D.tiledGemm()}
<h3>Naive GEMM</h3>
<pre><code>__global__ void gemm_naive(const float* A, const float* B, float* C,
                           int M, int N, int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row &lt; M &amp;&amp; col &lt; N) {
    float sum = 0;
    for (int k = 0; k &lt; K; ++k)
      sum += A[row * K + k] * B[k * N + col];
    C[row * N + col] = sum;
  }
}</code></pre>
<p>Each output reads K elements of A and K of B from HBM. Neighboring threads in a row share A’s row but still reload it. B’s column walk is stride-N and uncoalesced if <code>threadIdx.x</code> follows <code>col</code>... actually consecutive threads have consecutive <code>col</code>, so B[k*N + col] is coalesced along the row of B, while A[row*K + k] is a broadcast of one A element per k. The deeper problem is reuse: A[row, k] is re-read from HBM by every column of C.</p>
<h3>Shared-memory tiling</h3>
<p>Load a T×T tile of A and of B into shared memory, sync, accumulate T products, sync, slide along K. Each A element loaded into the tile is reused by T threads. HBM traffic per C tile drops by about T.</p>
<h3>Bank-conflict avoidance</h3>
<p>If the B tile is stored so a warp reads a column with stride T = 32, pad to 33 columns or swizzle the layout. Measure shared-memory bank conflicts in Nsight Compute; do not assume the tile is free just because it is on chip.</p>
<h3>Register tiling and Tensor Cores</h3>
<p>Give each thread a small C microtile in registers, e.g. 8×8, so the inner loop reuses A and B fragments without returning to shared memory every MAC. Tensor Cores consume fragments of FP16/BF16/TF32/FP8 and accumulate in FP32. You feed them with warp-level matrix fragments, not scalar FMAs. cuBLAS and CUTLASS exist because this stack is long. Write the tiled FP32 kernel once so the memory story is in your hands.</p>
<div class="worked">
<h4>Worked example: traffic</h4>
<p>N = 1024 FP32. Naive traffic order: each of 1024² outputs reads 2×1024 values → about 8 GB of loads, plus 4 MB write. Tiled with T = 32: each C tile of 32×32 loads 2 × 32 × 1024 values along K, and there are 32×32 such tiles. Loads ≈ 32×32 × 2 × 32 × 1024 × 4 B ≈ 256 MB. That is a 32× drop, matching T. Intensity rises into the compute-bound region if the inner loop is tight.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Tiling without <code>__syncthreads</code> between the load and the MAC loop.</li>
<li>Leaving K not divisible by T and reading past the matrix edge.</li>
<li>Quoting Tensor Core peaks for a scalar FP32 kernel.</li>
</ul>
</div>`,
    quiz: [
      { q: "Why tile GEMM?", a: "Each loaded A and B element is reused across a tile of C, which cuts HBM traffic and raises arithmetic intensity." },
      { q: "What does a 32×33 shared B tile fix?", a: "Column walks with stride 32 that would otherwise 32-way bank-conflict." },
      { q: "What do Tensor Cores change?", a: "They raise math throughput for supported matrix fragments and dtypes. They do not remove the need to feed those fragments from shared memory or registers." },
    ],
  });

  add({
    id: "m3-softmax",
    title: "Softmax",
    minutes: 20,
    html: `
<p class="lede">Softmax turns a row of logits into a probability distribution. The GPU problems are numerical range, two or three passes over the row, and HBM traffic.</p>
<div class="formula">softmax(x)_i = exp(x_i) / Σ_j exp(x_j)</div>
<h3>Naive and unsafe</h3>
<p><code>exp(x_i)</code> overflows FP32 near x ≈ 89 and FP16 much earlier. A row of logits from a classifier or attention score can exceed that easily.</p>
<h3>Numerically safe</h3>
<div class="formula">m = max(x);  softmax(x)_i = exp(x_i − m) / Σ_j exp(x_j − m)</div>
<p>Subtracting the max leaves the distribution unchanged and keeps every exponent ≤ 0. The kernel needs a max reduction, a sum reduction, and a write of the normalized values. Three passes over the row if you are careless; two if you fuse max and the later work carefully; one block-resident pass if the row fits in shared memory or registers.</p>
<pre><code>// one block per row, row length ≤ blockDim, FP32 accumulators
float x = (tid &lt; cols) ? in[row * cols + tid] : -INFINITY;
// block reduce max → m
float e = (tid &lt; cols) ? expf(x - m) : 0.f;
// block reduce sum → s
if (tid &lt; cols) out[row * cols + tid] = e / s;</code></pre>
<h3>Online softmax</h3>
<p>Online softmax keeps a running max m and a running sum of exp. When a new tile arrives with max m′, rescale:</p>
<div class="formula">m_new = max(m, m′);  ℓ_new = ℓ · exp(m − m_new) + ℓ_tile · exp(m′ − m_new)</div>
<p>You never need the whole row in memory at once. FlashAttention uses this identity so each score tile can be consumed and discarded.</p>
<div class="worked">
<h4>Worked example</h4>
<p>x = [1000, 1001, 1002]. Naive exp overflows. m = 1002. exp(x − m) = [exp(−2), exp(−1), exp(0)] ≈ [0.1353, 0.3679, 1]. Sum ≈ 1.5032. Softmax ≈ [0.0900, 0.2447, 0.6652].</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Computing softmax in FP16 without FP32 reductions.</li>
<li>Writing three global kernels and three temporaries for max, exp, and divide.</li>
<li>Using <code>expf</code> on unnormalized attention scores of length 8k without subtracting the max.</li>
</ul>
</div>`,
    quiz: [
      { q: "Why subtract the row maximum?", a: "It prevents exp overflow and does not change the normalized distribution." },
      { q: "What extra state does online softmax keep?", a: "A running maximum and a running sum of exponentials, both rescaled when the maximum changes." },
      { q: "Why accumulate softmax reductions in FP32?", a: "FP16/BF16 sums lose small contributions and overflow sooner; the normalized output can still be stored in FP16." },
    ],
  });

  add({
    id: "m3-flashattention",
    title: "FlashAttention",
    minutes: 24,
    html: `
<p class="lede">Naive attention materializes an N×N score matrix in HBM. FlashAttention keeps tiles of Q, K, and V on chip, applies online softmax, and writes only the output.</p>
${D.flashAttention()}
<div class="formula">Attention(Q, K, V) = softmax(Q Kᵀ / √d) V</div>
<h3>Why naive attention is HBM-bound</h3>
<p>For sequence length N and head dim d, QKᵀ writes N² scores. Softmax reads and writes N². The product with V reads N² again. For N = 4096, N² FP16 scores are 32 MB per head. A 32-head layer writes a gigabyte of temporaries that exist only to be reread. Intensity collapses because those bytes do no lasting work.</p>
<h3>SRAM tiling</h3>
<p>Load a Q tile of B_r rows. Stream K and V tiles of B_c rows. For each pair, form a B_r × B_c score tile in SRAM, update running output statistics, discard the score tile. Q stays resident while K/V stream. SRAM capacity M sets how large the tiles can be.</p>
<h3>Online softmax rescaling</h3>
<p>Each Q row keeps m (max) and ℓ (sum of exp). When a new score tile raises the max, previous output accumulators rescale by exp(m_old − m_new). The final O row divides by ℓ. The algebra matches a full-row softmax; the implementation never stores the row of scores.</p>
<h3>IO complexity derivation</h3>
<p>HBM holds Q, K, V, O: Θ(N d) elements. SRAM holds M elements. Each K/V tile is loaded once per Q tile. Number of Q tiles ≈ N d / M if tiles are packed by the Q footprint... the standard result from the FlashAttention paper is</p>
<div class="formula">HBM accesses = Θ(N² d² / M)</div>
<p>Naive attention is Θ(N²) extra traffic for the score matrix alone. When M is large compared with d², FlashAttention’s IO is asymptotically smaller. On real GPUs the practical win is “do not write N²,” which shows up as both capacity and bandwidth.</p>
<div class="worked">
<h4>Worked example: N = 4096, d = 64, FP16, one head</h4>
<p>Naive scores: 4096² × 2 B = 32 MB written, then read for softmax, then read for P V. FlashAttention keeps a Q tile, say 64×64 FP16 = 8 KB, plus K/V tiles of similar size, well inside shared memory. The 32 MB temporary never exists. For 32 heads the avoided temporary is 1 GB per layer per batch item.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Implementing tiled matmul for QKᵀ but still writing the full score matrix.</li>
<li>Forgetting to rescale O when the running max changes.</li>
<li>Using FP16 accumulators for the running softmax statistics.</li>
</ul>
</div>`,
    quiz: [
      { q: "What does tiled attention avoid materializing?", a: "The full N×N attention score / probability matrix in HBM." },
      { q: "Why rescale the running output when the max changes?", a: "Online softmax expresses previous exp sums in the old max’s scale. A new max requires multiplying by exp(m_old − m_new)." },
      { q: "FlashAttention IO scales as what, in terms of N, d, and SRAM size M?", a: "Θ(N² d² / M) HBM accesses." },
    ],
  });
})(StudyDiagrams);
