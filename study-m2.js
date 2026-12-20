/* Module 2: CUDA C++ Fundamentals */
window.STUDY_LESSONS = window.STUDY_LESSONS || [];
(function () {
  const M = { module: 2, moduleTitle: "CUDA C++ Fundamentals" };
  const add = (lesson) => STUDY_LESSONS.push({ ...M, ...lesson });

  add({
    id: "m2-memory-lifecycle",
    title: "Host and device memory lifecycle",
    minutes: 18,
    html: `
<p class="lede">Host DRAM and device HBM are different address spaces. A pointer from <code>malloc</code> is not a device pointer. The lifecycle is allocate, copy, launch, copy back, free.</p>
<h3>The explicit path</h3>
<pre><code>float *h_a = (float*)malloc(bytes);          // host
float *d_a = nullptr;
cudaMalloc(&amp;d_a, bytes);                     // device HBM
cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
// launch kernel that reads/writes d_a
cudaMemcpy(h_a, d_a, bytes, cudaMemcpyDeviceToHost);
cudaFree(d_a);
free(h_a);</code></pre>
<ol class="annot">
<li><code>cudaMalloc</code> returns a device pointer. Dereferencing it on the host is undefined.</li>
<li><code>cudaMemcpy</code> is synchronous with respect to the host for the default API: it waits until the copy finishes.</li>
<li>Free device memory with <code>cudaFree</code>, not <code>free</code>.</li>
</ol>
<h3>Pinned host memory</h3>
<p><code>cudaMallocHost</code> / <code>cudaHostAlloc</code> page-locks host memory. The DMA engine can then move bytes without an extra driver bounce through a pinned staging buffer. Pinned memory helps asynchronous copies. It is a limited OS resource; do not pin the entire dataset.</p>
<h3>Unified memory</h3>
<p><code>cudaMallocManaged</code> gives one pointer that the driver migrates between host and device on page faults. It is convenient for prototypes. First-touch faults can dominate a timed run. Prefetch with <code>cudaMemPrefetchAsync</code> when you care about performance. Unified memory does not remove the need to think about where the bytes live.</p>
<div class="worked">
<h4>Worked example: who owns the 64 MB buffer</h4>
<p>N = 16,777,216 FP32 values. bytes = 64 MB. Host allocate 64 MB, device allocate 64 MB, H2D copy 64 MB, kernel, D2H copy 64 MB. Peak extra footprint is 128 MB plus allocator overhead. If you leave the result on device for the next kernel, skip the D2H until you actually need to print or checkpoint.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Passing a host pointer to a kernel.</li>
<li>Timing a kernel without subtracting or isolating the memcpy.</li>
<li>Using unified memory, measuring the first iteration, and calling the kernel slow.</li>
</ul>
</div>`,
    quiz: [
      { q: "What does cudaMalloc allocate?", a: "Device memory. The returned pointer is valid on the GPU, not as a host dereference." },
      { q: "Why pin host memory?", a: "Page-locked host pages let the copy engine DMA directly, which is required for reliable overlap of copies with compute." },
      { q: "Does unified memory mean the bytes are in two places for free?", a: "No. Pages migrate. Faults and migrations cost time unless you prefetch and touch memory on the processor that will use it." },
    ],
  });

  add({
    id: "m2-launch",
    title: "Kernel launch configuration",
    minutes: 16,
    html: `
<p class="lede">A kernel is a <code>__global__</code> function. The host launches it with a configuration that names the grid, the block, optional dynamic shared memory, and optional stream.</p>
<pre><code>__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i &lt; n) c[i] = a[i] + b[i];
}

int threads = 256;
int blocks = (n + threads - 1) / threads;
add&lt;&lt;&lt;blocks, threads, /*dynamic shmem*/ 0, /*stream*/ 0&gt;&gt;&gt;(d_a, d_b, d_c, n);</code></pre>
<ol class="annot">
<li><code>&lt;&lt;&lt;grid, block&gt;&gt;&gt;</code> is the short form. Grid and block may be <code>dim3</code> values for 2-D/3-D.</li>
<li>The third launch parameter is dynamic shared memory in bytes, used with <code>extern __shared__</code>.</li>
<li>The fourth is the stream. Stream 0 is the default stream.</li>
</ol>
<h3>Choosing block size</h3>
<p>Multiples of 32 keep warps full. 128, 256, and 512 are common starting points. 256 threads is 8 warps, enough to hide some latency without exhausting the block-slot limit. Autotune or measure; do not treat 256 as a law.</p>
<div class="worked">
<h4>Worked example: n = 1003</h4>
<p>threads = 256. blocks = (1003 + 255) / 256 = 4. Same arithmetic as Module 1. Dynamic shared memory stays 0 because this kernel uses none.</p>
</div>
<p>Launches are asynchronous. The host continues after enqueueing the kernel unless you synchronize. Errors from a bad launch may surface on the next CUDA call.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Launching with <code>blocks = n / threads</code> and dropping the tail.</li>
<li>Passing host pointers in the kernel argument list.</li>
<li>Assuming the kernel has finished when the launch line returns.</li>
</ul>
</div>`,
    quiz: [
      { q: "What does the third launch parameter specify?", a: "Dynamic shared memory in bytes for that launch." },
      { q: "Why must block size be a multiple of 32 in almost every kernel?", a: "Warps are 32 threads. A leftover partial warp still occupies a warp slot and wastes lanes." },
      { q: "Is a kernel launch synchronous?", a: "No. The host enqueues work and continues. Synchronize before reading results or stopping a timer." },
    ],
  });

  add({
    id: "m2-indexing",
    title: "Thread indexing and grid-stride loops",
    minutes: 16,
    html: `
<p class="lede">One thread per element is the teaching pattern. Production kernels often give each thread a loop that walks the array with stride equal to the grid size.</p>
<h3>One thread, one element</h3>
<pre><code>int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i &lt; n) out[i] = in[i];</code></pre>
<p>This needs <code>ceil(n / blockDim)</code> blocks. For huge n the grid is large but legal. For tiny n you still pay a launch.</p>
<h3>Grid-stride loop</h3>
<pre><code>int stride = blockDim.x * gridDim.x;
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i &lt; n; i += stride)
  out[i] = in[i];</code></pre>
<ol class="annot">
<li>The first index is the usual global tid.</li>
<li>Each thread then jumps by the total number of threads in the grid.</li>
<li>You can cap the grid at a multiple of SM count × blocks per SM and still cover any n.</li>
</ol>
<div class="worked">
<h4>Worked example</h4>
<p>n = 1000, block = 256, grid = 2. Total threads = 512. Thread 0 touches i = 0, 512. Thread 1 touches 1, 513. Thread 487 touches 487, 999. Thread 488 touches 488, then 1000 which fails <code>i &lt; n</code>. Every element is owned once. Consecutive threads still touch consecutive addresses, so each inner step remains coalesced.</p>
</div>
<h3>2-D indexing</h3>
<pre><code>int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
if (row &lt; H &amp;&amp; col &lt; W) out[row * W + col] = in[row * W + col];</code></pre>
<p>Row-major storage plus <code>threadIdx.x</code> along columns keeps a warp on a contiguous span of the row.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Grid-stride loops whose stride is only <code>blockDim.x</code>, so every block repeats the same work.</li>
<li>Using <code>row * H + col</code> on a row-major W-wide matrix.</li>
<li>Letting the tail iteration write past n.</li>
</ul>
</div>`,
    quiz: [
      { q: "In a grid-stride loop, what is the stride?", a: "blockDim.x * gridDim.x, the total number of threads in the 1-D grid." },
      { q: "Why can a grid-stride kernel use a smaller grid than ceil(n/block)?", a: "Each thread processes multiple elements, so a grid sized to occupy the GPU can cover a larger n." },
      { q: "For row-major image[row * W + col], which thread index should follow col?", a: "threadIdx.x, so neighboring lanes walk neighboring columns." },
    ],
  });

  add({
    id: "m2-sync",
    title: "Synchronization, shuffles, and ballots",
    minutes: 20,
    html: `
<p class="lede">Threads in a block share memory and need barriers. Threads in a warp can exchange registers without shared memory. These are different tools with different scopes.</p>
<h3><code>__syncthreads()</code></h3>
<p>Block-wide barrier. Every thread in the block must reach it. After the barrier, shared-memory writes from before the barrier are visible to the block. It is not a grid barrier. Divergent barriers deadlock: if some threads in the block skip the call, the others wait forever.</p>
<pre><code>tile[threadIdx.x] = in[i];
__syncthreads();
float left = tile[threadIdx.x];
float right = tile[(threadIdx.x + 1) % blockDim.x];
__syncthreads(); // needed if the next phase rewrites tile</code></pre>
<h3>Warp shuffles</h3>
<p><code>__shfl_down_sync(mask, val, delta)</code> reads <code>val</code> from the lane <code>delta</code> above, without shared memory. A warp reduction is five shuffle-adds: deltas 16, 8, 4, 2, 1. The mask is usually <code>0xffffffff</code> for a full warp.</p>
<pre><code>for (int delta = 16; delta &gt; 0; delta /= 2)
  val += __shfl_down_sync(0xffffffff, val, delta);
// lane 0 holds the warp sum</code></pre>
<h3>Ballots</h3>
<p><code>__ballot_sync(mask, pred)</code> returns a 32-bit integer whose bit k is set if lane k’s predicate is true. Use it to count matches, build compact lists, or early-exit a warp when no lane still has work.</p>
<div class="worked">
<h4>Worked example: warp sum of lanes 0..31 holding value 1</h4>
<p>After delta 16, lane 0 holds 1+1=2 from lane 16. After the remaining deltas, lane 0 holds 32. Lanes 1–31 hold partial sums you must not write as the warp result. Only lane 0 stores.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Calling <code>__syncthreads()</code> inside a divergent branch.</li>
<li>Using the old <code>__shfl_down</code> without a mask on Volta+ code. Use the <code>_sync</code> forms.</li>
<li>Assuming shuffle results are visible to other warps. They are not.</li>
</ul>
</div>`,
    quiz: [
      { q: "What is the scope of __syncthreads?", a: "One thread block." },
      { q: "Why use __shfl_down_sync in a reduction?", a: "It exchanges registers inside a warp without shared memory or a block barrier, which cuts latency and shared-memory traffic." },
      { q: "What does __ballot_sync return?", a: "A 32-bit mask of lanes whose predicate is true, among the lanes named in the participation mask." },
    ],
  });

  add({
    id: "m2-atomics",
    title: "Atomics",
    minutes: 14,
    html: `
<p class="lede">When many threads update the same address, ordinary writes race. An atomic read-modify-write serializes those updates at that address.</p>
<pre><code>__global__ void histogram(const int* in, int* bins, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i &lt; n) atomicAdd(&amp;bins[in[i]], 1);
}</code></pre>
<p><code>atomicAdd</code> on a global address is supported for common integer types and for FP32 on modern GPUs. Shared-memory atomics are cheaper than global atomics because they stay on the SM. Contended atomics to one bin serialize and become the kernel’s ceiling.</p>
<div class="worked">
<h4>Worked example: histogram with a hot bin</h4>
<p>n = 16 million, 256 bins, uniform data: each bin gets ~65k hits, spread across the GPU, often acceptable. If 90% of values fall in bin 0, almost every atomic hits one address. The kernel becomes a queue at that location. Privatization fixes this: each block builds a private histogram in shared memory, then atomically merges 256 block histograms into the global bins.</p>
</div>
<h3>Atomics versus reductions</h3>
<p>A sum of an array should not <code>atomicAdd</code> every element into one global cell. That is the contended-bin pathology. Use a tree reduction, then one atomic or a second kernel to combine block results.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Using atomics as a substitute for a reduction tree.</li>
<li>Assuming floating-point atomics are associative. They are not; run-to-run sums can differ in ulps.</li>
<li>Forgetting that a non-atomic increment is a data race even if “it usually looks right.”</li>
</ul>
</div>`,
    quiz: [
      { q: "When is a global atomicAdd appropriate?", a: "When many threads must update scattered or moderately contended addresses, such as histogram bins, and a privatized reduction is not already in place." },
      { q: "Why privatize a histogram per block?", a: "Most increments hit fast shared-memory atomics; only the final merge contends on global bins." },
      { q: "Why not atomicAdd every array element into one global sum?", a: "Every thread serializes on one address. A tree reduction does logarithmic parallel work instead." },
    ],
  });

  add({
    id: "m2-streams",
    title: "Streams and events",
    minutes: 18,
    html: `
<p class="lede">A stream is an ordered queue of GPU work. Different streams may overlap copies and kernels when the hardware has spare copy engines and the memory is pinned.</p>
<pre><code>cudaStream_t s1, s2;
cudaStreamCreate(&amp;s1);
cudaStreamCreate(&amp;s2);
cudaMemcpyAsync(d_a, h_a, bytes, cudaMemcpyHostToDevice, s1);
kernel&lt;&lt;&lt;grid, block, 0, s1&gt;&gt;&gt;(d_a, d_c);
cudaMemcpyAsync(h_c, d_c, bytes, cudaMemcpyDeviceToHost, s1);

cudaEvent_t start, stop;
cudaEventCreate(&amp;start);
cudaEventCreate(&amp;stop);
cudaEventRecord(start, s1);
kernel&lt;&lt;&lt;grid, block, 0, s1&gt;&gt;&gt;(d_a, d_c);
cudaEventRecord(stop, s1);
cudaEventSynchronize(stop);
float ms = 0;
cudaEventElapsedTime(&amp;ms, start, stop);</code></pre>
<ol class="annot">
<li>Work in <code>s1</code> stays ordered: copy, kernel, copy back.</li>
<li><code>s2</code> can carry the next batch while <code>s1</code> computes, if buffers do not alias.</li>
<li>Events timestamp the GPU timeline. Host timers without a sync measure enqueue time, not kernel time.</li>
</ol>
<div class="worked">
<h4>Worked example: overlap</h4>
<p>H2D copy 2.0 ms, kernel 3.0 ms, D2H 2.0 ms. Serial: 7.0 ms per batch. Two streams with pinned double buffers can approach max(copy, compute) plus imbalance, often near 3–4 ms per batch once the pipeline fills. If host memory is pageable, <code>cudaMemcpyAsync</code> may silently synchronize and the overlap disappears.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Using the default stream, which synchronizes with legacy default-stream work and kills overlap.</li>
<li>Recording events and reading elapsed time before the stop event completes.</li>
<li>Overlapping a copy with a kernel that writes the same buffer.</li>
</ul>
</div>`,
    quiz: [
      { q: "Why is host timing without synchronization misleading?", a: "Launches and async copies return immediately. The host clock stops before the GPU work finishes." },
      { q: "What must be true for copy/compute overlap?", a: "Separate streams, pinned host memory, independent buffers, and hardware copy engines that can run with the SMs." },
      { q: "What does cudaEventElapsedTime measure?", a: "Device-side milliseconds between two recorded events, after both have completed." },
    ],
  });

  add({
    id: "m2-errors",
    title: "Error handling",
    minutes: 12,
    html: `
<p class="lede">CUDA calls return <code>cudaError_t</code>. Kernel launches report launch errors through <code>cudaGetLastError</code>. Asynchronous faults appear at the next synchronizing call.</p>
<pre><code>#define CHECK(x) do { \\
  cudaError_t e = (x); \\
  if (e != cudaSuccess) { \\
    fprintf(stderr, "%s:%d %s\\n", __FILE__, __LINE__, cudaGetErrorString(e)); \\
    exit(1); \\
  } \\
} while (0)

CHECK(cudaMalloc(&amp;d_a, bytes));
kernel&lt;&lt;&lt;blocks, threads&gt;&gt;&gt;(d_a, n);
CHECK(cudaGetLastError());          // launch configuration, illegal address at launch
CHECK(cudaDeviceSynchronize());     // device-side faults from the kernel body</code></pre>
<p>Check every allocation and copy in lab code. A silent <code>cudaMalloc</code> failure produces a null pointer and a later fault that looks unrelated. After a device-side assert or illegal access, the context may be unusable until the process resets the device.</p>
<div class="worked">
<h4>Worked example: the missing sync</h4>
<p>A kernel writes <code>out[i]</code> with no <code>i &lt; n</code> guard. The launch succeeds. <code>cudaGetLastError</code> returns success. The illegal write happens on device. Only <code>cudaDeviceSynchronize</code> or a later memcpy reports <code>illegal memory access</code>. If you never sync, the host may print stale output and exit 0.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Checking errors only at the end of <code>main</code>.</li>
<li>Ignoring <code>cudaGetLastError</code> after a launch with a huge block size.</li>
<li>Continuing to use a context after an illegal access.</li>
</ul>
</div>`,
    quiz: [
      { q: "When do you call cudaGetLastError after a launch?", a: "Immediately after the launch, to catch configuration errors such as too many threads per block." },
      { q: "When do device-side illegal accesses typically surface?", a: "At the next synchronizing call, such as cudaDeviceSynchronize or a synchronous memcpy." },
      { q: "Why check cudaMalloc?", a: "A failed allocation returns an error and leaves a pointer you must not pass to a kernel." },
    ],
  });

  add({
    id: "m2-nsight",
    title: "Reading Nsight Compute and roofline profiles",
    minutes: 18,
    html: `
<p class="lede">Nsight Systems shows the timeline. Nsight Compute shows why one kernel is slow. Use both, in that order.</p>
<h3>Nsight Systems first</h3>
<p><code>nsys profile</code> records CPU API calls, kernel spans, memcpy spans, and NVTX ranges. Look for idle gaps, unexpected syncs, and copies on the critical path. A busy GPU timeline still does not prove the kernel is compute-bound.</p>
<h3>Nsight Compute second</h3>
<p><code>ncu</code> replays a kernel and collects hardware counters. Start with a short list:</p>
<ul>
<li>Duration and achieved occupancy.</li>
<li>DRAM throughput as a percent of peak.</li>
<li>L1/L2 hit rates.</li>
<li>Compute pipe utilization: FMA, Tensor, ALU.</li>
<li>Warp stall reasons: long scoreboard (memory), short scoreboard, barrier, not selected.</li>
<li>Memory chart: sectors per request, which exposes uncoalesced access.</li>
</ul>
<div class="worked">
<h4>Worked example: reading a vector-add report</h4>
<p>Duration 0.42 ms for 64 MB read + 64 MB read + 64 MB write = 192 MB. Achieved bandwidth = 0.192 GB / 0.00042 s ≈ 457 GB/s. On a 1.555 TB/s A100 that is ~29% of peak, so look at coalescing and whether the grid filled the SMs. FMA utilization will be tiny; that is expected at I = 1/12. Do not “optimize math.” Check sectors per request: 4 is healthy for FP32; 16+ means stride or misalignment.</p>
</div>
<h3>Roofline charts in the profiler</h3>
<p>Nsight Compute can plot the kernel on a roofline using measured FLOPs and measured bytes at L1, L2, or DRAM. Confirm the memory level. A kernel that looks compute-bound against DRAM may be L2-bound if the working set hits cache. Counter collection can replay the kernel and change timing; quote duration from a separate non-replay run.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Profiling a cold JIT or first-touch unified-memory iteration.</li>
<li>Collecting every metric on a 2-second kernel and waiting through dozens of replays.</li>
<li>Comparing ncu duration with an unsynchronized host timer.</li>
</ul>
</div>`,
    quiz: [
      { q: "Which tool gives a system timeline of copies and kernels?", a: "Nsight Systems." },
      { q: "Which tool examines per-kernel hardware counters?", a: "Nsight Compute." },
      { q: "DRAM throughput is 75% of peak and Tensor pipes are at 8%. What is the first hypothesis?", a: "The kernel is memory-bound. Inspect coalescing, bytes moved, and fusion before adding math throughput." },
    ],
  });
})();
