/* Module 4: Triton & Modern Kernel Authoring */
window.STUDY_LESSONS = window.STUDY_LESSONS || [];
(function () {
  const M = { module: 4, moduleTitle: "Triton & Modern Kernel Authoring" };
  const add = (lesson) => STUDY_LESSONS.push({ ...M, ...lesson });

  add({
    id: "m4-block-model",
    title: "Block-level programming versus CUDA threads",
    minutes: 16,
    html: `
<p class="lede">CUDA asks you to write one thread. Triton asks you to write one program that owns a tile of the problem. The compiler maps that tile onto warps.</p>
<table class="study-table">
<tr><th></th><th>CUDA C++</th><th>Triton</th></tr>
<tr><td>Author’s unit</td><td>Thread</td><td>Program / tile</td></tr>
<tr><td>Index</td><td><code>threadIdx</code>, <code>blockIdx</code></td><td><code>tl.program_id</code>, <code>tl.arange</code></td></tr>
<tr><td>Shared memory</td><td>Explicit <code>__shared__</code> and barriers</td><td>Mostly compiler-managed; you think in tiles</td></tr>
<tr><td>Launch</td><td><code>&lt;&lt;&lt;grid, block&gt;&gt;&gt;</code></td><td>Grid of programs; <code>num_warps</code> is a compile hint</td></tr>
<tr><td>Best at</td><td>Full control, warp primitives, custom sync</td><td>Blocked loads, fusion, fast iteration</td></tr>
</table>
<pre><code>@triton.jit
def add_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs &lt; n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    tl.store(c_ptr + offs, a + b, mask=mask)</code></pre>
<ol class="annot">
<li>One program owns <code>BLOCK</code> consecutive elements, not one element.</li>
<li><code>tl.arange(0, BLOCK)</code> is a vector of offsets, the Triton analogue of a thread block walking a tile.</li>
<li>You never write <code>threadIdx.x</code>. The compiler chooses the thread mapping.</li>
</ol>
<div class="worked">
<h4>Worked example</h4>
<p>n = 1003, BLOCK = 256. Grid = cdiv(1003, 256) = 4 programs. Program 3 owns offsets 768..1023. The mask kills 768+235 = 1003 onward. Same tail problem as CUDA, expressed as a vector predicate.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Writing Triton as if each program were one CUDA thread.</li>
<li>Picking BLOCK = 1000 because n is 1000. BLOCK should be a power of two for the usual Triton lowering.</li>
<li>Expecting Triton to invent a better algorithm. It still runs the memory pattern you wrote.</li>
</ul>
</div>`,
    quiz: [
      { q: "What does one Triton program typically own?", a: "A tile of elements, not a single scalar thread." },
      { q: "What replaces threadIdx in the vector-add sketch?", a: "tl.program_id selects the tile; tl.arange builds the offsets inside the tile." },
      { q: "Why keep BLOCK a power of two?", a: "Triton’s compiler and masked vector loads are built around power-of-two tile shapes." },
    ],
  });

  add({
    id: "m4-load-store",
    title: "tl.arange, tl.load, tl.store, and masking",
    minutes: 16,
    html: `
<p class="lede">Almost every Triton kernel is: build offsets, load with a mask, compute, store with a mask.</p>
<pre><code>offs_m = pid_m * BM + tl.arange(0, BM)
offs_n = pid_n * BN + tl.arange(0, BN)
a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=(offs_m[:, None] &lt; M) &amp; (offs_k[None, :] &lt; K), other=0.0)
tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
         acc, mask=(offs_m[:, None] &lt; M) &amp; (offs_n[None, :] &lt; N))</code></pre>
<ol class="annot">
<li>Broadcast <code>offs_m[:, None]</code> against <code>offs_n[None, :]</code> to form a 2-D tile of pointers.</li>
<li>Strides make the same kernel work for non-contiguous layouts.</li>
<li><code>other=0.0</code> fills masked-out lanes so later reductions do not ingest garbage.</li>
</ol>
<h3>Masks are correctness, not style</h3>
<p>Without a mask, the tail program reads past the allocation. CUDA would use <code>if (i &lt; n)</code>. Triton uses a vector predicate. Stores must use the same predicate or they clobber neighboring memory.</p>
<div class="worked">
<h4>Worked example: row of length 1000, BLOCK = 256</h4>
<p>Last program offsets 768..1023. Mask is true for 768..999 (232 lanes) and false for 1000..1023 (24 lanes). Load <code>other=0</code>. A sum reduction must still mask, or those 24 zeros are harmless for a sum but deadly for a max if <code>other</code> were 0 and the real data were negative. For max, use <code>other=-float("inf")</code>.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Using <code>other=0</code> in a max reduction over possibly negative values.</li>
<li>Forgetting the store mask.</li>
<li>Building pointers without strides and then failing on a transposed tensor.</li>
</ul>
</div>`,
    quiz: [
      { q: "Why mask tail loads?", a: "To avoid out-of-bounds reads on the last tile." },
      { q: "What other= value should a max reduction use?", a: "Negative infinity, so masked lanes cannot win the max." },
      { q: "Why pass strides into the kernel?", a: "So pointer arithmetic follows the tensor’s real layout, including transposes and slices." },
    ],
  });

  add({
    id: "m4-coalescing",
    title: "Memory coalescing in Triton",
    minutes: 14,
    html: `
<p class="lede">Triton does not repeal coalescing. The compiler emits vector loads for contiguous tiles. You still decide whether the tile walks the contiguous dimension.</p>
<p>If <code>tl.arange</code> follows the unit-stride axis, neighboring elements in the tile sit in neighboring addresses and the lowered warps coalesce. If you build a tile whose fastest axis is a column of a row-major matrix, each program gathers a strided set and HBM sector counts climb, same as CUDA stride-N loads.</p>
<div class="worked">
<h4>Worked example</h4>
<p>Row-major A with shape [M, K], stride_ak = 1, stride_am = K. A tile <code>offs_k = arange(0, BK)</code> along K is contiguous. Loading A[m, k:k+BK] coalesces. Loading a column A[m:m+BM, k] walks stride K and does not. GEMM kernels therefore load A as row tiles and, if B is row-major [K, N], load B as tiles along N.</p>
</div>
<p>Nsight Compute still reports sectors per request for Triton kernels. If the number is high, fix the tile axes or the strides before touching <code>num_warps</code>.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Assuming the compiler will transpose a badly oriented tile for free.</li>
<li>Ignoring <code>.contiguous()</code> on a host tensor that arrived as a transpose view.</li>
<li>Tuning block size on an uncoalesced kernel and concluding Triton is slow.</li>
</ul>
</div>`,
    quiz: [
      { q: "Which axis of a row-major matrix should the contiguous tl.arange follow?", a: "The unit-stride axis, usually the last dimension." },
      { q: "Does Triton automatically make a column-strided load coalesced?", a: "No. You must tile along the contiguous dimension or stage a transpose in SRAM." },
      { q: "A Triton kernel shows many sectors per request. What do you inspect first?", a: "Tile orientation, strides, and whether the input tensor is contiguous." },
    ],
  });

  add({
    id: "m4-autotune",
    title: "Autotuning with @triton.autotune",
    minutes: 14,
    html: `
<p class="lede">Tile sizes, <code>num_warps</code>, and <code>num_stages</code> change register pressure, shared memory, and software pipelining. Autotune measures a set of configs and caches the winner for a key.</p>
<pre><code>@triton.autotune(
    configs=[
        triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4, num_stages=2),
        triton.Config({"BM": 128, "BN": 64, "BK": 32}, num_warps=4, num_stages=3),
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=8, num_stages=3),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def matmul(...):
    ...</code></pre>
<ol class="annot">
<li>Each config is compiled and benchmarked the first time a key appears.</li>
<li><code>key</code> should include the shapes that change the winner. Leave out irrelevant batch counters or you will retune forever.</li>
<li><code>num_stages</code> is software pipelining depth: more stages hide load latency and use more shared memory.</li>
</ol>
<div class="worked">
<h4>Worked example: timing hygiene</h4>
<p>First call for M=N=K=1024 compiles three configs and benches them. That wall time is not the kernel’s steady-state latency. After the cache fills, bench with warmup, CUDA events or <code>triton.testing.do_bench</code>, and a median. Retune when you change GPU architecture; a winner on A100 is not automatically a winner on a laptop SM count.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Including JIT and autotune time in a published speedup.</li>
<li>A key so specific that every request recompiles.</li>
<li>A search space so large that the first call takes minutes.</li>
</ul>
</div>`,
    quiz: [
      { q: "What should be excluded from steady-state timing?", a: "JIT compilation and autotune benchmarking." },
      { q: "What does num_stages control?", a: "Software pipeline depth for overlapping loads with compute, at the cost of more on-chip buffering." },
      { q: "Why put M, N, K in the autotune key?", a: "The best tile often changes with shape. The key tells Triton when a cached winner still applies." },
    ],
  });

  add({
    id: "m4-fused",
    title: "Fused softmax and matmul kernels",
    minutes: 20,
    html: `
<p class="lede">Fusion is Triton’s everyday advantage: keep a row or a tile on chip, finish the math, write once.</p>
<h3>Fused row softmax</h3>
<pre><code>@triton.jit
def softmax_kernel(out_ptr, in_ptr, stride, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs &lt; n_cols
    x = tl.load(in_ptr + row * stride + offs, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * stride + offs, num / den, mask=mask)</code></pre>
<ol class="annot">
<li>One program owns one row. BLOCK is the next power of two ≥ n_cols, or you loop over column tiles for long rows.</li>
<li>Max and sum are tile reductions, the Triton form of the CUDA block reduce.</li>
<li>The row is read once and written once. A three-kernel softmax would read and write several temporaries.</li>
</ol>
<h3>Tiled matmul sketch</h3>
<pre><code>acc = tl.zeros((BM, BN), dtype=tl.float32)
for k in range(0, K, BK):
    a = tl.load(a_ptrs, mask=..., other=0.0)
    b = tl.load(b_ptrs, mask=..., other=0.0)
    acc += tl.dot(a, b)
    a_ptrs += BK * stride_ak
    b_ptrs += BK * stride_bk
tl.store(c_ptrs, acc, mask=...)</code></pre>
<p><code>tl.dot</code> is the tile MMA. Accumulators stay FP32 even when A and B are FP16. Pointers advance along K the same way a CUDA tiled kernel slides its shared-memory tiles.</p>
<div class="worked">
<h4>Performance analysis</h4>
<p>Softmax of 32k rows × 4096 FP16. Unfused: several passes, hundreds of MB of traffic. Fused: read 32k×4096×2 B ≈ 256 MB, write 256 MB. The kernel is still bandwidth-bound; fusion cut the bytes, which is the only lever that matters at this intensity. Matmul of large squares should sit near the compute roof if <code>tl.dot</code> hits Tensor Cores and the tiles coalesce.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Fusing so much that the tile spills and the kernel slows down.</li>
<li>Accumulating <code>tl.dot</code> in FP16.</li>
<li>Using one program per row when n_cols is 128k and BLOCK cannot cover it without a column loop.</li>
</ul>
</div>`,
    quiz: [
      { q: "What HBM traffic does a fused softmax avoid?", a: "Temporary writes and rereads of max, exp, and partial sums. The row is loaded once and stored once." },
      { q: "Why keep matmul accumulators in FP32?", a: "FP16/BF16 accumulation loses precision across the K reduction. Store the result in the output dtype after the loop." },
      { q: "What is a downside of fusion?", a: "Higher register or shared-memory pressure, which can cut occupancy or force spills." },
    ],
  });

  add({
    id: "m4-when",
    title: "When to reach for Triton versus CUDA",
    minutes: 12,
    html: `
<p class="lede">Triton and CUDA are both ways to write kernels. Choose by the control you need and the time you have, then measure against the vendor library.</p>
<table class="study-table">
<tr><th>Situation</th><th>Prefer</th></tr>
<tr><td>Blocked elementwise, softmax, layernorm, simple GEMM fusion</td><td>Triton</td></tr>
<tr><td>Need a working kernel this afternoon, Python stack</td><td>Triton</td></tr>
<tr><td>Warp specialization, custom pipelines, explicit async copies</td><td>CUDA / CUTLASS</td></tr>
<tr><td>Need every architecture knob and a stable ABI</td><td>CUDA C++</td></tr>
<tr><td>Standard GEMM, conv, attention already in cuBLAS / cuDNN / FlashAttention</td><td>The library, until a profile says otherwise</td></tr>
</table>
<p>A good sequence: write the math in PyTorch, profile, fuse the hot memory-bound chain in Triton, drop to CUDA only when Triton cannot express the data movement. Always keep a correctness reference and a library baseline.</p>
<div class="worked">
<h4>Worked example</h4>
<p>A fused bias-GELU after a GEMM is a Triton candidate: low intensity, easy tiles, big traffic win. A production FP8 GEMM with custom epilogue and TMA pipelines is a CUTLASS/CUDA candidate. Calling either “better” without a shape and a profiler report is empty.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Rewriting cuBLAS in Triton for sport and shipping the slower kernel.</li>
<li>Staying in eager PyTorch after a profile shows five memory-bound launches in a row.</li>
<li>Ignoring compile-time cost in a latency-critical first request path.</li>
</ul>
</div>`,
    quiz: [
      { q: "When is Triton the first tool to reach for?", a: "When the kernel is a blocked, fusible memory-bound pattern and you want a short Python authoring loop." },
      { q: "When should you stay with a vendor library?", a: "When cuBLAS, cuDNN, or a maintained attention kernel already hits the roof for your shapes." },
      { q: "What evidence should precede a custom kernel?", a: "A profile showing the library or eager path is the bottleneck, plus a correctness reference." },
    ],
  });
})();
