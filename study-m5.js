/* Module 5: LLM Inference & Multi-GPU Systems */
window.STUDY_LESSONS = window.STUDY_LESSONS || [];
(function (D) {
  const M = { module: 5, moduleTitle: "LLM Inference & Multi-GPU Systems" };
  const add = (lesson) => STUDY_LESSONS.push({ ...M, ...lesson });

  add({
    id: "m5-prefill-decode",
    title: "Prefill versus decode",
    minutes: 16,
    html: `
<p class="lede">The same transformer block is compute-bound in prefill and often bandwidth-bound in decode. The difference is how many tokens share a weight read.</p>
${D.roofline()}
<h3>Prefill</h3>
<p>The prompt arrives as N tokens. Q, K, V projections and the MLP are GEMMs with a large token dimension. Weights are reused across N tokens. Arithmetic intensity rises with N. Large prefills sit near the compute roof, which is why Tensor Core utilization matters here.</p>
<h3>Decode</h3>
<p>Each step produces one new token per sequence. The GEMM collapses toward GEMV: weights are read to multiply a skinny activation. Intensity falls. Small-batch decode is usually HBM-bound. Batching decode across requests reuses weights and moves the step back toward the ridge.</p>
<div class="worked">
<h4>Worked example: one FP16 linear, hidden 4096</h4>
<p>Weight matrix 4096×4096 FP16 = 32 MB. Prefill N = 2048: FLOPs ≈ 2 × 2048 × 4096 × 4096 ≈ 6.87e10. Bytes ≈ weights 32 MB + activations. Intensity is high; compute roof matters.</p>
<p>Decode batch 1: FLOPs ≈ 2 × 1 × 4096 × 4096 ≈ 3.36e7. Bytes ≈ 32 MB weights + tiny activations. I ≈ 3.36e7 / 3.2e7 ≈ 1.05 FLOP/byte. On an H100 SXM, 3.35 TB/s × 1.05 ≈ 3.5 TFLOP/s, far below FP16 Tensor Core peak. The step waits on weight traffic.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Quoting prefill TFLOP/s as if decode would achieve the same.</li>
<li>Optimizing decode math while the profiler shows HBM weight reads.</li>
<li>Ignoring KV-cache traffic, which grows with context and adds a second bandwidth term.</li>
</ul>
</div>`,
    quiz: [
      { q: "Why is large-batch prefill often compute-bound?", a: "Many tokens reuse the same weights, so FLOPs grow faster than weight bytes." },
      { q: "What often limits small-batch decode?", a: "Memory bandwidth: each step rereads weights and the KV cache for little arithmetic." },
      { q: "How does batching help decode?", a: "One weight read serves many sequences, raising arithmetic intensity." },
    ],
  });

  add({
    id: "m5-kv-cache",
    title: "KV cache math and PagedAttention",
    minutes: 18,
    html: `
<p class="lede">Decode does not recompute keys and values for old tokens. It stores them. That cache is often the memory limit on concurrent sequences.</p>
${D.kvCache()}
<div class="formula">KV bytes = 2 × layers × kv_heads × head_dim × seq × batch × dtype_bytes</div>
<p>The leading 2 is K and V. Grouped-query attention shrinks <code>kv_heads</code> relative to query heads and cuts the cache by that ratio.</p>
<div class="worked">
<h4>Worked example</h4>
<p>32 layers, 32 kv heads, head_dim 128, seq 4096, batch 1, FP16:</p>
<p>2 × 32 × 32 × 128 × 4096 × 1 × 2 = 2,147,483,648 bytes = 2 GiB.</p>
<p>Batch 8 at the same length: 16 GiB of cache alone, before weights and activations. INT8 KV halves that to 8 GiB and adds a dequant cost on the attention read.</p>
</div>
<h3>PagedAttention</h3>
<p>A contiguous cache per sequence wastes memory when lengths vary: you reserve max_seq for every slot. PagedAttention stores KV in fixed-size blocks, like OS pages. A sequence holds a block table. Attention kernels gather K/V through that table. Fragmentation drops, and the server can pack more concurrent sequences into the same HBM. The gather is less pretty than a contiguous load; the capacity win usually dominates serving throughput.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Forgetting the factor of 2 for K and V.</li>
<li>Using query heads instead of kv heads in a GQA model.</li>
<li>Sizing a server by weight memory alone and then OOMing on cache at long context.</li>
</ul>
</div>`,
    quiz: [
      { q: "Write the KV cache byte formula.", a: "2 × layers × kv_heads × head_dim × seq × batch × dtype_bytes." },
      { q: "32 layers, 8 kv heads, d=128, seq=2048, batch=4, FP16. How many bytes?", a: "2×32×8×128×2048×4×2 = 1,073,741,824 bytes = 1 GiB." },
      { q: "What problem does PagedAttention solve?", a: "Contiguous per-sequence reservations waste HBM when lengths vary. Fixed-size blocks plus a block table pack more sequences." },
    ],
  });

  add({
    id: "m5-quantization",
    title: "Quantization tradeoffs",
    minutes: 16,
    html: `
<p class="lede">Quantization shrinks bytes. Decode cares because decode is usually waiting on those bytes. Prefill cares when the smaller dtype also unlocks a faster Tensor Core path.</p>
<table class="study-table">
<tr><th>Format</th><th>Bytes / value</th><th>Typical use</th><th>Risk</th></tr>
<tr><td>FP32</td><td>4</td><td>Accumulators, references</td><td>2× traffic versus FP16</td></tr>
<tr><td>FP16</td><td>2</td><td>Weights, activations, KV</td><td>Narrow exponent; needs loss scaling in training</td></tr>
<tr><td>BF16</td><td>2</td><td>Training and inference weights</td><td>Less mantissa than FP16; same traffic</td></tr>
<tr><td>FP8</td><td>1</td><td>Hopper+ GEMM and some KV/weights</td><td>Needs scaling; hardware support required</td></tr>
<tr><td>INT8</td><td>1</td><td>Weights or KV with scales</td><td>Outliers; per-channel scales help</td></tr>
<tr><td>INT4</td><td>0.5</td><td>Weight-only LLM inference</td><td>Quality drop; dequant cost; kernel support</td></tr>
</table>
<div class="worked">
<h4>Worked example: 7B-class weights</h4>
<p>7e9 parameters. FP16 weights ≈ 14 GB. INT8 ≈ 7 GB. INT4 ≈ 3.5 GB. On a bandwidth-bound decode step, INT4 can approach 4× weight-traffic reduction versus FP16 if the kernel feeds Tensor Cores or a fast dequant path. If dequant is scalar and unfused, the saved HBM bytes return as extra math and extra temporaries.</p>
</div>
<p>Keep accumulators wider than the stored dtype. FP16/BF16/FP8 GEMMs commonly accumulate in FP32. KV cache quantization is a separate decision from weight quantization: cache traffic grows with sequence length, weights do not.</p>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Comparing INT4 and FP16 without matching quality metrics.</li>
<li>Quantizing weights and leaving a huge FP16 KV cache as the real memory hog.</li>
<li>Assuming a smaller dtype is faster on hardware that lacks that Tensor Core path.</li>
</ul>
</div>`,
    quiz: [
      { q: "Why does INT4 help decode more than prefill in many serving setups?", a: "Decode is often weight-bandwidth bound. Cutting weight bytes raises tokens/s if the kernel can use the packed format efficiently." },
      { q: "FP16 versus BF16: what stays the same?", a: "Storage is 2 bytes per value. The exponent/mantissa split differs." },
      { q: "Why accumulate in FP32?", a: "Long reductions lose small terms in FP16/BF16/FP8. Wider accumulators protect the sum." },
    ],
  });

  add({
    id: "m5-nccl",
    title: "NCCL collectives and topology",
    minutes: 20,
    html: `
<p class="lede">Multi-GPU training and inference spend real time moving tensors. NCCL implements the collectives. Topology decides the ceiling.</p>
${D.ringAllReduce()}
<h3>The collectives</h3>
<ul>
<li><b>AllReduce</b>: every rank starts with a tensor; every rank ends with the reduced tensor. Gradient sync in data parallel training.</li>
<li><b>AllGather</b>: every rank contributes a shard; every rank ends with the concatenation. FSDP parameter gather.</li>
<li><b>ReduceScatter</b>: reduce, then scatter shards. FSDP gradient scatter; also the first half of ring AllReduce.</li>
<li><b>AllToAll</b>: every rank sends a distinct slice to every other rank. Expert parallel token routing.</li>
<li><b>Broadcast</b>: one root copies a tensor to everyone.</li>
</ul>
<h3>Ring versus tree</h3>
<p>Ring AllReduce sends 2(N−1)/N × S bytes per rank. For large S this uses bandwidth well. Trees reduce latency for small messages. NCCL selects algorithms and protocols from message size and topology; you measure, you do not hard-code a ring in application code.</p>
<h3>NVLink versus PCIe versus IB</h3>
<p>NVLink is the fast intra-node GPU fabric (hundreds of GB/s per GPU on recent HGX boards). PCIe is slower and often shared with NICs. InfiniBand / RoCE carry inter-node traffic. <code>nvidia-smi topo -m</code> prints the actual graph. Two GPUs on different PCIe switches do not magically get NVLink because the box has NVLink elsewhere.</p>
<div class="worked">
<h4>Worked example: ring traffic</h4>
<p>N = 4 ranks, S = 1 GB gradient. Per-rank send volume = 2×(4−1)/4 × 1 GB = 1.5 GB. If the bottleneck link is 300 GB/s bidirectional-effective 150 GB/s one way, a lower bound is 1.5 / 150 ≈ 10 ms, ignoring protocol overhead. A tree may beat that at S = 4 KB where latency dominates.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Assuming AllReduce volume is N × S. The ring factor is 2(N−1)/N.</li>
<li>Timing collectives without warmup and without matching the training dtype.</li>
<li>Reading a product brief instead of <code>nvidia-smi topo -m</code>.</li>
</ul>
</div>`,
    quiz: [
      { q: "Which collective returns reduced shards?", a: "ReduceScatter." },
      { q: "Ideal ring AllReduce bytes sent per rank for N=4, S=1 GB?", a: "1.5 GB." },
      { q: "Which command shows GPU topology?", a: "nvidia-smi topo -m" },
    ],
  });

  add({
    id: "m5-parallelism",
    title: "Tensor, pipeline, data, expert, and ZeRO parallelism",
    minutes: 20,
    html: `
<p class="lede">When the model or the batch does not fit, you split something. Each split creates a communication pattern you already know from the collective list.</p>
<table class="study-table">
<tr><th>Scheme</th><th>What is split</th><th>Typical communication</th></tr>
<tr><td>DP / DDP</td><td>Batch</td><td>AllReduce gradients each step</td></tr>
<tr><td>FSDP / ZeRO-3</td><td>Parameters, gradients, optimizer state</td><td>AllGather params, ReduceScatter grads</td></tr>
<tr><td>TP</td><td>A layer’s matmul</td><td>AllReduce or AllGather/ReduceScatter every layer</td></tr>
<tr><td>PP</td><td>Layers across stages</td><td>Send/recv activations; bubbles unless microbatched</td></tr>
<tr><td>EP</td><td>Experts in an MoE</td><td>AllToAll tokens to expert ranks</td></tr>
</table>
<h3>Tensor parallelism</h3>
<p>Split a GEMM by columns or rows. Each rank holds a shard of the weight. After the local GEMM, ranks AllReduce or gather activations. TP wants fast NVLink because it talks every layer, every step.</p>
<h3>Pipeline parallelism</h3>
<p>Rank 0 holds layers 0–k, rank 1 holds the rest. Activations cross the boundary. A single batch leaves stages idle: the pipeline bubble. Microbatches keep stages busy. PP can use slower links than TP because it talks once per stage boundary, not inside every matmul.</p>
<h3>Data parallel and FSDP/ZeRO</h3>
<p>DDP replicates the model and AllReduces gradients. ZeRO-1 shards optimizer state, ZeRO-2 also shards gradients, ZeRO-3 / FSDP shards parameters too. Memory per GPU falls; communication rises. FSDP AllGathers a layer’s weights just in time, computes, then drops them.</p>
<h3>Expert parallelism</h3>
<p>MoE routers send tokens to expert ranks. AllToAll volume follows tokens × hidden size, and load imbalance leaves some ranks idle. EP often combines with DP/TP on the non-expert layers.</p>
<div class="worked">
<h4>Worked example: 70B FP16 weights</h4>
<p>70e9 × 2 B ≈ 140 GB. One 80 GB GPU cannot hold the weights. TP=2 shards to ~70 GB plus activations and KV, still tight. FSDP across 8 GPUs stores ~17.5 GB of weights per rank, then AllGathers layer by layer. Inference serving often prefers TP inside a node for latency; training often prefers FSDP/DP across nodes plus TP inside the node.</p>
</div>
<div class="pitfall">
<h4>Common pitfalls</h4>
<ul>
<li>Putting TP across nodes on Ethernet and wondering why step time exploded.</li>
<li>Using PP with one microbatch and measuring a huge bubble.</li>
<li>Forgetting that ZeRO saves memory by adding collectives, not by deleting communication.</li>
</ul>
</div>`,
    quiz: [
      { q: "Which scheme commonly AllGathers parameter shards before compute?", a: "FSDP / ZeRO-3." },
      { q: "What reduces pipeline bubbles?", a: "Microbatch scheduling, so later stages have work while earlier stages process the next microbatch." },
      { q: "Why does tensor parallelism want NVLink?", a: "It communicates activations or partial GEMMs at every layer, so the link is on the critical path constantly." },
    ],
  });
})(StudyDiagrams);
