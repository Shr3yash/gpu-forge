/* Custom SVG diagrams for the from-scratch study curriculum. */
const StudyDiagrams = {
  memoryHierarchy() {
    return `<figure class="diagram" role="img" aria-label="GPU memory hierarchy from registers to HBM">
<svg viewBox="0 0 820 420" xmlns="http://www.w3.org/2000/svg">
  <rect class="d-bg" width="820" height="420"/>
  <text class="d-title" x="24" y="28">Memory hierarchy: capacity grows down, latency grows down</text>
  <rect class="d-hot" x="250" y="48" width="320" height="48" rx="8"/>
  <text class="d-text" x="410" y="70" text-anchor="middle">Registers · per thread · ~1 cycle</text>
  <text class="d-small" x="410" y="86" text-anchor="middle">Compiler allocated · spill to local memory if exhausted</text>
  <rect class="d-hot" x="210" y="112" width="400" height="48" rx="8"/>
  <text class="d-text" x="410" y="134" text-anchor="middle">Shared memory / L1 · per SM · ~20–40 cycles</text>
  <text class="d-small" x="410" y="150" text-anchor="middle">32 banks · programmer-managed tile · bank conflicts serialize</text>
  <rect class="d-panel" x="170" y="176" width="480" height="48" rx="8"/>
  <text class="d-text" x="410" y="198" text-anchor="middle">L2 cache · device-wide · ~200 cycles</text>
  <text class="d-small" x="410" y="214" text-anchor="middle">A100 40 MB · H100 50 MB · reuse across SMs lives here</text>
  <rect class="d-cold" x="120" y="240" width="580" height="56" rx="8"/>
  <text class="d-text" x="410" y="264" text-anchor="middle">HBM global memory · device DRAM · ~400–800 cycles</text>
  <text class="d-small" x="410" y="282" text-anchor="middle">A100 ~1.6–2.0 TB/s · H100 SXM ~3.35 TB/s · coalescing decides useful bandwidth</text>
  <rect class="d-panel" x="70" y="312" width="680" height="48" rx="8"/>
  <text class="d-text" x="410" y="334" text-anchor="middle">Host DRAM over PCIe / NVLink-C2C · microseconds</text>
  <text class="d-small" x="410" y="350" text-anchor="middle">cudaMemcpy · pinned host memory · keep this off the inner loop</text>
  <text class="d-small" x="24" y="392">Rule: every extra trip to HBM is paid in latency. Tiling exists to keep working sets in registers and shared memory.</text>
</svg>
<figcaption>Approximate latencies vary by architecture and clock. Use them as orders of magnitude, then confirm with Nsight Compute.</figcaption>
</figure>`;
  },

  coalescing() {
    const cells = (stride, y, label) => {
      let out = `<text class="d-text" x="20" y="${y + 16}">${label}</text>`;
      for (let i = 0; i < 32; i++) {
        const x = 20 + i * 24;
        const hot = stride === 1 || i % 1 === 0;
        out += `<rect class="${stride === 1 ? "d-hot" : i < 8 ? "d-cold" : "d-panel"}" x="${x}" y="${y + 24}" width="20" height="20" rx="2"/>`;
      }
      return out;
    };
    return `<figure class="diagram" role="img" aria-label="Coalesced versus strided warp loads">
<svg viewBox="0 0 820 340" xmlns="http://www.w3.org/2000/svg">
  <rect class="d-bg" width="820" height="340"/>
  <text class="d-title" x="20" y="26">One warp, 32 lanes, FP32 addresses</text>
  ${cells(1, 40, "Stride 1: lanes 0..31 read a[i], a[i+1], … → 128 B, four 32-B sectors")}
  <text class="d-small" x="20" y="100">Useful bytes / fetched bytes ≈ 100% when the 128 B segment is aligned.</text>
  <text class="d-text" x="20" y="136">Stride 8: lane k reads a[base + 8k] → 32 separate 32-B sectors in the worst aligned case</text>
  ${Array.from({ length: 8 }, (_, i) => {
    const x = 20 + i * 98;
    return `<rect class="d-cold" x="${x}" y="150" width="88" height="36" rx="4"/>
      <text class="d-small" x="${x + 44}" y="172" text-anchor="middle">sector ${i}</text>`;
  }).join("")}
  <text class="d-small" x="20" y="210">Each useful 4 B load can drag 32 B from HBM. Eight of these transactions already exceed the contiguous warp.</text>
  <rect class="d-panel" x="20" y="230" width="780" height="84" rx="8"/>
  <text class="d-text" x="36" y="256">Fix pattern</text>
  <text class="d-small" x="36" y="276">Give consecutive threads consecutive addresses. If the algorithm wants a column, stage a tile in shared memory</text>
  <text class="d-small" x="36" y="294">and read the transposed view from SRAM, where the cost is bank conflicts rather than HBM sectors.</text>
</svg>
<figcaption>Modern NVIDIA L1/HBM transactions are typically discussed in 32-byte sectors. Count sectors, not just loads.</figcaption>
</figure>`;
  },

  warpSimt() {
    return `<figure class="diagram" role="img" aria-label="SIMT warp executing 32 lanes with a divergent branch">
<svg viewBox="0 0 820 280" xmlns="http://www.w3.org/2000/svg">
  <rect class="d-bg" width="820" height="280"/>
  <text class="d-title" x="20" y="26">SIMT: one instruction, 32 lanes</text>
  ${Array.from({ length: 32 }, (_, i) => {
    const x = 20 + (i % 16) * 49;
    const y = i < 16 ? 48 : 88;
    const taken = i % 2 === 0;
    return `<rect class="${taken ? "d-hot" : "d-cold"}" x="${x}" y="${y}" width="44" height="28" rx="4"/>
      <text class="d-small" x="${x + 22}" y="${y + 18}" text-anchor="middle">${i}</text>`;
  }).join("")}
  <text class="d-small" x="20" y="140">Even lanes take the if-path (green). Odd lanes take the else-path (amber).</text>
  <rect class="d-hot" x="20" y="156" width="370" height="44" rx="6"/>
  <text class="d-text" x="205" y="183" text-anchor="middle">Issue if-path · odd lanes predicated off</text>
  <rect class="d-cold" x="410" y="156" width="390" height="44" rx="6"/>
  <text class="d-text" x="605" y="183" text-anchor="middle">Issue else-path · even lanes predicated off</text>
  <text class="d-small" x="20" y="228">The warp still occupies an SM scheduler slot for both paths. Predication avoids an explicit branch for short ifs,</text>
  <text class="d-small" x="20" y="248">but long divergent bodies still serialize. Independent thread scheduling does not make divergent code free.</text>
</svg>
<figcaption>A warp is 32 threads on NVIDIA GPUs. Divergence is a per-warp property, not a per-block property.</figcaption>
</figure>`;
  },

  tiledGemm() {
    return `<figure class="diagram" role="img" aria-label="Shared-memory tiled matrix multiplication">
<svg viewBox="0 0 820 360" xmlns="http://www.w3.org/2000/svg">
  <rect class="d-bg" width="820" height="360"/>
  <text class="d-title" x="20" y="26">Tiled GEMM: C tile stays in registers; A and B tiles stream through shared memory</text>
  <rect class="d-panel" x="30" y="50" width="180" height="180" rx="6"/>
  <text class="d-text" x="120" y="72" text-anchor="middle">A (M×K)</text>
  <rect class="d-hot" x="50" y="90" width="60" height="60"/>
  <text class="d-small" x="80" y="124" text-anchor="middle">A tile</text>
  <text class="d-small" x="120" y="210" text-anchor="middle">K tiles →</text>
  <rect class="d-panel" x="250" y="50" width="180" height="180" rx="6"/>
  <text class="d-text" x="340" y="72" text-anchor="middle">B (K×N)</text>
  <rect class="d-hot" x="270" y="90" width="60" height="60"/>
  <text class="d-small" x="300" y="124" text-anchor="middle">B tile</text>
  <text class="d-small" x="340" y="210" text-anchor="middle">↓ K tiles</text>
  <rect class="d-panel" x="470" y="50" width="180" height="180" rx="6"/>
  <text class="d-text" x="560" y="72" text-anchor="middle">C (M×N)</text>
  <rect class="d-accent" x="490" y="90" width="60" height="60" opacity="0.85"/>
  <text class="d-small" x="520" y="124" text-anchor="middle" fill="#09231b">C tile</text>
  <path class="d-accent-stroke" d="M210 120 H250"/>
  <path class="d-accent-stroke" d="M430 120 H470"/>
  <rect class="d-panel" x="30" y="250" width="760" height="88" rx="8"/>
  <text class="d-text" x="46" y="276">Per K-step: load A tile and B tile cooperatively → __syncthreads() → each thread MACs its C elements → next K tile</text>
  <text class="d-small" x="46" y="300">Naive GEMM reloads A and B from HBM for every output. A T×T tile raises arithmetic intensity by about T.</text>
  <text class="d-small" x="46" y="320">Pad shared tiles to T+1 columns when a warp walks a column, or the 32 banks serialize the transpose.</text>
</svg>
<figcaption>Shared-memory tiling cuts HBM traffic. Register tiling and Tensor Cores raise math throughput on top of that.</figcaption>
</figure>`;
  },

  flashAttention() {
    return `<figure class="diagram" role="img" aria-label="FlashAttention SRAM tiling of Q K and V">
<svg viewBox="0 0 820 380" xmlns="http://www.w3.org/2000/svg">
  <rect class="d-bg" width="820" height="380"/>
  <text class="d-title" x="20" y="26">FlashAttention: keep Q, K, V tiles in SRAM; never write the N×N score matrix to HBM</text>
  <rect class="d-cold" x="24" y="48" width="772" height="70" rx="8"/>
  <text class="d-text" x="40" y="74">HBM</text>
  <text class="d-small" x="40" y="96">Q, K, V, O live here. Naive attention also writes S = QKᵀ and P = softmax(S), both N×N.</text>
  <rect class="d-hot" x="24" y="138" width="772" height="120" rx="8"/>
  <text class="d-text" x="40" y="164">On-chip SRAM / shared memory</text>
  <rect class="d-panel" x="40" y="178" width="160" height="58" rx="6"/>
  <text class="d-text" x="120" y="202" text-anchor="middle">Q tile Bᵣ×d</text>
  <text class="d-small" x="120" y="220" text-anchor="middle">stays resident</text>
  <rect class="d-panel" x="220" y="178" width="160" height="58" rx="6"/>
  <text class="d-text" x="300" y="202" text-anchor="middle">K tile B꜀×d</text>
  <text class="d-small" x="300" y="220" text-anchor="middle">stream over N</text>
  <rect class="d-panel" x="400" y="178" width="160" height="58" rx="6"/>
  <text class="d-text" x="480" y="202" text-anchor="middle">V tile B꜀×d</text>
  <text class="d-small" x="480" y="220" text-anchor="middle">same K/V step</text>
  <rect class="d-panel" x="580" y="178" width="196" height="58" rx="6"/>
  <text class="d-text" x="678" y="202" text-anchor="middle">m, ℓ, O running</text>
  <text class="d-small" x="678" y="220" text-anchor="middle">online softmax stats</text>
  <rect class="d-panel" x="24" y="278" width="772" height="78" rx="8"/>
  <text class="d-text" x="40" y="304">For each Q tile: for each K/V tile: S_tile = Q_tile K_tileᵀ → update m, ℓ, O with rescaling → drop S_tile</text>
  <text class="d-small" x="40" y="328">IO falls from Θ(N²) score traffic to Θ(N² d² / M) HBM accesses, where M is on-chip SRAM capacity.</text>
</svg>
<figcaption>The algebra matches softmax(QKᵀ/√d)V. The win is IO: scores stay on-chip and are consumed immediately.</figcaption>
</figure>`;
  },

  roofline() {
    return `<figure class="diagram" role="img" aria-label="Roofline plot with memory and compute ceilings">
<svg viewBox="0 0 820 400" xmlns="http://www.w3.org/2000/svg">
  <rect class="d-bg" width="820" height="400"/>
  <text class="d-title" x="20" y="26">Roofline: attainable FLOP/s = min(peak compute, bandwidth × arithmetic intensity)</text>
  <line class="d-line" x1="70" y1="340" x2="780" y2="340"/>
  <line class="d-line" x1="70" y1="340" x2="70" y2="50"/>
  <text class="d-small" x="400" y="372" text-anchor="middle">Arithmetic intensity (FLOP/byte) →</text>
  <text class="d-small" x="24" y="200" transform="rotate(-90 24 200)">Attainable FLOP/s →</text>
  <polyline class="d-accent-stroke" points="70,300 310,120 760,120"/>
  <line class="d-warn-stroke" x1="310" y1="50" x2="310" y2="340"/>
  <text class="d-small" x="318" y="68">ridge point = peak / bandwidth</text>
  <text class="d-small" x="150" y="250">memory roof</text>
  <text class="d-small" x="520" y="108">compute roof</text>
  <circle class="d-warn" cx="130" cy="268" r="6"/>
  <text class="d-text" x="142" y="262">vector add ~0.08</text>
  <circle class="d-warn" cx="190" cy="230" r="6"/>
  <text class="d-text" x="202" y="224">decode GEMV</text>
  <circle class="d-accent" cx="430" cy="120" r="6"/>
  <text class="d-text" x="442" y="114">large GEMM / prefill</text>
  <text class="d-small" x="70" y="392">Worked A100 sketch: 19.5 TFLOP/s FP32 and 1.6 TB/s → ridge ≈ 12.2 FLOP/byte. Kernels left of the ridge need bytes, not more ALUs.</text>
</svg>
<figcaption>Plot the intensity at the memory level you actually hit. L2 hits move a kernel rightward versus HBM-only accounting.</figcaption>
</figure>`;
  },

  kvCache() {
    return `<figure class="diagram" role="img" aria-label="KV cache layout across layers heads and sequence">
<svg viewBox="0 0 820 300" xmlns="http://www.w3.org/2000/svg">
  <rect class="d-bg" width="820" height="300"/>
  <text class="d-title" x="20" y="26">KV cache: every generated token appends K and V for every layer</text>
  ${[0, 1, 2, 3].map((layer) => {
    const y = 48 + layer * 52;
    return `<text class="d-small" x="20" y="${y + 22}">L${layer}</text>
      <rect class="d-hot" x="60" y="${y}" width="520" height="36" rx="4"/>
      <rect class="d-panel" x="590" y="${y}" width="70" height="36" rx="4"/>
      <text class="d-small" x="320" y="${y + 22}" text-anchor="middle">cached tokens 0..t-1</text>
      <text class="d-small" x="625" y="${y + 22}" text-anchor="middle">new</text>`;
  }).join("")}
  <text class="d-small" x="20" y="272">Bytes ≈ 2 × layers × kv_heads × head_dim × seq × batch × dtype_bytes. Decode rereads this cache every step.</text>
</svg>
<figcaption>PagedAttention stores the cache in fixed-size blocks so sequences need not occupy one contiguous VA range.</figcaption>
</figure>`;
  },

  ringAllReduce() {
    return `<figure class="diagram" role="img" aria-label="Ring all-reduce among four ranks">
<svg viewBox="0 0 820 300" xmlns="http://www.w3.org/2000/svg">
  <rect class="d-bg" width="820" height="300"/>
  <text class="d-title" x="20" y="26">Ring AllReduce = ReduceScatter around the ring, then AllGather around the ring</text>
  ${[
    [200, 80, "R0"],
    [520, 80, "R1"],
    [520, 200, "R2"],
    [200, 200, "R3"],
  ]
    .map(
      ([x, y, t]) =>
        `<rect class="d-hot" x="${x}" y="${y}" width="90" height="44" rx="8"/>
         <text class="d-text" x="${x + 45}" y="${y + 28}" text-anchor="middle">${t}</text>`
    )
    .join("")}
  <path class="d-accent-stroke" d="M290 102 H520"/>
  <path class="d-accent-stroke" d="M565 124 V200"/>
  <path class="d-accent-stroke" d="M520 222 H290"/>
  <path class="d-accent-stroke" d="M245 200 V124"/>
  <text class="d-small" x="360" y="96">chunk →</text>
  <text class="d-small" x="20" y="276">N ranks, tensor S bytes: each rank sends 2(N−1)/N × S. For N=4 that is 1.5 S, independent of a naive gather-to-root picture.</text>
</svg>
<figcaption>Trees reduce latency for small messages. Rings use bandwidth well for large gradients. NCCL picks algorithms from size and topology.</figcaption>
</figure>`;
  },
};
