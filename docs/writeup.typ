// Multi-Timescale Transformer — Research Note (Typst)
// Compile: typst compile docs/writeup.typ docs/writeup.pdf

#set document(
  title: "Multi-Timescale Residual Streams",
  author: "Justin Li",
)

#set page(
  paper: "us-letter",
  margin: (x: 0.68in, top: 0.64in, bottom: 0.64in),
  numbering: "1 / 1",
  number-align: right,
)

#set text(
  font: ("Libertinus Serif", "Georgia", "New Computer Modern"),
  size: 9.4pt,
  fill: rgb("#111827"),
  lang: "en",
)

#set par(
  justify: true,
  leading: 0.54em,
  spacing: 0.72em,
)

#set heading(numbering: "1.")

#show heading.where(level: 1): it => {
  set text(font: ("Segoe UI", "Arial"), size: 11.8pt, weight: "bold", fill: rgb("#0F172A"))
  block(sticky: true, above: 2.2em, below: 1.1em)[
    #it
    #v(-4pt)
    #line(length: 100%, stroke: 0.6pt + rgb("#E2E8F0"))
  ]
}

#show heading.where(level: 2): it => {
  set text(font: ("Segoe UI", "Arial"), size: 10.0pt, weight: "bold", fill: rgb("#1E293B"))
  block(sticky: true, above: 1.85em, below: 1.05em)[#it]
}

#show figure: set block(above: 1.3em, below: 1.4em)

#show raw.where(block: false): it => box(
  fill: rgb("#F1F5F9"),
  inset: (x: 2.3pt, y: 0.7pt),
  outset: (y: 0.7pt),
  radius: 2pt,
  text(font: ("Consolas", "Courier New"), size: 8.3pt, fill: rgb("#0F172A"), it),
)

#show figure.caption: it => {
  set text(font: ("Segoe UI", "Arial"), size: 8.1pt, fill: rgb("#475569"))
  set par(justify: true, leading: 0.46em)
  block(width: 97%, inset: (top: 1.5pt))[#it]
}

#let booktable(columns: auto, align: auto, ..args) = {
  set text(font: ("Segoe UI", "Arial"), size: 8.0pt)
  table(
    columns: columns,
    align: align,
    stroke: (_, y) => (
      top: if y == 0 { 1.1pt + rgb("#0F172A") } else if y == 1 { 0.6pt + rgb("#64748B") } else { none },
      bottom: 0.4pt + rgb("#E2E8F0"),
    ),
    inset: (x: 4.5pt, y: 3.8pt),
    ..args,
  )
}

// ======================= TITLE BANNER =======================
#block(width: 100%, below: 0.9em)[
  #v(2pt)
  #text(font: ("Segoe UI", "Arial"), size: 16.8pt, weight: "bold", fill: rgb("#0F172A"))[
    Multi-Timescale Residual Streams
  ]
  #v(4pt)
  #text(font: ("Segoe UI", "Arial"), size: 8.7pt, fill: rgb("#475569"))[
    *Justin Li* #h(1.1em)
  ]
  #v(4pt)
  #line(length: 100%, stroke: 1.2pt + rgb("#0F172A"))
]

#block(width: 100%, below: 0.6em)[
  #text(font: ("Segoe UI", "Arial"), size: 9.2pt, weight: "bold", fill: rgb("#0F172A"))[TL;DR]
  #v(3pt)
  We add per-channel selective temporal gating (`diagonal_scan`) to the mid-stack layers of a *Manifold-Constrained Hyper-Connections* (mHC) Transformer ($N=4$ parallel residual streams around a single shared backbone). Across seven 125M-parameter, 2.0B-token pretraining runs on `mix-5b` (prose, code, math), we find:
  - *v1 ablation (1k ctx):* ≈94% of the perplexity gain over a 1-stream Transformer comes from mHC alone ($-0.0385$ nats, $t = -131.4$). Scalar mid-stack temporal gating adds $-0.0023$ nats ($t = -9.23$), limited to prose and with a cold-start penalty at early positions.
  - *2×2 comparison at 4k ctx (v2, fixed hyperparameters):* Per-channel temporal gating slightly trails mHC under all-layer Full Attention ($+0.0063$ nats; $+0.0029$ before a late spike), but flips to beating mHC on *31/31 consecutive evals* under 3:1 Sliding-Window Attention ($W=512$) by *$-0.0050$ nats* ($t = -17.31$, 64.7% sequence win rate). It improves prose, code, and math, and outperforms Full-Attention mHC by *$-0.0069$ nats* with 215k fewer parameters, ≈3× smaller KV-cache, and zero loss spikes.
  - *Trade-offs:* Freezing the dynamic gates to static per-channel averages degrades validation loss by $+0.64$ nats, showing the input-dependent gating is heavily used. Under Full Attention, temporal gating prevents 16k zero-shot RoPE collapse (`ppl 85.0` $arrow$ `7.24`). Under 3:1 SWA, however, `mhc_swa` alone avoids 16k collapse (`ppl 4.89`), and `mst_v2_swa` is worse on exact $2 times 1536$ in-context repeat-copy ($1.997$ vs. $1.880$, $t = +3.19$), likely because global-attention layer `L3` also has the most slow diagonal channels (`392/768` with half-life $> 100$ tokens).
]

= Motivation & Architecture

Standard Transformers maintain a single residual stream $x_t in RR^d$ where every feature updates at the same rate. *Manifold-Constrained Hyper-Connections (mHC)* expand the residual stream into $N=4$ parallel streams $X_t in RR^(N times d)$ while keeping a single shared Attention and SwiGLU MLP backbone. Before each sublayer, dynamic weights read an $N arrow 1$ blend into the sublayer; afterward, a Sinkhorn-Knopp doubly stochastic matrix $M_t in RR^(N times N)$ mixes the $N$ streams while writing the sublayer output back with learned per-stream gains $beta_t$.

mHC separates streams across *depth*, but outside of attention all $N$ streams remain memoryless across *time*. Adding *learned per-stream temporal gating* turns the mHC streams into a multi-timescale state bank, letting slow streams retain persistent context while fast streams track local syntax, without adding extra attention heads or KV-cache.

== Mathematical Formulation (MST v2)

#block(breakable: false)[
  For layer $ell in {0, dots, 11\}$ with stream state $X in RR^(B times T times N times d)$ ($N=4, d=768$):
  #v(3pt)
  #block(
    width: 100%,
    fill: rgb("#F8FAFC"),
    stroke: 0.6pt + rgb("#CBD5E1"),
    radius: 3pt,
    inset: (x: 10pt, y: 6.5pt),
  )[
    *1. mHC Sublayer Routing (all 12 layers, Attention & SwiGLU MLP):*
    $ w_"read", beta, M = "Route"("RMSNorm"(X)), quad u = sum_(i=1)^N w_("read",i) X_i, quad X' = M X + beta dot.o F("RMSNorm"(u)) $
    where $M = "Sinkhorn"_(15)(alpha_"mix" Z_"mix" + b_"mix")$ is doubly stochastic, $w_"read" = sigma(dot)$, and $beta = 2 sigma(dot)$.

    *2. Per-Channel Selective Temporal Gate (mid-stack recurrent layers $ell in {2, 3, 4, 5, 6}$):*
    $ g_(t,i) = sigma( ("RMSNorm"(X_(t,i)) W_("down",i)) W_("up",i) + b_("gate",i) ) in (0,1)^d, quad S_(t,i) = (1 - g_(t,i)) dot.o S_(t-1,i) + g_(t,i) dot.o X_(t,i) $
    with low-rank bottleneck $r = 64$ ($d arrow r arrow d$ per stream), exact parallel associative scan (`diagonal_scan`), learned initial state $s_("init",i) in RR^d$, and causal resets ($a_t = 0$) at token 0 and immediately after `<|endoftext|>`.

    *3. Symmetrical Streams with Chrono Bias Init & Linear Readout:*
    All 4 streams have identical parameter shapes and routing capacity. Only $b_"gate"$ is initialized across log-timescales: Stream 0 spans $[-5.2, 0.0]$ (≈1 to ≈126-token half-lives), while Streams 1–3 ramp toward fast near-bypass tracks ($[-1.5, 2.0]$, $[1.0, 3.2]$, $[2.0, 3.8]$). Before unembedding, `StreamReadout` collapses $N arrow 1$ via unconstrained sigmoid weights $w_i = sigma(alpha_"read" (X_"flat" W_"read")_i + b_("read",i))$ (`readout_mode="linear"`).
  ]
]

== Custom Fused Triton Kernels & Throughput

Eager PyTorch implementations of 15-iteration Sinkhorn-Knopp, mHC stream mixing, and per-channel associative scans are memory-bandwidth bound at `seq_len=4096`. We implemented three fused Triton kernels registered via `torch.library.custom_op` (zero `torch.compile` graph breaks; pure-PyTorch fallback on CPU/Windows):
- `sinkhorn_knopp_fused`: register-resident $4 times 4$ forward + exact algebraic reverse backward (*5.97× faster* than eager PyTorch).
- `mhc_mix_add_fused`: fused $M X + beta y$ forward + atomic-free backward (*5.59× faster*, ≈683 GB/s on RTX 5070 Ti).
- `diagonal_scan`: single-pass `tl.associative_scan` forward + reverse backward supporting full `(B, T, N, D)` per-channel gates with NaN-free exact `a=0` EOT resets (*154× faster*, ≈697 GB/s).

Combined with compiled `flex_attention` for Sliding-Window Attention ($W=512$, global attention every 4th layer at `L3, L7, L11`), the 4-stream recurrent model trains at *≈731k tok/s on 4×H100* (≈49.6 min for 2.0B tokens).

= Pilot Study (v1, 1k Context): Isolating mHC vs. Temporal Gating

Before moving to 4k context, we ran a parameter-matched 3-way ablation at `seq_len=1024` (125M params, 2.00B tokens of `mix-5b`: 65% FineWeb-Edu, 25% CodeParrot-Python, 10% FineMath; Muon+AdamW at `lr=6e-4`). All checkpoints were evaluated on the full 9.81M-token validation split (`val.bin`) with sequence-level paired $t$-tests.

#figure(
  booktable(
    columns: (1.55fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    table.header(
      [*Model (v1, 1k Context)*], [*Params*], [*Full 9.81M Val*], [*PPL*], [*Prose*], [*Code*], [*Math*],
    ),
    [`baseline_1stream` (`d_ff=2112`)], [125.41M], [2.6105], [13.61], [3.1708], [1.5140], [2.6114],
    [`mhc_only` (4-stream, no gate)], [125.37M], [2.5720], [13.09], [3.1283], [1.4836], [2.5676],
    [*`multistream_mid` (scalar L3–8)*], [*125.39M*], [*2.5697*], [*13.06*], [*3.1250*], [*1.4832*], [*2.5670*],
  ),
  caption: [v1 1k-context parameter-matched ablation on the full 9.81M-token validation split. Over 94% of the total gain over a 1-stream Transformer comes from mHC alone ($-0.0385$ nats, $t = -131.4$, 93.6% win rate). Scalar mid-stack temporal gating adds $-0.00233$ nats ($t = -9.23$, 54.5% win rate), mostly on prose ($-0.00335$, $t = -10.02$) while remaining flat on code ($-0.00046$, $t = -1.22$) and math ($-0.00069$, $t = -0.45$).],
)

Two observations from v1 motivated v2:
1. *Cold-start vs. late-context profile:* `multistream_mid` lost $+0.0033$ nats in positions `0–32` (no learned initial state, no EOT resets), then steadily improved over `mhc_only` down to `768–1024` ($-0.0038$ nats).
2. *Scalar gate bottleneck on code & math:* A single scalar decay per stream forces all 768 channels in a stream to decay at the same rate. That works for prose topic drift, but is too coarse for code and math where indentation, variable bindings, and local syntax operate on different timescales at once.

= Main Experiment: 2×2 Comparison at 4k Context

To avoid tuning hyperparameters after seeing intermediate runs, we fixed commit `0150153` and all settings (`seq_len=4096`, `131,072` tok/step $times$ `15,260` steps = `2.000B` tokens, Muon+AdamW `lr=1e-3` from a local width-matched LR/init sweep, `readout_mode=linear`, `gate_mode=channel`, `gate_rank=64`, recurrent layers `L2..L6`, `learned_init_state=true`, `eot_token_id=50256`) and ran a *2×2 factorial*: *(Full Attention vs. 3:1 SWA with $W=512$)* $times$ *(mHC vs. MST v2)*. To match total parameters without giving MST extra capacity, MST's MLP width was reduced from `d_ff=2048` to `1968`, leaving MST with *215k fewer total parameters* than mHC (`125.15M` vs. `125.37M`).

#figure(
  booktable(
    columns: (1.45fr, auto, auto, auto, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right, right, right, right),
    table.header(
      [*Run (4k, 2B tok)*], [*Params*], [*tok/s (m)*], [*Spk*], [*819k Val*], [*9.81M Val (PPL)*], [*Prose*], [*Code*], [*Math*], [*16k (`12–16k`)*],
    ),
    [`mhc_full_4k_2b`], [125.37M], [667k (53.6)], [0], [2.4145], [2.4739 (11.87)], [3.0493], [1.8170], [2.8010], [4.443 (85.0)],
    [`mst_v2_full_4k_2b`#super[†]], [125.15M], [698k (51.3)], [4], [2.4189], [2.4802 (11.94)], [3.0564], [1.8220], [2.8105], [1.979 (7.24)],
    [`mhc_swa3to1_4k_2b`], [125.37M], [718k (49.5)], [0], [2.4120], [2.4720 (11.85)], [3.0462], [1.8161], [2.8014], [*1.586 (4.89)*],
    table.cell(fill: rgb("#F8FAFC"))[*`mst_v2_swa3to1_4k_2b`*],
    table.cell(fill: rgb("#F8FAFC"))[*125.15M*],
    table.cell(fill: rgb("#F8FAFC"))[*731k (49.6)*],
    table.cell(fill: rgb("#F8FAFC"))[*0*],
    table.cell(fill: rgb("#F8FAFC"))[*2.4066*],
    table.cell(fill: rgb("#F8FAFC"))[*2.4670 (11.79)*],
    table.cell(fill: rgb("#F8FAFC"))[*3.0406*],
    table.cell(fill: rgb("#F8FAFC"))[*1.8119*],
    table.cell(fill: rgb("#F8FAFC"))[*2.7955*],
    table.cell(fill: rgb("#F8FAFC"))[1.750 (5.76)],
  ),
  caption: [2×2 results evaluated on all 2,396 validation sequences (9.81M tokens: 1,175 prose, 1,093 code, 128 math) plus 16k zero-shot extrapolation (12 long docs; PPL in parentheses). #super[†]`mst_v2_full_4k_2b` spiked at step 15,150 on a repetitive shard region (7.9% adjacent token repeats, no QK-Norm); its `best.pt` is from step 15,000, where it trailed `mhc_full` by $+0.0030$ on the 819k slice. Throughput varies across Modal H100 nodes and should not be read as a FLOP advantage.],
)

#figure(
  image("figures/fig1_training_curves.svg", width: 100%),
  caption: [*(A)* Validation loss across 2.0B tokens on the 819k training-eval slice. *(B)* Paired delta `val(MST v2) − val(mHC)` in milli-nats over training. Under Full Attention, MST v2 leads slightly mid-run before drifting $+3.0$ mnat behind during final cosine decay. Under 3:1 SWA, MST v2 beats mHC on *31/31 consecutive evals* from step 500 to 15,260, widening its lead during cooldown to $-5.4$ mnat.],
)

== Summary of Results

- *Interaction with SWA:* Under Full Attention, global attention already covers all distances up to 4k, so the ≈2.95M gate parameters (offset by shrinking `d_ff` from `2048` to `1968`) do not pay for themselves ($+0.0063$ nats on full val; $+0.0030$ at step 15k). Under 3:1 SWA ($W=512$), the same model flips to beating `mhc_swa3to1` by *$-0.004953 plus.minus 0.000286$ nats ($t = -17.31$, 64.7% sequence win rate)*, a net ≈0.008–0.011 nat interaction.
- *Outperforms Full-Attention mHC:* `mst_v2_swa3to1` beats `mhc_full` by *$-0.00687$ nats* on full 9.81M val (`-0.0079` on the 819k slice), matching `mhc_full`'s final step-15,260 loss by step ≈14,500, with 215k fewer parameters, ≈3× smaller KV-cache, and zero spikes.
- *Improves all three domains:* Unlike v1's prose-only gain, `mst_v2_swa3to1` improves over `mhc_swa3to1` across *Prose* ($-0.00558 plus.minus 0.00043$, $t = -13.10$, 66.1% win), *Code* ($-0.00417 plus.minus 0.00039$, $t = -10.70$, 63.6% win), and *Math* ($-0.00593 plus.minus 0.00152$, $t = -3.91$, 60.9% win).

= Position Diagnostics & EOT-Reset Control

To see where inside a 4,096-token window `mst_v2_swa3to1` gets its $-0.0050$ nat gain, Figure 2 slices `MST v2 − mHC` both by *sequence position* (offset from token 0 of the packed window) and by *document position* (tokens since the last `<|endoftext|>`).

#figure(
  image("figures/fig2_position_profiles.svg", width: 100%),
  caption: [Paired loss delta `MST v2 − mHC` (milli-nats; negative = MST v2 better) across 9.81M validation tokens. *(A)* By sequence position, `mst_v2_swa3to1` wins in every bucket, with the largest gain at `0–32` ($-12.5$ mnat) where neither model has prior context. *(B)* By document position, SWA gains peak at `128–512` ($-8.9$ mnat) and flatten past `2048`, while Full-Attention MST v2 loses in every document bucket.],
)

Two points stand out:
1. *Does the EOT-reset asymmetry explain the win?* None of the four models use document-masked attention, whereas both MST v2 models reset recurrent state on `<|endoftext|>`. Two observations show this is not the main cause of the SWA gain:
   - *Sequence position `0–32` improves by $-12.5$ mnat* (`3.4350` vs. `3.4475`), where no prior document or EOT token exists, isolating the effect of `s_init` and selective recurrence.
   - *Full Attention had the same EOT-reset asymmetry* and showed no post-EOT gain (`doc pos 0–32`: $+5.9$ mnat; `32–128`: $+8.4$ mnat; `128–512`: $+6.3$ mnat). If EOT resets acted as an unfair document mask over attention, Full Attention should have benefited more from it (since all 12 layers can attend across earlier documents), not less.
2. *Gains concentrate in `0–1024` tokens, not `2048–4096`:* Within long single documents, `mst_v2_swa3to1` peaks at `128–512` ($-8.9$ mnat) and `512–1024` ($-5.5$ mnat), then flattens at `1024–2048` ($-1.1$ mnat) and is slightly behind at `2048–4096` ($+0.3$ to $+2.6$ mnat). This matches the capacity limit of a diagonal vector EMA state discussed next.

= Mechanistic Analysis & The Exact-Copy Trade-Off

To inspect how `mst_v2` uses its gates and streams, we measured per-channel effective half-lives ($"hl" = (-ln 2) / ln(1 - overline(g))$), linear readout weights, inference-time gate ablations on the 819k slice, 16k zero-shot extrapolation, and an exact $2 times 1536$-token in-context repeat-copy probe.

#figure(
  image("figures/fig3_mechanistic_gates.svg", width: 100%),
  caption: [*(A)* Stream 0 channels (out of 768) with effective half-life $> 50$ (light) and $> 100$ tokens (dark) across recurrent layers `L2..L6`. Under 3:1 SWA, the model develops more slow channels than under Full Attention, peaking at `L3` (`489 / 392`), which is also one of the three global-attention layers. Streams 2–3 stay fast (`hl > 50 ≈ 0`). *(B)* Top: linear readout weights place 86.7% weight on slow Stream 0 and 22.4% on fast Stream 3. Bottom: gate ablations on 819k val show dynamic gating is heavily relied upon (`+0.636` nats when frozen to static channel EMAs; `+6.34` nats when bypassed).],
)

== Timescale Specialization & Gate Ablations

- *Symmetrical streams specialize into slow and fast tracks:* Although all 4 streams have the same parameter structure, Stream 0 develops `354–392` slow channels (`hl > 100` tokens) in `L3–L5` under 3:1 SWA (more than under Full Attention in `L3–L6`), while Streams 2–3 stay near-bypass (`hl > 50 ≈ 0`). The linear readout reads mainly from Stream 0 (`0.867`) alongside a fast-stream contribution from Stream 3 (`0.224`, vs. `0.100` in `mhc_swa`).
- *Why `no_eot_reset` hurts 3.2× more under SWA (`+0.0996` vs. `+0.0312` nats):* Softmax attention can suppress tokens before `<|endoftext|>` on its own, whereas a slow EMA with ≈390 channels at `hl > 100` cannot clear stale previous-document state in one step without an explicit reset. Disabling that reset at eval time therefore leaks more stale state in the SWA model, which relies more on slow channels.
- *Dynamic gating vs. static EMA:* Replacing input-dependent gates $g_(t,i)$ with their per-channel dataset averages degrades loss by *$+0.6355$ nats* (`2.4067` $arrow$ `3.0422`), and bypassing the gate (`g = 1`) increases loss by *$+6.3426$ nats*.

== Long-Context Extrapolation vs. Exact Recall: The `L3` Collision

#figure(
  image("figures/fig4_long_context_tradeoff.svg", width: 100%),
  caption: [*(A)* Zero-shot 16k extrapolation on 12 validation documents ($4 times$ training length). Under Full Attention, temporal gating prevents RoPE collapse (`4.44` $arrow$ `1.98` at `12k–16k`, `ppl 85.0` $arrow$ `7.24`). Under 3:1 SWA, `mhc_swa` alone avoids collapse (`1.59`, `ppl 4.89`) and outperforms `mst_v2_swa` at 3×–4× OOD (`1.75`, $t = +4.46$). *(B)* Exact repeat-copy ($2 times 1536$, 60 seqs): `mst_v2_full` improves 2nd-copy recall ($1.865$ vs. $1.912$, $t = -2.23$), whereas `mst_v2_swa` regresses on 2nd-copy ($1.997$ vs. $1.880$, $t = +3.19$) despite beating `mhc_swa` on 1st-copy ($2.395$ vs. $2.404$).],
)

The sign flip in Figure 4B points to a concrete bottleneck:
- Under *Full Attention*, `mst_v2_full` improved 2nd-copy loss by $-0.047$ nats ($t = -2.23$) and stabilized 8k and 16k RoPE extrapolation (`12k–16k`: `ppl 7.24` vs. `85.0`, winning 12/12 docs, $t = -14.83$).
- Under *3:1 SWA*, `mhc_swa3to1` avoids 16k collapse on its own (9/12 layers only attend within $< 512$ tokens, keeping RoPE offsets in-distribution), ties `mst_v2_swa3to1` at 8k (`6k–8k`: `1.6253` vs. `1.6272`, $t = +0.41$), beats it at `12k–16k` (`1.586` vs. `1.750`), and beats it on exact 1,536-token copy (`1.880` vs. `1.997`, $+0.116$ nats, $t = +3.19$).

*Hypothesis:* In 3:1 SWA, only *three layers* (`L3, L7, L11`) have global attention capable of copying an exact token from 1,536 positions back, and `L3` simultaneously carries the *most slow diagonal gating in the network* (`489/768` channels with `hl > 50`, `392` with `hl > 100`, Figure 3A). A diagonal vector EMA works well for dense semantic and syntactic state over `0–1024` tokens (explaining the $-0.0050$ general val gain across domains), but cannot store high-rank exact key-value pairs across 1,536 tokens. Putting heavy temporal smoothing directly on one of the three global-attention layers likely blurs induction-head lookup.

= Limitations & Open Questions

*Limitations:* All runs are at *125M parameters*, *2.0B tokens*, and *one seed per cell* (though `mst_v2_swa3to1` wins 31/31 evals with paired $t = -17.31$ across 9.81M validation tokens). Attention layers did not use document-level EOT masking; while controlled across the 2×2 interaction, adding doc-masked `flex_attention` to both baselines is a useful control. We also did not use QK-Norm, which likely would have prevented `mst_v2_full`'s step-15,150 spike.

Four follow-ups we are considering:
1. *Decouple temporal gating from global-attention layers:* Keep all 4 streams symmetrical, but place temporal gating *only* on local SWA layers (leaving `L3, L7, L11` pure global attention) to test whether exact `2×1536` copying recovers while keeping the $-0.0050$ nat perplexity gain.
2. *Pure local SWA ($W=512$ everywhere, 0 global layers):* Test multi-timescale residual streams when recurrence is the *only* pathway beyond 512 tokens.
3. *Lower `gate_rank` (`64 -> 16`):* Keep stream symmetry while reclaiming ≈1.5M MLP parameters (`d_ff` back near `2048`).
4. *Higher-rank recurrent state (e.g., Gated DeltaNet) inside the mHC streams:* Test whether replacing the diagonal vector EMA with a matrix-valued delta-rule state fixes the `2048–4096` tapering and `2×1536` exact-copy regression while keeping the shared-backbone mHC structure.

#v(3pt)
#line(length: 100%, stroke: 0.5pt + rgb("#CBD5E1"))
#text(font: ("Segoe UI", "Arial"), size: 7.9pt, fill: rgb("#64748B"))[
  *Reproducibility:* Source code, Triton kernels, and evaluation scripts (`scripts/eval_suite.py`, `scripts/analyze_logs.py`, `scripts/generate_figures.py`) are in the repository. The experiment was run on commit `0150153`. All checkpoints and logs are archived on Hugging Face Hub (`justinli34/mst-runs`) and trained on `justinli34/mst-data/mix-5b`.
]
