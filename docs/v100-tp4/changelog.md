## 356c21bc  wip: V100 TP4 QPN decode port (2026-11-16/17)

- nvfp4/q8/q4 QPN decode GEMM (volta m8n8k4, fp32 partial output)
- load-time prepack + packed schedule (NINFER_QPN_PREPACK)
- tp_nccl branch (NINFER_TP_NCCL, measured -10%, keep disabled)
- CMake NCCL find/link (NINFER_HAVE_NCCL)
- best config: 105.9 tok/s / 24.4 ms per round (target <=13.5)

## 6ec44b7c  wip: one-kernel push all-reduce exchange on V100 TP4 (NINFER_TP_PUSH_AR)

The decode exchange is one kernel per rank instead of publish -> cross-device
event waits -> a second reduce kernel: every rank stores its partial into the
column it owns in every other rank's mailbox with 16-byte volatile posted
stores, then polls the columns the others own in its own mailbox (a pack still
carrying the constructor's 0x7f sentinel has not arrived: the data is its own
arrival mark, so there is no flag and no fence), adds the partials in rank
order into the residual and rounds once, and clears what it read. The parity is
the exchange's slot, which the protocol already alternates two exchanges apart
behind a full barrier. Ported from the local fork's push_ar.

  -2.9% ms/round in the graph configuration (23.98 -> 23.28); the outputs are
  byte-identical to the previous path (numerics verification: 3 prompts x greedy
  160 tokens, full message JSON incl. reasoning_content, 3021 B).
  NINFER_TP_PUSH_AR=0 restores the measured bands' whole peer-read reduce.

Also: NINFER_TP_WORDS_BYTES (the Words/polling form's capacity, 32 KiB by
default; raising it to 100 KiB makes the decode exchanges poll, worth +1.8%,
not enabled), NINFER_TP_MEASURE_LOG (the whole timing matrix at startup), the
lm_head gather's three joined.wait's moved out of the per-rank loop, and the
sampler readback waiting on an event instead of the whole stream.

See the local Phase B handoff notes for what is left: the
remaining gap to the fork is kernel time, not synchronization -- the fork
issues 4.07 QPN GEMMs per layer where this engine issues 8.16.

## 3259f573  perf(qpn): one launch for a layer's q/k/v/z shards (NINFER_QPN_GROUPED)

A decode-width part projection launched one narrow QPN kernel per shard. Those
shards share their activation, their k and (below t=9) one schedule, so a CTA
only needs to know which shard it writes: the new Nvfp4QpnGroupList resolves
that from first_block and the single-shape body runs unchanged, which keeps
every value bit-identical. The grouped launch also writes each part straight
into its own rows of its own strided destination, so the three per-layer
workspace blocks and their cudaMemcpy2DAsync copies are gone.

Measured on 4x V100-SXM2 TP4, graph on, same prompt, 4 runs per arm, outputs
byte-identical (3 prompts, 160 greedy tokens, full message JSON):
  104.4 -> 122.8 tok/s wall best (+17.6%).

k=1536 (o_proj) also moves from SPLITK 16 to 8: scale_tiles is 24, so sixteen
warps gave stq=1 with the last warp taking nine chunks. +1.2% on its own.

## 42d7ead7  qpn: keep the k=1536 eight-warp schedule opt-in (NINFER_QPN_SHORT_K)

Eight warps divide that shape's 24 scale tiles evenly where sixteen give one
chunk to fifteen warps and nine to the last, and an early ungrouped A/B read
+1.2%. Re-measured after the grouped launch landed it is 20.20 against 20.03
ms/round, so it is no longer a win and stays off by default -- which is also
the right default because a different K split sums in a different order: four
160-token prompts diverge on two against the previous schedule. The default
path is byte-identical to the pre-grouping binary.

## ac2823ca  qpn: leave the Q8/Q4 decode widths on the QPN route, add NINFER_QPN_Q48 to measure it

The production fork splits the two duties -- a QPN kernel for the output head,
a rowsplit SIMT one for the draft module -- so the choice was worth measuring:
with NINFER_QPN_Q48=0 (rowsplit SIMT) the round is 20.19 ms against 20.02 on the
QPN route, i.e. the QPN route is the right one for both here. The switch stays
as a one-line way to re-run that comparison.

## e51810fd  perf(qpn): one launch for the FFN gate/up pair (NINFER_QPN_PAIR_GROUPED)

A tensor-parallel rank holds gate and up as two prepacked NVFP4 parents of one geometry (the loader
packs them since 2026-11-17), and the packed launcher table sends both to the same instantiation, so
a layer costs two launches where the production fork pays one: 2 x 27.17 us/层 = 3.50 ms/轮 at 128.79
launches/轮 (nsys_g21_graph, dev0), against fork's 1 x 37.15 us.

This gives the prepacked main loop the grouped treatment the native narrow schedule already has: a
CTA resolves which part it belongs to from `first_block` in a small parameter table, then runs the
single-shape body with that part's weight base, row count and destination. No new main loop, and the
per-part arithmetic is the single-shape arithmetic bit for bit.

- `Nvfp4QpnGroup::out` becomes `void*`: the native grouped launch carries a BF16 plane, this pair an
  FP32 one, and `nvfp4_qpn_group_rebind` casts it back through the policy's own data type (only the
  two whole-plane policies take a part list; every other policy is untouched).
- `nvfp4_volta_qpn_prepacked_kernel` grows a defaulted, empty `Nvfp4QpnGroupList`; every existing
  call site keeps passing an empty list, and the body only swaps `blockIdx.x` for `part_block`
  (tile base, epilogue column, column output).
- `launch_nvfp4_qpn_grouped_prepacked_schedule` instantiates only the two table entries whose
  single-shape instantiation is unique -- (4352,5120)/(5120,1536|4352) -> <1,16,1> streaming + 4x
  group unroll, and (k=5120,n<=1536) -> <1,16,2> -- so a grouped launch always runs exactly the
  instantiation each part's own launch would have (same SPLITK/NACC/unroll => same FP32 K reduction
  order). It declines when NINFER_TP4_QPN_STREAM=0 or a k=1536 SHORT_K table entry would differ.
- `nvfp4_volta_qpn_project_fp32_pair` groups two prepacked parents of one n/k into one launch
  (grid = 2 * n/32 = 272): each writes its own FP32 plane through its own rows.
- `linear_swiglu`'s two-parent form tries the grouped pair entry when both parents are prepacked,
  and otherwise runs its two linear() calls exactly as before.
- `NINFER_QPN_PAIR_GROUPED`: default OFF (`1` enables). Same-binary A/B switch.

The SwiGLU combine stays the caller's separate silu_mul launch: gate's tiles and up's tiles are
different CTAs of this launch, so a CTA cannot read the other's output. The two FP32 planes this
entry writes are the ones the two linear() calls would have filled, unrounded, so silu_mul reads
what it read before -- the output is byte-identical, not merely close.

Expected: -0.5..-0.9 ms/轮 (25.06 MB from 272 CTAs over 80 SMs at 550-620 GB/s = 40-45 us, against
the two 136-CTA launches' 53.6 us; the launch floor is one instead of two). Acceptance: prepacked
grid=136 count 128.79 -> 64.0/轮 and a new grid=272 at 64.0/轮, verify_numerics byte-identical.

Scope note: `src/ops/wrapper/linear_swiglu.cpp` is the one call site outside ops/linear*/ (approved
by the lead); its +6 lines are the predicate + the grouped call, and the fallback is the two
unchanged linear() calls.

## 001a8280  fix(qpn): rebind keeps the output policy's pointer type (trunk build fix for 5c16807e)


## a444da0e  perf(qpn): load-time prepack for the input projections' four pieces (NINFER_QPN_PREPACK_INPUTS)

The grouped launch over a layer's q/k/v/z pieces runs the *native* main loop, and at nsys that is
273 GB/s on n=4096/k=5120 against 518 GB/s for the production fork's packed one on the same shape
(the fork's pieces are pre-permuted). The gap is the layout, not the grid: the packed order reads
256 contiguous bytes per (32-row tile, k/16 group, lane) instead of a 2560-byte row stride, and its
main loop needs no activation PRMTs. Expected -0.9 ms/轮 on the 48 GDN layers plus -0.3 on the 16
attention ones (11.8 MB at 477 GB/s == the engine's own packed rate for the down projection, against
43.2/39.2 us today), and it changes no arithmetic: same SPLITK=16 and NACC=2 as the native launch, and
the packed order is the same relabelling of the reduction the shipped prepack already relies on.

- `parameters.cpp`: the load-time prepack is split into the view-gated `prepack_qpn_weight` (every
  existing call site unchanged) and an object-level `prepack_qpn_weight_object`, so a projection
  piece -- which has no single `WeightView` of its own here -- can take the same permute. New
  `NINFER_QPN_PREPACK_INPUTS` (default OFF) plus `prepack_qpn_input_projection`, called for the
  attention and GDN input projections only. All or none: a group that mixed orders could not take the
  grouped launch at all. The int8 family keeps the native plane (it reads the native order).
- `nvfp4_volta_qpn_gemm.{cuh,cu}`: the grouped entry now runs a group whose parts are all prepacked
  through the packed main loop (`nvfp4_qpn_group_order` decides, one order per group). The packed
  grouped launcher additionally requires every part to land on the same launcher-table family
  (`nvfp4_qpn_grouped_prepacked_family`: 1 = <1,16,1> streaming + 4x unroll, 2 = the narrow
  <1,16,2>), so one launch is one instantiation and each part keeps its single-shape reduction tree.

Why no row-offset renormalisation: a piece is not a view into a shared parent. `native_weight`
already refuses a partial NVFP4 view (weight_view.cpp's is_complete_weight gate), so each piece is a
complete device object whose qdata/scales start at its own plane -- its packed planes therefore still
start at row 0 of a 128-row scale tile, which is exactly the property the 128-row swizzle needs. No
`row_off % 128` arithmetic exists here, and nothing else reads those bytes.

Expected: -1.17 ms/轮 ceiling (trace-analyst's same-shape fork comparison: 43.18/39.16 us native
against 22.77/20.04 us packed). Acceptance: the grouped native launches' mean us drops; decode
output byte-identical (same SPLITK/NACC); TTFT watched at long-512 -- the packed plane makes the
prefill widths (T>32) take sm70_project.cu's chunked-QPN `packed_project` fallback instead of the
native dequantise route, which is this change's one real risk.

parameters.cpp changed ranges (for the lead's merge with the MTP/Q8 work): 51-57 (comment + the
object-level split), 80-82 (`prepack_qpn_weight` wrapper), 87-119 (`NINFER_QPN_PREPACK_INPUTS` + the
input-projection hook), 538 and 560 (the two call sites). Nothing else in that file moves.

## a89937e5  q8: prepack the vocabulary shard into the QPN decode lane order at load (NINFER_Q8_PREPACK)

The 27B output head reads 179 MB once per round at 263 GB/s (681.2 us), against the
production fork's 474.6 us on the same card, grid (1940,1,1) and block 128. The kernel is
the same one -- this tree's q8_volta_qpn_gemm is the byte-verified port of the fork's
w8_volta_qpn_gemm -- and the fork's remaining 1.44x is entirely the weight plane's global
address order: the row-split main loop has each lane stream one whole weight row, so a
warp's 32 lanes touch 32 distinct 128-byte records per load instruction. The fork permutes
the plane at load into [tile32][k-slice][lane], where a warp's load is 256 contiguous bytes,
and then runs a kernel that is otherwise the same.

Ported from the fork's w8_prepack_sm70.cu: the same permutation, the same split-4 loop, the
same magic-number decode, and the same four contiguous k-group partitions summed in the same
w0..w3 order. Nothing about the arithmetic changes -- only which global address each lane
reads -- so a prepacked weight is bit-identical to the row-split route. Differences from the
fork's file: the destination is this tree's output policy (ops/common/volta_qpn_output.cuh)
so the FP32 logits plane the head writes here is covered as well as BF16, the fork's private
FP16 activation image is not ported (it needs a workspace this entry point does not carry,
and the coalescing is what the speedup is made of), and the fork's MTP-only GEMV forms are
deliberately not ported: they reduce k with a different number of warps, i.e. they change the
FP32 summation association, and this port is gated on being bit-identical.

Routing: a prepacked weight is not `dequantizable`, so it never reaches the sm70 route; it
lands in q8_dispatch, which gains the one branch that reads Permuted layout and tiles the
token axis at eight rows, so prompt widths are served too (one weight re-read per chunk).

Scope: NINFER_Q8_PREPACK is off by default and separate from NINFER_QPN_PREPACK so the two
formats can be attributed independently. `1`/`head` covers the vocabulary shard alone, the
fork's proven scope (its NINFER_TP4_W8_PREPACK defaults to `head` and its `mtp`/`all`
settings are documented as wrong because their prefill route reads the native order); `mtp`
is kept for the follow-up measurement. parameters.cpp applies it at load from the same
hook that packs NVFP4, gated on the view being a complete weight or a single contiguous row
range (this artifact stores whole tensors and each rank views its own rows), and prints one
line saying whether it applied.

Expected: -0.21 ms/round (head 681.2 -> ~475 us). Default path unchanged: the knob is off,
so no allocation, no sync and no layout change happens.

## a14f05dc  mtp: split the packed attention input at the rank's own row geometry (tp1/tp2/tp4)

The packed MTP attention-input bank is the parent's [14336, 5120] rows split over the tensor
parallel degree, but both the split kernel and its wrapper validation were written for tp1:
kMtpAttnRows/kMtpQRows/kMtpKvRows were 14336/6144/1024 and the wrapper required attn_in
[14336, T] with 24 query/gate and 4 key/value heads. At tp4 the rank's bank is 3584 rows and
its destinations are 1536/256 rows, so anything that handed this op a shard would have read
4x past the bank and written 4x past q/k/gate/v. Nothing reaches it today -- the dense MTP
path projects query/key/gate/value as four separate linears -- which is why the latent
mismatch has not fired, and it is the prerequisite for the next commit.

Ported from the fork (src/ops/launcher/mtp_pack.cu there): the kernel is templated on
<AttnRows, QRows, KvRows> with a static_assert that the bank is the four row blocks in query,
key, gate, value order, and the launcher picks the arm from attn_in.ne[0] -- 3584 / 7168 /
14336 for tp4 / tp2 / tp1. The wrapper derives the expected head counts from the same row
count (6|1, 12|2, 24|4) so a mis-wired bank throws instead of splitting with another arm's
map. Pure indexing: for any given bank the values written are the ones the previous single
arm wrote at tp1, element for element.

No behavior change on its own: every caller today passes a 14336-row bank (tp1 arm) or does
not call this op at all.

## 5869cb9e  mtp: fuse the rank's four attention-input shards into one projection (NINFER_MTP_ATTN_IN_FUSED)

Each MTP draft/verify step issues a 9-launch GEMM sequence where the production fork issues 5.
Four of those nine are the MTP module's attention input projection, one per shard:
query n=1536 (61.8 us), key n=256 (54.1), gate n=1536 (54.6), value n=256 (53.8) -- 224 us
per step, twice what the fork spends on the same projection (one n=3584 launch, 107.9 us at
T=5, then its 2 us split). The two n=256 launches move 1.4 MB each and still cost 54 us:
they are eight CTAs on eighty SMs, i.e. launch floor.

The artifact stores one bank, mtp/layer/attention/query_key_gate_value [14336, 5120]; a rank
projects its own heads' rows, so the four shards are row ranges of it and mtp.cpp's packed
branch -- "one ops::linear plus mtp_split_attn_in" -- already exists for exactly this shape.
It is taken whenever MtpProjectionParameters::packed carries a real plane, which nothing built
for these weight formats.

This commit builds it: the rank's four shards concatenated, in the order the split kernel
reads them (query, key, gate, value), into one RowSplit Q8 plane at load. Both planes are
row-major with a row pitch of exactly k code bytes and k/32 scale words, so each shard is one
contiguous copy. `rows` is kept: `unpacked()` in mtp.cpp is false once packed has a plane, so
the packed branch wins, while the workspace sizing and the divided path still read rows.

Bit-identical: every output row is still the dot product of that same weight row with the same
k-ordered activation, computed by the same QPN kernel, and mtp_split_attn_in is a pure copy.
No reduction order, no rounding and no destination boundary changes.

Knob NINFER_MTP_ATTN_IN_FUSED, off by default (no allocation, no geometry change without it).
Expected -0.58 ms/round: 4 launches -> 1 in each of the four MTP steps. The split at the
rank's own geometry is the previous commit; the fused plane is 19.5 MB, allocated once at load
and never freed (Weight is a non-owning view, the model outlives every caller).

## 7392d6fd  tp: read a divided head's rows over peer access (NINFER_TP_PEER_HEAD)

A tensor-parallel decode round moves each peer's share of the vocabulary head
to rank 0 through a StageLink's host staging: a peer D2H into a pinned host
slot, then rank 0's H2D, in `kLinkPipelineDepth = 4` pieces. At T=5 with a
5-column verification the share is 62,080 x 5 FP32 = 1,241,600 B, so every
round pays 3 peers x 4 pieces of 310,400 B -- 3.68 MB across PCIe twice,
0.688 ms of serialized H2D on rank 0's stream plus 0.158 ms for the four
draft steps' 65,536 B shards (measured on nsys_g21_graph, 325 rounds). The
same box reads 1 MiB from a peer in 36-62 us (25-30 GB/s) with the exchange
the layers already use, which is what this change takes.

Behind NINFER_TP_PEER_HEAD (off by default):

* each rank keeps its share of a divided head in a device buffer of its own,
  one per head slot, and publishes it with the head link's existing fence --
  the link now carries 8 bytes instead of the share, so the protocol, the
  2-slot alternation and its capture legality are unchanged;
* rank 0 waits for that fence on the same link and copies the rows straight
  out of the peer's memory into the logits with `tensor_parallel_peer_place`.
  A kernel is capturable where `cudaMemcpyPeerAsync` is not, and its reads are
  the same volatile 16-byte accesses the push exchange polls mailboxes with:
  the peer's buffer is reused by the next exchange of the same slot, so a
  cached line would be a stale row;
* a rank pair without peer access, a share or pitch that does not divide by 16,
  a capture reached before the shard buffers exist, and the knob's absence all
  keep the staged path, unchanged.

No arithmetic changes: the rows are copied byte for byte into the same place.

See the local Phase B r3-tail notes.

## 412e9474  gdn: NINFER_GDN_WIDE_TILE, one CTA per head at decode widths

At tokens <= 8 the gating launch picks <T=2, Threads=512>, so grid.y =
ceil(tokens/2) = 3 and each head's a/b weights (983 KB per layer) are read
once per tile block. A single 8-token tile covers every decode token, so the
weights are read once a layer.

Tile only says how many tokens a CTA walks: each token keeps its own aa/bb/ss
accumulator, and the per-token reduction (warp_reduce_sum over the D chunks,
then the fixed [3][t][warps] combine) does not depend on Tile, so the
arithmetic is bit-identical. Threads stays 512 because it is what the
reduction order does depend on. Off by default; the value is the tile to scan
with (4 or 8).

## abb651db  Revert "perf(qpn): load-time prepack for the input projections' four pieces (NINFER_QPN_PREPACK_INPUTS)"

This reverts commit 80c200ffecc1924a2cca05df4ff900173fc989e3.

## 25f9dc4a  tp: store a divided head's rows into rank 0 over the link (NINFER_TP_PEER_HEAD, peer-write)

Replaces the peer-read placement (c1972f19): this machine's only proven
peer path is peer-write (push_ar). Payload is the GEMM epilogue storing a
shard straight into rank 0's ring slot; rank 0 waits on the 8-byte fence and
places locally (~2 us D2D). peer access absent -> staged path unchanged.

## b0fce2fb  qpn: the grouped shard launch's eight-warp schedule behind NINFER_QPN_GROUPED_8W

A numerics-option patch, OFF by default, for one measurement -- not a free win.

Same shape (n=4096/3584, k=5120), the production fork's grouped launch is <1,8,2> at ~1.9x this
engine's <1,16,2> grouped launch. The weight order was ruled out first: a packed-order grouped launch
(H2, since reverted) measured no change at all, and NACC has no occupancy headroom (cuobjdump: the
sixteen-warp kernel is exactly 64 registers, so 2 CTAs/SM; NACC=1 only reaches 62). What is left is
the block/CTA geometry: <1,8,2> is 256 threads at the same 64 registers, i.e. 4 CTAs/SM -- the same
32 warps per SM, but twice the independent memory streams.

NINFER_QPN_GROUPED_8W=1 swaps that one instantiation for its eight-warp sibling for the whole group,
never a mix: one launch runs one schedule. Every other launch in the engine keeps its table entry,
so this can only affect the native grouped shard path (`qpn/k/v/z`, k=5120, n<=1536, decode widths);
`NINFER_QPN_GROUPED=0` leaves nothing for it to act on, and the k=1536 short-k entry never reaches
this path.

It repartitions the 80 scale chunks of a k=5120 shard ten to a warp instead of five, so the cross-warp
FP32 K reduction sums different partials in a different order: the output is NOT byte-identical by
construction. Acceptance is an e2e A/B plus verify_numerics on the same binary, i.e. a numerics
decision for the project owner, not a default flip.

## 875e2287  Revert "qpn: the grouped shard launch's eight-warp schedule behind NINFER_QPN_GROUPED_8W"

This reverts commit 01bfdaa92b6cd2559715072032dbc1e5509c30f9.

## 7ccb069a  tp: bisect the peer head path's store, read-back and fence (NINFER_TP_PEER_HEAD)

The full path still crashes the engine at startup with cudaErrorIllegalAddress,
in either direction of the transfer (rank 0 reading the peers' rows, and the
peers storing into rank 0's memory), so the cut has to be finer than "peer
read or peer write". One build now carries four arms, selectable at start:

  0 (unset)  the staged host path, unchanged;
  1          the full path;
  2          the peers store their rows into rank 0's memory, rank 0 never
             reads them back -- the store alone;
  3          no store and no read-back: the peers keep their rows and the head
             link carries only its 8-byte fence -- the fence and the slot
             dance alone;
  4          the rows reach rank 0's buffer by a device-to-device copy on the
             computing rank instead of by the projection's own stores, and rank
             0 copies them back out -- the buffer and the copy path, with the
             projection's epilogue out of it.

Arms 2, 3 and 4 read stale rows, so they are startup tests, not measurements.
The shard buffers are also sized to sixteen columns now and allocated once, so
no capture can ever meet a cudaMalloc, and the one line the knob prints names
the arm it took.

See the local Phase B r3-tail notes section 3.35.

## 27b06743  mtp: run the stem's input projection on every rank (NINFER_MTP_FC_PARALLEL)

The draft step's serial chain on rank 0 is stem prep (23 us) -> fc GEMM (186 us, n=5120 x k=10240
replicated weight, 55.7 MB) -> link (66 us), and the three peer ranks sit idle from the round's
anchor until the stem output lands at 278 us (g21 trace, dev0 vs dev1, same anchor). StageLink has
no peer transport -- core/stage_link.h offers StagedHost or Local only -- so the 51 KB stem output
costs a D2H + H2D per peer: the trace shows 3 x (10.7 us D2H + 7.6 us H2D) plus fences inside that
66 us window.

This splits the stem where its two halves have different inputs. Rank 0 keeps the half that needs
the token embedding table (embed -> rmsnorm x2 -> mtp_pack_fc_input) and broadcasts the packed
input [2*hidden, T] (102 KB at T=5) BEFORE its own GEMM; every rank then runs the fc with its own
copy of the weight, so the peers' GEMMs overlap the broadcast instead of queueing behind it.
mtp_divided_layer then stops sending the stem output, because each rank computed its own.

Byte-identical: every rank multiplies the same `fc_in` by the same weight bytes with the same
kernel, so each rank's residual is the value rank 0 produced before. No reduction order, no
rounding and no destination boundary changes.

The weight lives on rank 0 only -- load.cpp's head_stage_bytes counts every MTP parameter into
stage 0 and moves only the FFN and attention to `divided` -- so the knob replicates its two planes
through host memory once (+55.7 MB per peer rank). Host staging rather than cudaMemcpyPeer is
deliberate: it needs no peer access and can only ever fall back, never fault.

Falls back to today's rank-0 stem + broadcast silently when: the knob is off; there is no
tensor-parallel runtime; the rank count does not match the links/shares; the caller supplies an
embedding (the multimodal bridge's composed column exists on rank 0 only); T exceeds the 16-column
stem buffer or the fc_in payload does not fit a forward-link slot; a plane copy fails; the weight
is not the row-split Q8 this module can copy; or the first call is inside a stream capture (the
replication allocates and copies through the host, which capture forbids -- it publishes on the
first call that is not being captured). Each fallback is silent except one line naming the reason.

Expected -0.15 ms/round: the broadcast does not disappear, it doubles (51 KB -> 102 KB) and is
absorbed by the GEMMs; the peers move from ~278 us of idling to ~54 us of link plus their own
186 us GEMM.

## 8f638c6a  perf(qpn): one FP16 activation image for the grouped shard launch (NINFER_QPN_GROUPED_PRECAST)

The grouped q/k/v/z launch converts the same activation image to FP16 in every CTA -- at
kColsPerCta=32 that is 128 CTAs re-converting one 51 KB picture, and cvt.rn.f16.f32 is a
quarter-rate pipe on Volta (16/SM/cycle): ~5,120 cvt warp-instructions per CTA, ~15 us of the
43.2 us launch. The production fork does not pay that: it converts once
(nvfp4_volta_qpn_cast_activation, 3 casts a layer) and runs the kernel's __half arm.

This is the port's own precast path, which this tree already carries and never wired: the cast
kernel, `launch_nvfp4_volta_qpn_with_precast_output`, the width gate and the workspace footprint are
all in nvfp4_volta_qpn_precast.h / nvfp4_volta_qpn_gemm.cuh, with zero call sites in either this
branch or trunk. The grouped launch is the call site it was written for (its gate names exactly the
3584/4096 totals a group spans), so wiring it is the whole change.

BIT-IDENTICAL, not merely close. The cast is `__float2half_rn(__bfloat162float(v))`; the bf16 arm
the grouped launch runs today converts with `__float2half(__bfloat162float(v))`, and
`__float2half` and `__float2half_rn` are the same function in cuda_fp16.hpp:546/563 -- the same
`cvt.rn.f16.f32` on device. The image therefore holds the bytes the kernel would have computed for
itself, and the FP16 arm reads the same elements at the same addresses (`x + row * k + kbase`, the
arena image being 256-byte aligned and every kbase a multiple of 16 halves).

- `nvfp4_volta_qpn_project_grouped` takes an optional workspace (defaulted, so the old callers are
  unchanged): with NINFER_QPN_GROUPED_PRECAST=1, a null-checked workspace, k=5120 and a width inside
  the port's gate (T 4..6, NINFER_TP4_QPN_PRECAST_WIDE=1 extends to 10) it allocates the [k, t] FP16
  image from that arena, casts once, and runs the group's __half arm; everything else keeps the bf16
  arm exactly as before.
- `nvfp4_volta_qpn_grouped_precast_bytes` reports that image (0 when the switch is off), and
  `project_parts_workspace_bytes` folds it in -- the grouped path holds the image instead of a
  part's block, so the larger of the two is the peak either path needs.
- `NINFER_QPN_GROUPED_PRECAST`: default OFF, same-binary A/B switch.

Expected -0.8..-1.2 ms/轮: 39.2 us (attention group) and 43.2 us (GDN group) are the fork's 20.0 and
22.8 at the same n/k, and this port's own note measured the same 3584x5120 shape at 36.1 us before
the precast path against 18.9 after. Acceptance: verify_numerics byte-identical, plus the grouped
launches' mean us in nsys. Second phase (the same cast for down and o_proj, as fork's 3 casts a
layer) needs the workspace threaded through project_for and is deliberately not in this change.

## 3dfab500  q8: group a layer's Q8 part projections into one launch (NINFER_Q8_GROUPED)

A dense MTP module's attention input is one [14336, 5120] bank; a tensor-parallel rank projects
its own heads' rows of it, so `project_parts` issues one QPN launch per shard. At tp4 that is four
launches per draft step -- query n=1536 (61.8 us), key n=256 (54.1), gate n=1536 (54.6), value
n=256 (53.8), 224 us -- and the two n=256 launches move 1.4 MB each: they are eight CTAs on eighty
SMs, i.e. launch floor. The production fork spends 107.9 us on the same projection because it is
one launch of n=3584, and the tile-level grouping that got the NVFP4 shards there
(Nvfp4QpnGroupList in nvfp4_volta_qpn_gemm.cuh) is the mechanism this commit brings to Q8.

The kernel gains the NVFP4 sibling's shape: a `Q8QpnGroupList` of up to eight parts, each carrying
its own planes, its own destination and the prefix sum of the earlier parts' ceil(n/32) blocks. A
CTA resolves its part by comparing blockIdx.x against those sums and then uses `part_block` where
it used blockIdx.x -- the loop, the four-warp k split, the epilogue and its w=0..3 sum are
untouched, so every part's outputs are the values its own launch writes.

Host side: `v100_qpn_q48_project_grouped` (q58_qpn_launch.cu) admits only parts the per-part loop
would itself have taken -- the single-shape route's own `v100_qpn_q48_supported`, one shared k, one
padded group count, one layout -- and returns false otherwise, leaving the caller's loop intact.
`project_parts` (part_projection.cpp) builds the list when every part is its destination's whole
width at a BF16 decode width and the knob is on; gdn_input_proj shares that function, so a Q8
artifact's GDN shards cross in one launch too.

Knob NINFER_Q8_GROUPED, off by default; a non-grouped build path and every other format are
untouched (the extra kernel argument defaults to an empty list, the single-shape launches never
retarget their policy). Expected -0.58 ms/round at four draft steps.

## 5b8ec855  tp: move a divided head's rows with the push exchange's own stores (NINFER_TP_PEER_HEAD)

The bisect settled where the fault is: with the head link carrying only its fence
(mode 3) the engine starts, and with each rank's projection storing its rows
straight into rank 0's device memory (mode 2) it faults. So the rows may not go
through a projection's epilogue stores to a mapped peer address, while a kernel's
volatile 16-byte stores to one -- the path the push exchange publishes every
partial of every layer with, inside the same captured graph -- is what this change
uses instead.

Mode 1 is now that path: each rank projects its share of the head into its own
memory, `tensor_parallel_peer_store` copies the rows into rank 0's buffer with
`st.volatile.global.v4.b32`, the head link carries the fence that orders them,
and rank 0 copies the rows out of its own memory into the logits with the same 2-D
copy the staged path used. One more local pass than mode 2 on each peer, and the
only cross-link write is the one proven in production.

The arms the startup bisect keeps: 2 the epilogue-store form that faults, 3 the
fence alone, 4 the rows moved by cudaMemcpyAsync instead of a kernel, 5 an alias of
1. Off by default; a rank pair without peer access in both directions, a shard
whose rows are not whole 16-byte packs, and a capture that meets a slot the eager
pass did not fill all keep the staged path.

See the local Phase B r3-tail notes.

## f36ebb54  perf(qpn): one FP16 activation image for the wide decode projections (NINFER_QPN_WIDE_PRECAST)

Same conversion, same places: down (n=5120, k=4352) and o_proj/out_proj (n=5120, k=1536 or 3072)
contract the whole k in every CTA, so each of the 160 CTAs converts the same activation image again
inside the main loop. The grouped shard path stopped paying that in the previous change (-0.29 ms/轮,
byte-identical); this is the same treatment for the wide shapes, which the port's own gate already
names (nvfp4_volta_qpn_precast.h).

BIT-IDENTICAL by the same argument: the image is `__float2half_rn(__bfloat162float(v))`, the function
the bf16 arm calls (cuda_fp16.hpp:546/563 are one implementation, `cvt.rn.f16.f32` on device), so the
fp16 arm reads the bytes the kernel would have computed. Deliberately NOT `sm70`'s
`convert_activation`/`bf16x2_to_f16x2`, which saturates beyond FP16 for the sm70 route's own
epilogue -- that plane is a different object with different values, and the Activation now carries
both.

- `nvfp4_volta_qpn_project_direct_fp16` / `..._fp32_fp16`: the two bf16 direct entries over an FP16
  image (bf16 out, and the FP32 partial with the same push contract).
- `Activation::qpn_fp16` (the one header line this change needs -- it is the declaration companion of
  sm70_project.cu): the image prepare() builds when the switch is on and the geometry is in the gate.
  `prepare()` allocates it from the same arena, `workspace_bytes()` accounts for it, and project_for()
  prefers it over `x.bf16` in both QPN destinations.
- `NINFER_QPN_WIDE_PRECAST`: default OFF, same-binary A/B switch, independent of
  NINFER_QPN_GROUPED_PRECAST so the two widths' attribution stays separate. The footprint and the
  shape gate both answer through the port's read-once switch, so the arena can never be sized without
  the plane prepare() then allocates (`nvfp4_volta_qpn_precast_enabled()` is required by both).

Expected -0.4..-0.6 ms/轮: the grouped change measured a ~6 us cost per launch for the in-kernel
conversion (0.29 ms over 64 launches, plus the 1.5 us cast it added back), and the same per-CTA
conversion count applies here -- two launches a layer, against two 1.5 us casts, so ~9 us a layer.
down measures 26.25 us (23% conversion), o_proj 13.99 us (43%). Acceptance: verify_numerics
byte-identical plus an e2e A/B at T=5.

## d57bd74e  mtp: replicate a prepacked fc weight too (NINFER_MTP_FC_PARALLEL)

The B2 gate required QuantLayout::RowSplit and so refused every configuration that also turns on
NINFER_Q8_PREPACK=mtp: that knob permutes the MTP projections at load and leaves them at
VoltaQpnPrepacked, which made the replication decline with "not a row-split plane" and the whole
feature fall back silently (the A/B measured 0.00 with six such lines in the log).

The copy is byte-level, and the two layouts are the same size with the same bytes -- core/weight.h
on VoltaQpnPrepacked: "RowSplit's bytes, permuted so that the code records of kRowSplitPanelRows
consecutive rows for one k-group are contiguous. Same size, same bytes, same scales". The clone
inherits the layout, so each rank's project() takes the same prepacked kernel rank 0 takes. Also
refuse a weight that carries a high plane, which the copy would silently drop.

Expected -0.15 ms/round, unchanged from the original B2 estimate.

## 36b6af74  tp: name the peer head path's buffers and add the last two bisect arms (NINFER_TP_PEER_HEAD)

The path still faults on this machine, at the first `project_head` call of the
warm-up, in all three forms tried (rank 0 reading a peer's share, a projection
storing into rank 0's memory, and a kernel's volatile 16-byte stores of rows
already computed locally, all fenced by the head link). This is the one commit
that narrows it instead of adding a form:

* `peer_head_trace` prints, for the first calls, the device each side runs on,
  the buffer's address, and what `cudaPointerGetAttributes` says about it
  (device and memory type) -- before the kernel that faults, so the next attempt
  starts from attributes rather than from a CUDA error;
* the eager pre-allocation now always puts the shard buffer on rank 0's device.
  It used to do so only for the full path, which silently left the epilogue-store
  and copy arms writing a *peer's own* memory and made them weaker evidence;
* two arms join the set: 6 stores nothing at all and still reads rank 0's buffer
  back (does allocating on one rank from another's device and reading it fault?),
  and 7 stores a single 16-byte pack (does the peer store itself fault?);
* the whole knob is marked as known to fault here, in the code and in the log
  line, so nobody enables it expecting it to work.

See the local Phase B r3-tail notes.

## 657dca51  perf(qpn): make the four measured launch/precast wins the default path

All four were A/B'd in their own window and passed verify_numerics byte-identically:
  NINFER_QPN_PAIR_GROUPED   -0.25 ms/round  (W1)
  NINFER_Q8_PREPACK=mtp     -0.24 + -0.31  (W4/W7, head + MTP projections)
  NINFER_QPN_GROUPED_PRECAST -0.29         (W9)
  NINFER_Q8_GROUPED         -0.63          (W10)
Each keeps its =0/off escape hatch. Measured together: 20.03 -> 18.47 ms/round.

## bdb071ea  mtp: contract the stem's fc by k-shard per rank (NINFER_MTP_FC_KSHARD)

The draft step's stem is a serial chain: prep 23 us -> fc 186 us (n=5120, k=10240, 55.7 MB read)
-> link 66 us. The previous arm (NINFER_MTP_FC_PARALLEL) moved the same 186 us GEMM onto every rank
and measured nothing (+0.05, and it keeps 55.7 MB per card): the GEMM's length never changed. This
one shortens it. Each rank contracts one contiguous quarter of the contracted axis (k=2560, 13.9 MB)
into an FP32 partial, and the four partials meet in the tensor-parallel exchange, whose reduce stores
their ordered sum once in every rank's BF16 stem plane -- so the stem's critical path becomes
prep 23 + broadcast 54 + fc/4 47 + exchange 20, against 275.

That is the production fork's k-split, and it is the one arm tonight that changes the arithmetic: four
FP32 accumulations summed in rank order instead of one over the whole axis. Off by default
(NINFER_MTP_FC_KSHARD), so the e2e and the divergence count can be measured and decided, not assumed.

- `src/ops/linear/q8/`: the Q8 QPN kernel takes `k_begin` and `x_k`. `k` becomes the slice's length,
  `k_begin` where it starts (a multiple of the 32-k group) and `x_k` the activation's row stride, so
  the weight, scale and code planes keep their whole-axis pitches (`padded_groups` is the weight's
  own) and only the loop's bounds move. Both default to the whole axis (0, 0 == k), which leaves
  every existing launch point byte-for-byte the call it made before; `v100_qpn_q48_project_k_shard`
  is the one new entry, and it checks the slice tiles the axis before launching.
- `text.cpp`: the arm itself, sharing the per-rank-copy arm's preconditions (packed input broadcast
  before any rank starts, weight published once at first use) and its `stem_output` buffers, so the
  divided layer needs nothing new -- it already reads those when the stem ran locally.
- `mtp_parallel_fc.h`: `NINFER_MTP_FC_KSHARD` implies the replication (`requested()`), because the
  arm cannot run without every rank holding the weight. The replication's own switch stays as it was
  and off: on its own it measured +0.05 with 55.7 MB per card, so it is not a default.

Expected -0.4..-0.5 ms/轮 (four draft steps); acceptance is an e2e A/B plus the verify_numerics
divergence count, since the reduction order moves by construction.

Files: 5 (+194/-8): q8/{q8_volta_qpn_gemm.cuh,q58_qpn_launch.{h,cu}}, execution/{text.cpp,
mtp_parallel_fc.h}. No compile on my side (no window); the trunk incremental build owns that.

## 92671045  fix(mtp): k-shard launcher takes the partial plane's float pointer


## fe0cf071  fix(mtp): the fc k-slice needs the prepacked Q8 kernel too (NINFER_MTP_FC_KSHARD)

W14's B arm did not run: startup threw "q48 QPN k-slice: weight format, layout or width not
supported" while preparing the graphs. With NINFER_Q8_PREPACK=mtp the MTP stem's fc plane is a
VoltaQpnPrepacked one, and the row-split QPN gate refuses that layout by design -- so the arm was
declining every time, and the window's "DIFFERENT" came from comparing against a JSON the ON arm
never wrote (its log says so: the ON arm's trace JSON missing). No numbers from that window are
evidence about the k-split either way.

- `q8_prepack_sm70.{h,cu}`: the prepacked Q8 QPN kernel takes `k_begin`/`k_end`/`x_k`, the same way
  the row-split one now does: `k` stays the plane's (so the row pitches and the scale plane's base do
  not move), the group loop runs over the slice, and the activation is
  `x + row * x_k + group * 32 + sub * 8` with `group` absolute -- i.e. the slice's own k values.
  `q8_qpn_prepacked_project_k_shard` is the entry, writing FP32 partials.
- `text.cpp`: the arm dispatches on the plane's layout, so it runs whichever order the loader left.

All three new parameters default to the whole axis, so every existing launch point is the call it
made before, byte for byte.

## 4b9dd595  fix(qpn): the pair-grouped caller's switch defaults on, like the launcher's


## 722a30b7  perf(mtp): make the fc k-shard the default path

-0.21 ms/round, verify_numerics byte-identical (the BF16 stem plane absorbs the
FP32 association difference). NINFER_MTP_FC_KSHARD=0 restores rank-0-only.

## a6d2edc1  mtp: fan the stem's broadcast out on one side stream per peer (NINFER_MTP_STEM_STREAMS)

The stem packs fc_in [2*hidden, T] BF16 on rank 0 and hands it to every rank on rank 0's
forward links before the fc slices start. StageLink has no direct-peer transport -- its header's
first reason is that cudaMemcpyPeerAsync cannot be captured, and this fan-out runs inside the
captured decode round: every one of the 5,778 51,200-byte copies in the g21 trace is a graph node
-- so each peer costs a D2H and an H2D, and three of them queue on rank 0's single stream.

Measured on that trace, the copies plus their fences are ~66 us of the ~278 us a draft step's
non-rank-0 cards wait, and with the fc k-shard now default the payload is 102 KB rather than 51.

These copies are 51-102 KB: latency, not bandwidth. So the fix is concurrency. One non-blocking
side stream per peer, forked from the caller's stream with an event and joined back the same way,
which is exactly what the multi-stream capture rules require (the engine captures with
ThreadLocal: an unforked side stream would be left out of the graph and its copies would never
replay). The sends keep their slot rings, their filled/drained events and their receivers; the
only change is which stream each copy is issued on. `fanout` deliberately does not join: rank 0's
own slice GEMM runs beside the copies, and the join lands before the stem's workspace -- the
payload -- is released.

Streams are created in program_impl.cpp where the forward links are built, because a stream cannot
be created inside the capture. Knob NINFER_MTP_STEM_STREAMS, off by default; with it off, without
the streams, without a tensor-parallel runtime, or on any CUDA error, the caller keeps its serial
loop (a failure after some peers were already issued only sends the remaining ones serially, so no
payload is sent twice on the slot ring). Pure transport: the same bytes, in the same order, reach
the same slots; nothing about the arithmetic changes.

Expected -0.10 ~ -0.15 ms/round.

## 9c8d5420  tp: gather a divided head with the NCCL group (NINFER_TP_NCCL_HEAD)

The divided vocabulary head still crosses by host staging: a peer D2H into a
pinned slot then rank 0's H2D, 3 peers x 4 pieces of 310,400 B -- 0.688 ms of
rank 0's stream every round, plus 0.158 ms for the four draft steps' 65,536 B
shards. The paths that avoid the host directly do not work on this machine (see
the local Phase B r3-tail notes), and the production fork gathers
the same rows with NCCL, which keeps the rendezvous inside its kernel and costs
it 9.05 collectives of 22.9 us a round.

Behind NINFER_TP_NCCL_HEAD (off by default):

* `tp_nccl_all_gather` wraps `ncclAllGather` for 2- and 4-byte values, beside the
  all-reduce wrapper and with the same shape of failure reporting;
* `project_head` gathers one logits column per collective, feeding each rank's own
  contiguous column of its share and receiving into rank 0's column of `logits`.
  Equal shares gathered rank-major ARE that column -- no placement copy, no
  transpose, which is why the fork's head gather runs one column at a time;
* the exchange builds its NCCL group when this knob is on too (without the reduce
  path's sum buffers, which only the reduce reads). Without NCCL, without the
  group, with unequal shares or an unusual width, the staged path stays; so does
  a first collective that would run inside a capture, since a size class NCCL has
  not set up yet needs its host side.

No arithmetic changes: every rank's rows land byte for byte where the staged
copy put them.

See the local Phase B r3-tail notes.

## 6b5a3588  tp: hand AllGather one rank's share, not the gathered column (NINFER_TP_NCCL_HEAD)

`ncclAllGather`'s count is the elements ONE rank contributes, and the collective
writes `count * ranks` of them into the receive buffer. The head gather passed the
*gathered* column length instead -- four times the share -- so each rank would
have sent past the end of its own column of the share and rank 0 would have
written four columns' worth into one: an out-of-bounds launch on both sides.

Pass `share_rows`, and refuse the path when the ranks' shares do not add up to
the column: equal shares are the premise the gather's layout rests on, and a
share that is not the column divided by the ranks is the staged path's.

Also name the printed column size after what it is (the gathered column), not
after the removed variable.

## aafdfac9  tp: warm every head shape eagerly before the first capture (NINFER_TP_NCCL_HEAD)

NCCL sets a (datatype, count) pair up on the host the first time it meets one,
and a capture cannot run that setup: the launch inside the graph fails with
cudaErrorInvalidValue, which the next check reports under its own name
(`StageLink recv wait`), so the failure looked like the fence's. The staged
warm the constructor runs covers 4-byte sizes only, and the warm-up's eager pass
covers the shapes that pass itself reaches -- a head it reaches only inside a
capture (the draft head's BF16 column) stayed cold there.

The first eager head call now warms every head this context declares -- the
vocabulary head it is gathering, the proposal head and the MTP output head -- with
each one's own (element width, share rows) through the buffers that call already
holds, so all shapes are set up before any graph is captured. A capture that
reaches the head before any eager pass still takes the staged path; one that
meets a shape the warm could not cover (unequal shares, a column larger than the
buffers) does too.

## edf090eb  mtp: probe one draft step's graph capture across every rank (NINFER_MTP_DRAFT_GRAPH)

The draft step is a fixed device-side sequence -- the token, hidden and position are device tensors,
proposal_argmax is a device argmax, and the position advances with increment_i32_scalar -- so it can
become one graph replay per step. Two things had to be established before writing that replay, and
this commit is both:

  1. The step's work is issued on EVERY rank's stream from this one driver thread (the divided
     layer's per-rank loops), and its push exchange polls across the ranks. A capture that spanned
     only this rank's stream would record the local push while the peers' live kernels poll for it,
     which hangs; so the capture is begun and ended on all of them, in rank order, and a replay will
     be one graph launch per rank in the same order.
  2. The only host value the kernels bake in is CausalAttentionExecutionEnvelope{visible, visible},
     where visible = position + i + 1 changes every round and every step. The verify path captures
     because its positions are device tensors; here a replay has to rewrite that argument with
     cudaGraphExecKernelNodeSetParams. To do that we need the node, and the node is identified by its
     function pointer -- which is what this probe prints, together with the grid, block and shared
     size of every kernel node and the per-rank count of memcpy nodes.

The probe runs once, after four eager calls (which size the arena and publish the stem's weight), on
the knob NINFER_MTP_DRAFT_GRAPH (default off). It captures, inventories and destroys the graph, then
the caller runs the step eagerly: it cannot produce a wrong result, and a capture that trips on
something uncapturable (an arena cudaMalloc, a wait on an event recorded outside the capture) is
reported and abandoned with every stream's capture ended. Non-kernel nodes are counted, because a
step also carries 31 memcpys (the divided head's shards, the stem broadcast, the link fences) and
those are the replay's other surface.

No replay path yet: this is the measurement the replay is written against, and it stays inert
unless the switch names it.

## 33f8233c  mtp: replay a draft step from its graph with this round's window patched in (NINFER_MTP_DRAFT_GRAPH)

The draft loop is host-driven: 26 kernels and 31 memcpys per step, issued on every rank's stream
from this one thread, which is what makes the verify graph's first exchange spin for the skew the
loop accumulates. The step itself is a fixed device-side sequence -- the token, hidden and position
are device tensors, proposal_argmax is a device argmax, the position advances with
increment_i32_scalar -- so each step becomes one graph per rank (a step spans all of them), replayed
in rank order.

The one host value the kernels bake in is the attention window. The launcher decomposes
CausalAttentionExecutionEnvelope into scalars rather than passing it, and exactly two of them carry
max_visible_keys: the attention's `logical_capacity` (argument 13) and the reducer's
`visible_capacity` (argument 9). A replay rewrites those two per graph:

  * both nodes are found by their launch geometry (128 threads on a 1x1 grid, 256 on a 6x1 grid);
  * the argument is only touched when it currently holds the window the graph was captured with;
  * exactly two nodes per graph must be rewritten, or the whole attempt is abandoned;
  * after cudaGraphExecKernelNodeSetParams the argument is read back and must hold the new window.

`wave_splits` (arguments 14 and 11) is derived from the same window by a host helper this file cannot
call, so a graph is retaken whenever the window leaves the 256-position band it was captured in --
a band coarser than any of that helper's inputs, which is what keeps the captured count valid.

Any failure -- a capture that trips on an allocation, an instantiate that refuses, a window argument
that does not match, a node count that is not two -- latches the step back to eager for the process
and the round is produced by that path, so the switch can only ever cost a capture, never a result.

Additive on core/decode_graph.h: `adopt` (the multi-stream capture owns its handles) and `handle()`
accessors. Default off; nothing changes unless NINFER_MTP_DRAFT_GRAPH names it, and
NINFER_MTP_DRAFT_GRAPH_PROBE keeps the earlier inventory run as its own switch.

## 612cf6d8  mtp: run the stem's two adjacent norms in one launch (NINFER_MTP_RMSNORM_PAIR)

A draft step issues 26 kernels and 31 copies; the draft->verify boundary's push_ar spends its spin
on them, because every launch is issued once per rank (rank 0 first, rank 3 last) and the skew grows
with the count. The MTP stem's first two kernels are the same operation on two different planes:
rmsnorm(embedding_norm, embedding -> e) and rmsnorm(hidden_norm, hidden -> h), both [5120, T], same
eps, same unit-offset gain rule, measured 6.1 and 3.4 us. They become one launch of twice the grid.

ops::rmsnorm_pair is the public form: two pairs of (x, weight, out) that share ne[0]. Its contract
is deliberately the one-tensor Op's, term for term -- same formula, same per-row reduction, same
epilogue -- so there is no second numerical contract: the fused kernel below is the shared CTA
kernel's body with the (x, weight, out, row) triple selected from blockIdx, and every geometry and
epilogue it does not cover is answered with the two `rmsnorm_launch` calls it would have issued
anyway (the launcher decides, so a caller never has to know which happened).

The kernel is a copy in its own header (ops/kernel/rmsnorm_pair.cuh) rather than a new parameter on
ops/kernel/rmsnorm.cuh's shared wide-row kernel: that kernel serves every model's norm and its
instantiation set is what the launchers and generated units compile against, so the pair form keeps
it untouched. Same Block (256), MaxPairsPerThread (10), FixedD (5120) and pdl protocol as the
d == 5120 ungated instantiation the single-row launcher picks, so the values are that launch's.

Knob NINFER_MTP_RMSNORM_PAIR, off by default (`0`/`off`/unset keep the two calls). Expected -1
launch per draft step, -4 per round.

## 4688e4e8  mtp: record why the draft-step replay is not usable (already graphed; the grid moves inside the band)

Two independent findings close NINFER_MTP_DRAFT_GRAPH. On the decode path the draft steps are
already CUDA graph nodes -- every q4_volta_qpn, mtp_pack_fc_input and MTP-attention launch in a
970-round trace carries a graphNodeId -- and this commit's caller is reached on the prefill's last
chunk only. And even there the patch is incomplete: the attention launch's split count, i.e. its
grid, changes every 32 positions inside the 256-position band the capture is reused in, so a stale
grid would silently under-cover the window instead of failing. The comment says both, and what a
future attempt would have to rewrite.

## 8b0e7fce  qpn: gate and up through one paired launch (NINFER_QPN_GATEUP_PAIRED)

The split form runs two n=4352 launches of 272 CTAs, which is 1.7 waves on the 160 CTAs this kernel
keeps resident; pairing the parents halves the grid to 136 -- one wave -- and folds SwiGLU into the
epilogue so the separate silu pass disappears. That is what the fork's gate/up does, and it is the
largest single per-layer item left in the round-4 account (17.4 us of a layer's 182.6).

  * `nvfp4_volta_qpn_gemm.cuh`: the prepacked kernel's paired arm takes a second pair of code/scale
    base pointers. This tree's parents are two independent planes, not the fork's joined one, so the
    upper warp group cannot reach the other half by offsetting into `codes`; a null pair keeps the
    joined addressing, which is what the native pair path uses.
  * `nvfp4_output.cuh`: `Nvfp4PairedSwiGluOutput` -- both parents' FP32 accumulators reach one store,
    `bf16_rn(silu(gate) * up)`, the arithmetic silu_and_mul_fp32_kernel performs on the split path.
  * `nvfp4_volta_qpn_gemm.cu` / `.h`: the entry, its gate (both parents prepacked, n=4352 k=5120,
    t in 4..6, one divisor for both planes), and the one-shot `[qpn-gateup] ... (n= k= t= grid= block=)`
    line bench-ops needs to tell a silent no-op from a measured zero.

NUMERICS: this is a deliberate exception, and it is why the switch is off. Each parent now splits k
across 8 warps instead of 16, so the per-parent reduction order differs from the split path's; the
SwiGLU epilogue itself is exact (FP32 in, one BF16 round). Expected e2e -0.95..-1.08 ms/round, to be
confirmed by A/B and a per-prompt divergence count.

## 137b25ed  q4: prepack the draft head into the QPN decode lane order at load (NINFER_Q4_PREPACK)

The draft head is the largest single kernel of a draft step: a Q4 [32768, 5120] row-split plane
read once per step at t = 1 (89.1 MB) takes 284.2 us, 314 GB/s, where the production fork's one-row-
per-CTA GEMV takes 191.9 us / 464 GB/s. The fork's route is not available to us unchanged: it also
reduces differently (8 warp slices of contiguous pairs summed by scalar FMA chains, against this
route's 4 contiguous group ranges summed from mma accumulators), so it moves the values and the
draft logits feed an argmax.

The transform this commit adds changes no arithmetic, only where each record lives. The plane
becomes [tile32][group][lane], so a warp's 32 lanes read one contiguous 32-byte record each instead
of 32 rows' records strided by the row pitch -- the same play that took the Q8 vocabulary shard from
263 to 377 GB/s (q8_prepack_sm70.cu, -0.24 ms/round, byte-identical). A lane's group load stays two
uint4 and its scale one word; the group split, the nibble decode (0x88888888 / 0x64006400 / the
1032 bias), the mma chain and the epilogue are untouched, so the values are the row-split route's.

*q4_volta_qpn_gemm_kernel gains one `bool Prepacked` template parameter whose only effect is the two
addresses above: the row-split pointers still exist and are what the default instantiation reads.
*q4_prepack_sm70.{h,cu} hold the permutation and the launcher (only the prepacked instantiation).
*q4_dispatch gains the `VoltaQpnPrepacked` branch -- such a weight is not `dequantizable`, so it
never reaches the sm70 route, and this branch is its only reader, tiling the token axis at eight
rows for prompt widths.
*parameters.cpp applies it from the same load-time hook that packs NVFP4 and Q8, on its own switch,
and prints one line saying whether it applied or why it declined.

Knob NINFER_Q4_PREPACK, off by default; scope is the draft head's shape only. Anything else -- a
padded plane, another layout, a high plane, a divisor or permuted-column plane -- declines and the
row-split route serves it as before. Expected -0.34 to -0.37 ms/round (4 draft steps).

## bd892a93  fix(qpn): reach the paired gate/up arm from the wrapper's prepacked path

W29's probe showed no `[qpn-gateup]` line and a 0.00 A/B: the arm never launched. Both pair entries
in the wrapper are closed to prepacked parents (`!packed_parent`) and the prepacked default takes the
grouped pair, so the predicate inside nvfp4_linear_swiglu_pair_qpn_supported -- where the arm was
wired -- was unreachable in the configuration this switch exists for.

The wrapper now asks a prepacked-pair predicate first, before the two FP32 planes are allocated (the
paired arm writes the result straight out, so neither exists on that path), and falls through to the
grouped pair when it answers no. The predicate is NINFER_QPN_GATEUP_PAIRED's own gate, so with the
switch off this is one extra predicate call and the path is what it was.

## 69d07b64  q4: read the prepacked tile's scales at the right stride (NINFER_Q4_PREPACK)

The prepack writes one scale word per (tile, group, lane) at element (tile*groups + group)*32 +
lane; the prepacked mainloop computed its tile base as a BYTE offset (tile * padded_groups * 32)
and then indexed that as uint16 elements, so it was short by a factor of kScaleBytesPerGroup and
every tile but the first read its neighbour's scales. The draft head's weights were therefore wrong
for 1023 of 1024 tiles: proposals degraded (acceptance 39.5/35.3 -> 29.1/21.8) while the target
verify still produced byte-identical text, which is exactly the signature of "draft reads the wrong
row" rather than a last-bit difference.

Found without a GPU: comparing the prepack's write position with the kernel's read position over
all 2,621,440 (tile, group, lane) slots of the real shape (n=32768, k=5120) shows the code plane
agreeing everywhere and the scale plane mismatching on 2,618,880 slots -- i.e. every tile after the
first, which is the arithmetic difference of one stride. With the stride multiplied by
kScaleBytesPerGroup the two agree on every slot. The code plane needed no change; the row map
((lane>>2)&3)*8 + (lane&3) + ((lane&16)?4:0), the nibble decode and the mma chain were untouched.

## 9997f165  diag(qpn): say why the paired gate/up arm refuses, and whether its route is reached

Three windows measured a silent zero here. A zero cannot tell "the arm never launched" from "it
launched and did not pay", and the wrapper's pair route is not even the only FFN path in the tree
(the MTP module's FFN runs its parents as plain linears), so two one-shot lines:

  * `[qpn-gateup] wrapper pair path visited (gate_layout= up_layout= n= k= t=)` -- printed once,
    before the two entries this wrapper already had, so its absence says the route is unreachable
    rather than the arm being refused;
  * `[qpn-gateup] skipped: <first condition that refused> (...)` -- once, from the predicate itself,
    carrying n/k/t, both layouts, both divisor arrays' row counts, the switch, and x/out shapes.

The predicate now names its refusals individually instead of returning a bare false, which is what
made the last two windows ambiguous.

## b62ecc9f  perf(q4): make the draft head's load-time prepack the default path

-0.17 ms/round, verify_numerics byte-identical. NINFER_Q4_PREPACK=0 restores
the row-split order. The earlier 1-line scale-stride bug is fixed (b7c15436);
accept stays 39.5/35.3.

