# Hybrid-3DGS experimental backend: InsTaG + TemporalTalk-inspired components

This is a **proposed, separately selectable Gaussian rendering backend**
for the thesis. It preserves the current `nerf_triplane/` code, which is the
legacy NeRF/raymarching backend accompanying the MAPR 2026 paper. The fact
that the repository is named Hybrid-3DGS does not establish a native Gaussian
renderer; at main commit `8767dbcb5f1396a6fb21adbbf72ad5e5c0fd08c3` the
Git tree contains no Gaussian rasterizer, scene/gaussian_model.py, or InsTaG
training entry point. The `master` branch (3df51e3ffc37dea315cd6a10e93d5e94a8767fa8)
has a more complete legacy NeRF CLI but is likewise NeRF, not 3DGS.

## Research provenance and scope

- N.-T. Huynh et al., “Integrating Temporal Supervision and Self-Attention
  for Audio-Driven Head Synthesis,” MAPR 2026.
  DOI: https://doi.org/10.1109/MAPR72750.2026.11685776.
- Li et al., “InsTaG: Learning Personalized 3D Talking Head From Few Frames,”
  CVPR 2025. https://github.com/Fictionarry/InsTaG
  (existing research-use source must be obtained and kept under its own terms).
- Native InsTaG implements multi-identity motion priors, per-person
  face/mouth adaptation, and Gaussian rasterization/fusion. Its existing
  audio attention is a convolutional weighted pool, not a Q/K/V
  multihead self-attention block.
- At the existing Hybrid-3DGS main revision, `nerf_triplane/network.py`
  lines 30–57 have the convolutional weighted audio pool.
  `nerf_triplane/utils.py` lines 766–918 have per-frame reconstruction,
  LPIPS, uncertainty, region and spatial regularizers, but do not
  compare the same two adjacent video frames. This means the README
  alone does not establish the paper's temporal mechanism in source.

For the revised thesis, this bridge introduces an independently implemented
adaptation of the research ideas documented in the full MAPR 2026 paper. Equation 1 uses masked raw RGB L1
with stop-gradient and weight 0.1 after the first 10,000 of 100,000 steps.
The paper uses one Transformer encoder, eight audio tokens, 64-dimensional
embeddings, four heads, sinusoidal positional encodings, an FFN and a learnable
query cross-attending to the encoded sequence. Equation 3 uses a 2,000-step
linear warmup and cosine annealing from 0.001 over 100,000 steps. The code below
is a transfer to a different renderer, not a claim to reproduce the paper
exactly. The paper's reported May/NeRF
improvements versus SyncTalk cannot be attributed to 3DGS. Native
Gaussian experiments must produce their own independent results.

## Mechanisms

1. `PaperTemporalPoolingAdapter` is the default: one Transformer encoder,
   eight tokens, model dim 64, four heads, sinusoidal positional encoding,
   and learned-query cross-attention. FFN width 128 and zero dropout are
   transfer choices. The learned-query output is projected to the original
   native audio dimension, initialized to exactly zero, then added as a
   residual to the native pool. The first update learns the projection;
   subsequent updates learn Q/K/V and the query. This residual transfer is
   intentionally different from fully replacing the pool in the paper.
   `TemporalAudioAdapter` remains an alternate simple token-residual
   ablation. Neither requests additional future frames.
2. `masked_temporal_delta(..., gt_relative=False)` computes the paper-style
   raw masked adjacent RGB L1, summing three channels per valid pixel and
   detaching the previous prediction; the caller must set weight 0.1 and
   delay scaled to the experiment. `gt_relative=True` (default) instead
   penalizes residual changes across adjacent
   same-video frames: `| (P_t - stopgrad(P_(t-1))) - (G_t - G_(t-1)) |`
   within the intersection of available face masks. Ground-truth motion
   is preserved in the objective; predicting a static image should not
   be rewarded. This GT-relative form is a new transfer choice, not a
   claimed verbatim formula from the paper.
3. `delayed_temporal_weight` supports delayed activation. A separately
   exposed `linear_warmup_cosine` is optional and should not be changed
   during an attention/temporal ablation; LR must remain equal otherwise.

The optional hook does not modify the pretrained motion network state
dictionary. The native trainer must register attention parameters with
its own optimizer and explicitly save and reload adapter state in a
sidecar checkpoint for inference. Disabled paths retain the original
network and training flow.

## Native experiment gates

Use an isolated copy of the user's local native InsTaG checkout (not a
vendored source tree). Pin and record its commit, local source changes,
checkpoint hashes, dataset splits, symbol changes and GPU. Do not change
the original model, dataset, trained artifacts, or legacy backend.
Use a shared adjacent-frame schedule; compare a baseline and temporal-only
arm, then attention-only and both arms if resources allow. All arms must
have the same starting weights, frame exposure, seed, LR, number of optimizer
steps, data, camera and render settings. No validation/test frame should
be used during fitting. Evaluate spatial (PSNR, SSIM, LPIPS) and temporal
metrics (same-frame-pair protocol, GT-relative motion discrepancy; raw
adjacent-prediction tLPIPS also labelled separately). Report motion ratio
and mouth region measurements to distinguish less flicker from frozen lips.
Do not claim generalization from one identity/seed, or claim the original
paper's 24% improvement replicated on a different renderer.

## Component tests

From this directory, run:

```sh
python -B -m unittest -v test_temporal_bridge.py
```

Uses PyTorch only. All 10 component unit tests passed in the actual
5090 server's existing PyTorch CPU runtime (6.603 s, 25 December 2026).
This verifies identity-preserving initialization, trainable query/QKV,
raw RGB-sum loss normalization, mask edge cases, and checkpoint round-trip;
it is not native rasterization or end-to-end performance evidence. A native four-arm fusion pilot and separate matched GT-relative pilot have now
completed. See [measured results and limitations](PILOT_RESULTS.md).
The generalized overlay was AST-checked; the measured native pilot used a
pinned, experiment-specific inline patch, not a claim that every later
convenience flag was end-to-end tested. The existing NeRF backend remains
unchanged; do not use its legacy demo as 3DGS evidence.

## Attribution and distribution

This directory contains original adapter code, not a redistributed copy
of InsTaG source, weights, training videos or private checkpoints.
InsTaG's public README states research use and ethical restrictions and
does not expose a conventional root LICENSE in the inspected tree. Use
the original, authorized checkout and native dependencies under their
respective terms. The existing Hybrid-3DGS repository license stays intact.

## Applying the attention overlay to a private native clone

The overlay validates unique anchors and AST syntax before applying. It
only accepts an explicitly marked disposable native copy. It never clones
or changes the external source repository for you.

```sh
# In a private disposable clone already prepared by the experiment owner:
touch "$NATIVE_CLONE/.hybrid_disposable_native_clone"
python -B prepare_temporal_overlay.py --native-clone "$NATIVE_CLONE"
python -B prepare_temporal_overlay.py --native-clone "$NATIVE_CLONE" --apply
python -B prepare_attention_overlay.py --native-clone "$NATIVE_CLONE"
python -B prepare_attention_overlay.py --native-clone "$NATIVE_CLONE" --apply
# Add this directory to PYTHONPATH and enable only in C/D experiment arms.
export PYTHONPATH="$HYBRID_REPO/backends/instag_temporal:${PYTHONPATH:-}"
export TEMPORAL_MODE=raw # off, control, raw, or gt_delta
export TEMPORAL_WEIGHT=.1
export TEMPORAL_DELAY_FRACTION=.1
export HYBRID_TEMPORAL_ATTN=1
export HYBRID_ATTENTION_MODE=paper_residual
export HYBRID_ADAPTER_SEED=0
export HYBRID_ADAPTER_LR=0.0005
```

The native `train_fuse_con.py` trains the fused model and saves a distinct
`temporal_adapters_latest.pth` sidecar bound to the SHA-256 of
`chkpnt_fuse_latest.pth`; use the same flag during native
`synthesize_fuse.py` so the evaluated model loads the exact sidecar. If
the native checkpoint and sidecar disagree, evaluation fails rather than
silently returning the baseline. The source overlay can be inspected in
`prepare_attention_overlay.py`; original private copies receive
`.py.orig` backups only. It does not change the training schedule unless
the adapter is enabled. None of these setup steps establish a successful
native experiment; retain the measured training and rendering receipts.

`paired_render_metrics.py` requires exact held-out raw RGB files and
ground truth from both arms. The existing example protocol is 300 frames
with IDs 6392–6691. The temporal metric rows contain no synthetic frames;
raw adjacent LPIPS, GT adjacent LPIPS, their absolute discrepancy, and
GT-relative RGB differences are separate fields. Within-clip paired frame
differences use moving 25-frame block resampling (2000 draws, seed 0); this
is not uncertainty across identities or training seeds.
Landmark bounding-box motion is a preservation proxy, not a lip-sync
score.


## Separate native face-adaptation experiment

The source-pinned `prepare_face_temporal_overlay.py` provides an independent
transfer location: the existing `train_face.py` before native fusion. It
requires the exact audited native source file SHA and a disposable clone,
then checks unique insertion anchors and syntax. This does not require or
copy a third-party repository or checkpoint. The portable patch was checked
byte-for-byte against the completed private supervisors' patched face source
(`8031d09e2cd68f65cd8bc3b2c0b76fe3301aee984f2aee8e795afa5461bffde4`).
The native source pin itself is
`c506253d21015b1e19b134922767c3e2a328ca80cc037d9e5a220dcea61d485e`;
if the source differs, review the native code rather than bypassing the pin.

```sh
# Separate private native clone, already prepared and authorized by owner.
touch "$NATIVE_CLONE/.hybrid_disposable_native_clone"
python -B prepare_face_temporal_overlay.py --native-clone "$NATIVE_CLONE"
python -B prepare_face_temporal_overlay.py --native-clone "$NATIVE_CLONE" --apply
# CONTROL / RAW / GT-delta are independently matched arms, not post-test tuning.
export TEMPORAL_MODE=raw # off (default), control, raw, gt_delta
```

Use the native face training command in the authorized clone, exactly
10,000 scheduled face iterations and first 125 temporal training IDs. For
control/raw/GT-delta, render the immediate predecessor under `no_grad` with
RNG fork and motion-cache restoration; the current skin mask excludes the
oral stream and hair. Both objectives use the same raw RGB channel-sum
per valid pixel and .1 weight after iteration 1,000. GT-relative subtracts
the true RGB change; do not conflate it with the earlier fusion pilot's
channel-mean/intersection/ramp objective. After face training, keep the
same independent mouth checkpoint and run original, unmodified native
fusion/rendering. Do not apply the experimental fusion overlay in this
separate face-stage trial, because that would confound the transfer location.
The trace logs numeric anchors and predecessor counts. Native progress-line
timestamps are not part of the trace, so compare the numeric payload only.
The original two matched native face-stage pairs and six additional pairs
have completed actual training, fusion, rasterization and evaluation.
See [multi-seed and second-identity results](FACE_FOLLOWUP_RESULTS.md)
as well as [the original pilot](PILOT_RESULTS.md). The results are mixed.
This is an experiment at one transfer location and one protocol, not a
claim that an arbitrary new native source revision is compatible.


### Exact native CLI for this matched face trial

Prerequisites: the existing authorized native InsTaG installation and its
matching CUDA rasterizer/extension cache, compatible PyTorch runtime, AVE
features and fully preprocessed video dataset, valid multi-identity motion
prior, compatible independently trained 5-second mouth checkpoint and
matching native source. Do not install the older legacy NeRF environment
from the root README for this backend. Resolve the local compatibility
helper and data layout as used by the authorized native installation; the
repo intentionally does not distribute upstream source/data/checkpoints.
Each arm uses a fresh model directory, and its own writable dataset wrapper
(e.g. immutable input files linked read-only, private generated PLY and
feature cache). Keep the held-out frame range and cached audio/pose features
identical, and use a separate dataset crop of first 125 training frames.

```sh
# Set paths to your authorized native clone, matching Python, pretrained
# motion checkpoint, independent data wrapper and newly created model dir.
# Repeat independently with TEMPORAL_MODE=control and either raw or gt_delta.
cd "$NATIVE_CLONE"
# Existing defense-only safe checkpoint helper uses this arm-scoped path.
export RUN="$ARM_ROOT"
export TEMPORAL_MODE=control
"$NATIVE_PYTHON" -B -u train_face.py --type face \
  -s "$ARM_DATA" -m "$ARM_MODEL" --audio_extractor ave \
  --pretrain_path "$FACE_MOTION_PRIOR" --iterations 10000 \
  --sh_degree 1 --N_views 125 --init_num 2000 --densify_grad_threshold 0.0005
# Use the identical, verified mouth checkpoint in each arm.
cp "$COMMON_MOUTH_CHECKPOINT" "$ARM_MODEL/chkpnt_mouth_latest.pth"
# Native fusion is unmodified in the face-stage experiment.
export TEMPORAL_MODE=off
"$NATIVE_PYTHON" -B -u train_fuse_con.py -s "$ARM_DATA" -m "$ARM_MODEL" \
  --opacity_lr 0.001 --audio_extractor ave --iterations 2000 \
  --sh_degree 1 --N_views 125
# The exact existing defense snapshot's raw RGB export helper uses this
# environment path. On an unmodified upstream checkout, provide an equivalent
# independent raw RGB export hook before using the evaluator; do not use MP4
# decoding as a substitute for these raw inputs.
export RUN="$ARM_ROOT"
export INSTAG_ABL_RAW="$ARM_ROOT/raw_rgb"
"$NATIVE_PYTHON" -B -u synthesize_fuse.py -s "$ARM_DATA" -m "$ARM_MODEL" \
  --eval --audio_extractor ave --dilate
```

The retained raw export must contain `ids.json` (exactly the declared
hold-out; the legacy default is 6392–6691) and lossless `pred_<id>.png` / `gt_<id>.png` RGB files emitted from
native renderer output before video encoding. The separately used source
snapshot records these exact IDs and per-pair frame anchors; public InsTaG
source may lack the defense-specific raw capture/helper or use a different
checkpoint loader. Do not assume an arbitrary upstream checkout and data
layout is identical to the native snapshot.

```sh
"$NATIVE_PYTHON" -B -u "$HYBRID_REPO/backends/instag_temporal/paired_render_metrics.py" \
  --reference "$CONTROL_ARM/raw_rgb" --candidate "$CANDIDATE_ARM/raw_rgb" \
  --data "$CONTROL_ARM/data" --output "$NEW_METRICS_CSV" --device cuda
```

The scorer requires the exact held-out IDs, identical GT RGB values,
and original landmark files `ori_imgs/<id>.lms`. First compare control with
one candidate per matched trial; do not select hyperparameters on that
held-out clip. The fixed 0.1 objectives and 10% delay above are drawn from
or compared against the original paper. This is a controlled experiment,
not a turnkey deployment or unqualified statement of better rendering.


### Repeat the fixed-budget protocol with another identity or seed

The original commands and the legacy scorer default remain unchanged if
no manifest is supplied. For a new trial, predeclare the seed, first
125 training IDs, exactly 300 ordered contiguous held-out IDs, and the
301 validation JSON IDs used by the audited native reader. The final
validation JSON frame is not rendered. The example below is the
second-identity seed-0 split; generate a private manifest before running
anything, and keep it immutable across the matched arms.

```sh
python -B -c 'import json; print(json.dumps({"seed":0,"train_ids":list(range(125)),"evaluation_ids":list(range(7699,7999)),"val_json_ids":list(range(7699,8000))},indent=2))' > "$TRIAL_MANIFEST"
python -B prepare_face_temporal_overlay.py --native-clone "$NATIVE_CLONE" \
  --trial-manifest "$TRIAL_MANIFEST" --native-data "$ARM_DATA"
python -B prepare_face_temporal_overlay.py --native-clone "$NATIVE_CLONE" \
  --trial-manifest "$TRIAL_MANIFEST" --native-data "$ARM_DATA" --apply
```

This validates the private transforms JSON against the declared split,
pins all three native source files before writing, and modifies exactly
the three native seed constants (Python, NumPy, PyTorch) and the raw
renderer's expected-ID assertion as needed, without altering
the temporal loss, rendering code or default-off behavior. The native
seed-0 helper remains byte-identical when seed 0 is requested. Backups
are created in the marked disposable clone; use a fresh native copy for
each run, not an already patched source. A mismatching source file is a
stop condition, not a reason to bypass the source pin.

Use identical selected assets, prior weights, common identity-specific
mouth checkpoint, data transforms, native face/fusion seed, iterations
and render settings in the corresponding control/candidate arms.
The additional face and mouth stages used to bootstrap an identity's
shared mouth checkpoint must remain independent of candidate mode.
Then use the same manifest when scoring:

```sh
"$NATIVE_PYTHON" -B -u "$HYBRID_REPO/backends/instag_temporal/paired_render_metrics.py" \
  --reference "$CONTROL_ARM/raw_rgb" --candidate "$CANDIDATE_ARM/raw_rgb" \
  --data "$CONTROL_ARM/data" --output "$NEW_METRICS_CSV" \
  --trial-manifest "$TRIAL_MANIFEST" --device cuda
```

The manifest/seed/renderer guard regression tests use only the standard
library. Run them explicitly (the existing CI workflow is unchanged):

```sh
python -B -m unittest discover -s backends/instag_temporal -p test_trial_protocol.py -v
```

See the [follow-up results](FACE_FOLLOWUP_RESULTS.md) for independent
matched controls, unchanged objectives, exact evaluation scope, and
the important distinction between temporal smoothness and motion fidelity.
