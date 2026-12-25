# Native fusion-stage transfer pilot (25 December 2026)

## Protocol and provenance

These are actual, separately measured InsTaG rasterization results, not
numbers from TemporalTalk's NeRF paper. That paper (MAPR 2026,
DOI [10.1109/MAPR72750.2026.11685776](https://doi.org/10.1109/MAPR72750.2026.11685776))
reported on May versus SyncTalk: approximately 24% lower tLPIPS, +0.14 dB
PSNR, 3% lower LPIPS and 2.3% lower landmark distance, in its NeRF setting.
Section IV-E explicitly proposed further transfer to Gaussian Splatting and
identified densification/pruning as an open issue. The experiments below
address that open transfer question on a separate native Gaussian backend.
One Lieu recording, one training
seed (0), first 125 frames at 25 fps (5 seconds), 300 contiguous held-out
frames (IDs 6392–6691). The native trial used the existing authorized source
snapshot retained from the 24 December defense ablation. Its repository
revision was not recorded, so it is identified by individual source hashes
and the preserved input manifest, not an inferred upstream commit.
All fusion arms independently start from the same pretrained-motion face
and mouth checkpoints. Each schedules 2,000 native fusion iterations
(1,999 optimizer-step opportunities in the original loop), with the same
native settings. Most geometry and both native motion networks remain
frozen; appearance and face opacity are trainable. The paper-inspired
attention residual, when enabled, is trained by its own AdamW optimizer
at 0.0005, with zero projection initialization and checkpoint-bound sidecar.
Every arm rerenders the adjacent training predecessor under `no_grad`
after iteration 200, without using test RGB during optimization. The raw
loss uses the current face+mouth mask, channel-summed RGB L1 per valid
pixel and fixed weight .1 after the delay; the original paper instead
caches the predecessor. This is a scaled adaptation, not a literal paper
reproduction. No cosine warmup schedule was varied in this pilot.

Native output is 300 predicted and 300 matching GT RGB frames per arm.
The evaluator validates GT pixel equality, IDs and shapes. LPIPS uses AlexNet.
GT-relative RGB change MAE compares predicted and GT adjacent differences.
Raw tLPIPS is adjacent generated LPIPS; GT tLPIPS is 0.012884 on this clip.
The mouth ratio is mean predicted/GT adjacent absolute RGB change inside
same union-of-GT-landmarks ROI (4-pixel margin); it is not lip-sync accuracy.
A low raw tLPIPS alone can reward static or over-smoothed outputs.
Block confidence intervals are moving blocks of 25 within-clip paired rows,
2,000 resamples, seed 0, percentile 95%; this does not measure between-seed
or between-identity uncertainty. GPU0 pilot uses matched seed and data, but
explicit per-anchor trace was not captured there. Do not generalize beyond
this narrow pilot. Peak VRAM was not measured. Wall times include actual
process setup overhead; do not infer efficiency from individual times.

## Four arms: paper-style raw temporal loss and attention residual

All completed real native training, render and evaluator successfully.
The A baseline rerenders the same predecessor, but weight=0. C/D use
paper-inspired residual attention (not full pool replacement). B/D add
raw masked loss. No independent native face/mouth retuning in this pilot.

|Arm|PSNR dB ↑|SSIM ↑|LPIPS ↓|Raw tLPIPS ↓*|Raw tLPIPS absolute GT error ↓|GT-relative RGB change MAE ↓|Mouth ratio (1 ideal proxy)|
|---|---:|---:|---:|---:|---:|---:|---:|
|A: control|29.28641|0.910684|0.047973|0.011352|0.00362417|0.00738595|0.95809|
|B: raw temporal|29.35659|0.911159|0.048587|0.011114|0.00367140|0.00728908|0.86023|
|C: attention|29.28246|0.910411|0.048069|0.011385|0.00361581|0.00739401|0.96273|
|D: raw + attention|29.33871|0.910784|0.048545|0.011110|0.00360374|0.00730113|0.85441|

*Interpret raw tLPIPS with GT discrepancy and mouth ratio; lower by itself
is not evidence of improved talking-head motion. B's spatial PSNR improved
0.07018 dB (CI [0.05011, 0.08502]) and raw tLPIPS decreased 2.09%, but
LPIPS worsened by 0.000614 (CI [0.000532, 0.000735]), absolute temporal
perceptual discrepancy from GT increased (CI [0.00000310,0.00009828]), and
mouth motion ratio fell from 0.958 to 0.860. D likewise reduces raw tLPIPS
without demonstrating improved perceptual accuracy or preserved mouth
motion. C's PSNR change is -0.00395 dB (CI [-0.02810,0.02070]) and raw
adjacent tLPIPS actually increased; there is no robust attention benefit.

|Arm|Native fusion seconds|Native rendering seconds|
|---|---:|---:|
|A|139.774|39.777|
|B|90.487|40.128|
|C|116.043|40.633|
|D|102.871|40.768|

The C and D residuals received nonzero optimizer gradients through the
native training entry point; the saved sidecars were loaded by native
synthesis. The successful transfers establish functional integration, not
an improvement claim.

## Separate GT-relative transfer pilot

A second native GPU ran its own control and GT-relative candidate. This
new transfer objective subtracts actual RGB changes of the paired GT
frames, uses intersection masks and channel mean, weight .1 ramped after
step 200 through 500 (different objective/normalization from original raw
paper loss). It is an independent pair, not a fifth arm against GPU0 A.
The 2,000-anchor numeric trace and 1,785 valid predecessor calls match
exactly. A final raw log comparison initially failed because native logging
appended wall-clock timestamps. The original error log was retained;
independent parsing of the single numeric trace only proved full tuple
equality, and repeated all 300 GT PNG byte hashes and initial PLY hash
checks before evaluation. This did not require a rerun or an altered result.

|Pair|PSNR dB|SSIM|LPIPS|Raw tLPIPS|Absolute tLPIPS GT error|GT-relative RGB MAE|Mouth motion ratio|
|---|---:|---:|---:|---:|---:|---:|---:|
|Control|29.286552|0.910680|0.047970|0.0113520|0.00362421|0.00738611|0.957806|
|GT-relative|29.296347|0.910751|0.048034|0.0113198|0.00363463|0.00737546|0.953721|

PSNR +0.009795 dB (CI [0.007219,0.012202]); raw tLPIPS -0.000032245
(CI [-0.000036644,-0.000025549]); LPIPS +0.00006457 (CI [0.00001583,
0.00010737]); temporal discrepancy from GT +0.00001042 (CI [0.00000310,
0.00001928]). Mouth ratio remains much closer to control than raw loss,
but the gains are tiny and mixed. This one-clip result cannot support a
claim of overall performance improvement, semantic lip synchronization,
or replication of the original paper's reported 24% reduction. The
native face-adaptation stage, where motion parameters can update during
part of training, is a separate follow-up reported below.

## Matched face-adaptation follow-up

The native face transfer ran at 10,000 scheduled face-adaptation iterations
with the exact audited source pin and original pretrained motion prior,
then retained the same independently trained mouth checkpoint and original
unmodified 2,000-iteration fusion stage. Separate controls ran on each GPU;
compare each candidate only to its own control. Unlike the earlier fusion
objective, raw and GT-relative face variants have identical current skin
mask, RGB channel sum per valid pixel, fixed .1 coefficient, activation
strictly after 1,000 steps, same predecessor render, RNG fork and cache
restore. The mouth stream is not directly regularized here. This matched
protocol isolates the difference raw versus GT-relative objective at the
face-transfer location, although each uses its own hardware-matched control.
It is not the same as running the entire paper recipe unchanged.

All four face/fusion/render native arms exited successfully and supplied
exactly 300 held-out raw predictions and identical ground truth. The
initialization and input PLY digest checks passed; original data/source/
checkpoints were preserved. All four candidate/control numeric traces
match 10,000 anchors and 8,926 valid predecessor renders (same trace
SHA-256 `990969fd19eeb4c79d696e0e8a04c9def7031c781e368ab9f980daf82ef52924`).
Native face and fusion stages complete before evaluation. No validation
hyperparameter tuning, no extra test training frames, no change to the
original learning-rate schedule. Evaluation uses the same 300-frame
paired protocol and 25-frame blocks as the fusion pilot.

|Paired change (candidate−control)|GPU0: raw face|GPU1: GT-relative face|
|---|---:|---:|
|PSNR dB ↑|−0.191387|+0.021920|
|LPIPS ↓|+0.00042639|+0.0003796|
|Raw adjacent tLPIPS ↓*|−0.00028651|−0.00024760|
|GT-relative RGB change MAE ↓|+0.00007427|−0.00008977|
|Absolute GT tLPIPS discrepancy ↓|+0.0001854|−0.00005425|
|Mouth motion ratio control→candidate|0.974036→0.919088|0.975169→0.939610|

Selected paired 95% within-clip confidence intervals:

- Raw face: PSNR [−0.27645,−0.10260] dB, LPIPS
  [+0.00009084,+0.00084019], GT-relative RGB change discrepancy
  [+0.00003738,+0.00012799]. Raw lower tLPIPS alongside worse true-change
  discrepancy and reduced mouth motion indicates excessive smoothing, not
  a successful quality transfer.
- GT-relative face: PSNR [−0.041335,+0.077811] dB; SSIM +0.0010178
  CI [+0.0004293,+0.0015912]; raw tLPIPS [−0.00037231,−0.00011767];
  GT-relative RGB change [−0.00012570,−0.00005417]; mouth change residual
  −0.00133567 CI [−0.00211763,−0.00048638]. The LPIPS and absolute temporal
  GT discrepancy CIs cross zero. The mouth-motion ratio decreases, and
  the small PSNR effect is not established by this interval.

The GT-relative variant is the more balanced exploratory transfer in this
one-identity test, with improved temporal RGB discrepancy and SSIM, but
some loss of mouth movement and no reliable LPIPS or PSNR gain. Neither
objective warrants being enabled by default, and neither supports a
claim of general improvement over InsTaG or the paper's original 24%.
Do not compare different GPUs' arms as perfectly interchangeable without
independently matched controls. Additional identities and seeds, true
lip-sync measures, semantic/flow-aligned masks and explicit geometry
analysis remain necessary.

|Arm|Face seconds|Native fusion seconds|Render seconds|
|---|---:|---:|---:|
|GPU0 control|204.687|34.513|40.367|
|GPU0 raw|131.361|29.486|40.870|
|GPU1 control|193.390|35.835|40.470|
|GPU1 GT-relative|134.015|29.283|40.365|

These are process wall times; they do not imply causal training speedup,
particularly because separate native runs and cache warmup can differ.

## Evidence integrity

The compact private evidence package contains manifests, launch/stage
logs and exact per-frame CSVs/CIs for both GPU trials. SHA-256:
`cd9618fe3eb3d75c834688da78851d590d8490c3397c6511da29ec573d27c106`.
The GPU0 native raw-frame archive includes all 2,400 exact PNG images and
SHA-256 of each image; 523,335,680 bytes, SHA-256:
`003321c96bd0b4bb1b6cd810363136de0389163756555339cdef2ca4864793a0`.
The separate matched face-pair compact archive (CSV, raw trace, launch
logs and hash receipts) is 384,200 bytes, SHA-256:
`dca9c8bd26b2d9c465d7f2bcf9940f5d644c0e3978f87cc426d38c4fec9cb63e`.
Evidence and video/checkpoints remain private and are not redistributed
with the repository. The evaluation script and original adapter source are
here; source audit requirements and exact native input hash checks are in
`README.md`. No publication or improvement claim is made from this pilot.


**Follow-up:** [Two-identity / multi-seed face trials](FACE_FOLLOWUP_RESULTS.md) extend the matched protocol without changing these original pilot results.
