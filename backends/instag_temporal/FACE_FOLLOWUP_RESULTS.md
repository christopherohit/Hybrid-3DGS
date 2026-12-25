# Matched native face-transfer follow-up: two identities, multiple seeds

This extends the face-stage experiment in [PILOT_RESULTS.md](PILOT_RESULTS.md).
It does not change the loss formula, defaults or legacy NeRF backend. The
new data comprise four additional matched pairs on Lieu (seeds 1 and 2) and
two additional matched pairs on Obama (seed 0), alongside both earlier
Lieu seed-0 pairs. All eight pairs completed native training, fusion,
rasterization and paired frame scoring. The file
[face_followup_summary.csv](face_followup_summary.csv) contains only
aggregate control/candidate values and within-clip confidence intervals.
No images, audio, per-frame rows, private checkpoints or paths are included.

## Predeclared protocol

- Each arm trains from the same pretrained face motion prior, first 125
  training frames at 25 FPS (5 seconds), 10,000 scheduled native face
  iterations, and unchanged 2,000-iteration native fusion. The loss
  variants use a current skin mask excluding oral interior, sum over RGB
  channels per masked pixel, fixed weight 0.1, and activation strictly
  after iteration 1,000. The preceding prediction is detached; the
  native anchor RNG and motion cache are restored.
- For each candidate a separate control uses the same predecessor render
  and trace but adds no temporal term. The default **off** path performs
  no predecessor rendering. Each comparison uses its own GPU-matched
  control, not the control from a different pair. Seeds 1 and 2 set the
  native Python, NumPy and PyTorch RNGs; native Gaussian operations are
  not asserted to be fully deterministic across GPUs.
- The mouth checkpoint is fixed per identity and reused in all of that
  identity's arms (Lieu seed-0 checkpoint; native Obama seed-0 bootstrap
  face 10,000 and mouth 10,000 iterations). No Lieu-specific mouth model
  is transferred to Obama. No other loss, optimization schedule or
  held-out frame is varied to choose the reported result.
- Held-out RGB IDs: Lieu 6392–6691 and Obama 7699–7998, exactly 300
  frames and 299 adjacent frame pairs, with equal ground-truth pixels in
  each comparison. The native validation JSON has one additional final
  frame that the audited reader does not render; keep the explicit
  effective and JSON splits distinct. The [official InsTaG README at the audited upstream revision](https://github.com/Fictionarry/InsTaG/tree/42f68f80806a430afca3092b773902c9a2860a62#readme)
  lists Obama1 in its multi-identity pretraining set. Exact checkpoint
  provenance was not established, so Obama is a second analyzed clip/
  identity, not a verified unseen-person evaluation.
- The recorded initial-face and PLY hashes, paired anchor traces,
  checkpoint and stage-completion receipts, and raw GT hash gates passed.
  The four Lieu follow-up pairs and two Obama pairs were independently
  audited from the private compact records: all 42 metric block-bootstrap
  interval triplets matched the logged values. The earlier two Lieu
  seed-0 pairs remain in the table for completeness.

## Results

Values are candidate minus the matched control, except the last column
which shows the control and candidate mouth-motion ratios. Raw tLPIPS
is adjacent prediction LPIPS, not an accuracy metric (lower may mean
over-smoothing). GT RGB Δ MAE measures discrepancy from the true RGB
change; the mouth ratio compares predicted motion magnitude to GT
(near 1 is preferable but does not prove lip synchronization).

|Clip|Seed|Mode|ΔPSNR dB|ΔSSIM|ΔLPIPS|Δraw tLPIPS|ΔGT RGB change MAE|Δmouth change MAE|Mouth ratio control→candidate|
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
|Lieu|0|raw|-0.191387|-0.002415|+0.000426|-0.000287|+0.000074|+0.000609|0.9740→0.9191|
|Lieu|0|gt_delta|+0.021920|+0.001018|+0.000380|-0.000248|-0.000090|-0.001336|0.9752→0.9396|
|Lieu|1|raw|-0.028377|-0.000490|-0.000530|-0.000874|-0.000099|-0.002555|0.9889→0.8839|
|Lieu|1|gt_delta|+0.099489|+0.001258|+0.000207|-0.000028|-0.000052|-0.000193|0.9937→0.9829|
|Lieu|2|raw|-0.104516|-0.001295|+0.001370|-0.000417|+0.000026|-0.001406|0.9944→0.9256|
|Lieu|2|gt_delta|+0.073993|+0.000876|-0.002915|+0.000114|+0.000005|+0.000734|0.9374→0.9759|
|Obama|0|raw|-0.042232|-0.000370|+0.002215|-0.000345|-0.000029|-0.001535|0.8843→0.8070|
|Obama|0|gt_delta|-0.023880|-0.000444|-0.000165|-0.000710|-0.000035|-0.000554|0.8759→0.8167|

**Lieu (three seeds):** GT-relative PSNR increases in all three comparisons
(mean +0.06513 dB), while tLPIPS decreases in two of three (mean relative
change −0.475%). Raw loss lowers tLPIPS in all three (mean −4.569%) but
reduces PSNR in all three (mean −0.10809 dB) and mouth-motion ratio in all
three (mean relative change −7.724%). Both have mixed true-motion
discrepancy and LPIPS effects.

**Obama (one seed):** Both candidates reduce raw tLPIPS: GT-relative
−5.59%, raw −2.78%. However, PSNR and SSIM fall slightly and both
mouth-motion ratios move further below 1. GT-relative LPIPS improves
slightly with a within-clip 95% interval crossing zero; raw LPIPS worsens
(+0.002215, interval [+0.000868,+0.003578]). The raw mouth-change error
improves (−0.001535, interval [−0.002403,−0.000699]), but the amplitude
ratio declines and raw tLPIPS falls further below the measured GT
tLPIPS. Both absolute GT-tLPIPS discrepancy changes are positive
and their intervals cross zero.

The moving-block intervals use 25 adjacent observations, 2,000 draws,
and fixed bootstrap seed 0. They concern temporal correlation *within*
a clip, not uncertainty across training seeds or identities. Keep the
identity-level results separate rather than treating 300 correlated
frames or three seeds of one clip as independent people.

## Interpretation

The face-stage GT-relative objective is the more balanced candidate in
the Lieu trials; the Obama trial establishes a counterexample to a
universal spatial improvement. Raw loss can trade perceptual accuracy
and movement amplitude for lower adjacent-prediction distance. Neither
variant is an established improvement over InsTaG or a replication of
the original TemporalTalk paper's 24% result. Keep both experimental
and default-off. True lip-sync, occlusion-aware or flow-aligned geometry,
more identities and seeds are open questions. The masks are current
semantic skin only, not tracked correspondences. No causal speed
comparison is made.

The reusable manifest and seed/split guards in this change are
standard-library tested. The measured runs used the equivalent
experiment-specific source-pinned seed/renderer edits, not a new GPU
benchmark of the convenience wrapper itself. The native source,
data and full evidence remain separate under their original terms.
