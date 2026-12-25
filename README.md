# Hybrid-3DGS: From TemporalTalk to Gaussian Talking Heads

**Temporal supervision and audio self-attention, transferred from neural fields to native 3D Gaussian rendering for few-second personalization.**

[![Paper · MAPR 2026](https://img.shields.io/badge/Paper-MAPR%202026-blue)](https://doi.org/10.1109/MAPR72750.2026.11685776)
[![Gaussian backend · experimental](https://img.shields.io/badge/Gaussian%20backend-experimental-orange)](backends/instag_temporal/README.md)
[![Measured pilots](https://img.shields.io/badge/Experiments-measured%20pilots-green)](backends/instag_temporal/PILOT_RESULTS.md)

<p align="center">
  <a href="https://doi.org/10.1109/MAPR72750.2026.11685776"><b>Published paper</b></a> ·
  <a href="backends/instag_temporal/README.md"><b>Gaussian backend</b></a> ·
  <a href="backends/instag_temporal/PILOT_RESULTS.md"><b>Measured results</b></a> ·
  <a href="https://github.com/christopherohit/Hybrid-3DGS/pull/13"><b>Multi-seed follow-up (merged PR #13)</b></a>
</p>

## Research question

The MAPR 2026 paper **Integrating Temporal Supervision and Self-Attention for Audio-Driven Head Synthesis** investigated temporal consistency in a NeRF setting. Its discussion explicitly identified transfer to Gaussian Splatting as future work. This repository now studies that transfer using the native Gaussian rendering and few-second adaptation machinery of [InsTaG (CVPR 2025)](https://github.com/Fictionarry/InsTaG).

**Can temporal supervision transferred to a few-shot Gaussian talking head reduce instability without attenuating the speaker's real mouth motion?** The experiments reveal an important trade-off: a lower adjacent-frame perceptual distance can also be the consequence of excessive smoothing.

## Two routes, one research direction

| Route | What is in this repository | Rendering |
| :--- | :--- | :--- |
| **A — Legacy neural field** | `nerf_triplane/`, `raymarching/`, app and original demo; research companion to the NeRF paper | NeRF / raymarching |
| **B — Gaussian transfer (experimental)** | Original temporal and attention adapters, source-pinned overlays and paired evaluator in [`backends/instag_temporal/`](backends/instag_temporal/) | Native external InsTaG rasterizer |

```mermaid
flowchart TB
  P["TemporalTalk · MAPR 2026"] --> Q["Temporal supervision + audio self-attention"]
  Q --> R["A · Legacy NeRF research route"]
  Q --> S["B · Experimental Gaussian transfer"]
  R --> N["Tri-plane neural field + raymarching"]
  S --> X["Authorized native InsTaG clone + motion prior"]
  V["5 s reference · 125 frames"] --> X
  X --> F["Face adaptation"]
  F --> T["Optional adjacent-frame loss"]
  X --> M["Independent mouth model"]
  T --> U["Native fusion (attention tested separately)"]
  M --> U
  U --> G["Native 3D Gaussian rasterization"]
  N --> E["Talking-head render"]
  G --> H["Paired RGB / motion evaluation"]
```

Route B transfers the ideas rather than renaming the renderer. Its temporal term has independently selectable raw and GT-relative modes; the separate attention ablation uses a residual Transformer adapter. All experimental paths remain opt-in. The renderer, research data and trained assets are obtained separately under their original terms; no native InsTaG source or weights are bundled here. The legacy source does not establish a verbatim implementation of the published adjacent-frame loss or Q/K/V attention.

## What's new on GitHub

- [Temporal bridge](backends/instag_temporal/temporal_bridge.py) — paper-inspired audio pooling, raw masked RGB loss and GT-relative residual loss.
- [Source-pinned face overlay](backends/instag_temporal/prepare_face_temporal_overlay.py) and [fusion/attention overlays](backends/instag_temporal/prepare_attention_overlay.py) — separate transfer locations; isolated native copies only.
- [Paired native render evaluation](backends/instag_temporal/paired_render_metrics.py) — checks exact frame IDs and equal GT images; reports spatial quality, GT-relative temporal change and apparent mouth-motion magnitude.
- [Measured fusion and face pilots](backends/instag_temporal/PILOT_RESULTS.md) — native training, fusion and Gaussian rasterization completed; no blanket improvement claim.
- [Merged PR #13](https://github.com/christopherohit/Hybrid-3DGS/pull/13) — validated trial manifests, repeated seeds and a second analyzed identity; see [all eight matched results](backends/instag_temporal/FACE_FOLLOWUP_RESULTS.md) and [aggregate CSV](backends/instag_temporal/face_followup_summary.csv).

## Gaussian transfer: what we learned

**Native matched face trials:** 5 seconds (125 training frames at 25 FPS), 10,000 face iterations, fixed independent mouth checkpoint, unchanged 2,000 fusion iterations, and 300 held-out frames per arm. Every candidate is compared with its own matched control. All eight paired comparisons below are now documented on `main`: two initial pairs and six follow-up pairs merged in PR #13.

| Objective | Lieu (3 seeds) | Obama (1 seed) | Interpretation |
| :--- | :--- | :--- | :--- |
| Raw masked temporal | mean ΔPSNR −0.108 dB; mean tLPIPS −4.57% | ΔPSNR −0.042 dB; tLPIPS −2.78% | tLPIPS fell in 4/4 pairs, but PSNR, SSIM and mouth-motion ratio also fell in all four. |
| GT-relative temporal | mean ΔPSNR +0.065 dB; mean tLPIPS −0.48% | ΔPSNR −0.024 dB; tLPIPS −5.59% | More balanced on Lieu, but the Obama mouth-motion ratio also fell (0.876 → 0.817). |

These are within-pair changes, not comparisons between identities, and the Obama recording is **not** verified as an unseen identity: the [official InsTaG pretraining list](https://github.com/Fictionarry/InsTaG/tree/42f68f80806a430afca3092b773902c9a2860a62#readme) includes Obama1. Lower raw tLPIPS and mouth-motion ratios are not direct lip-sync measures. No result establishes a universal improvement or reproduces the original paper's reported May/NeRF result on Gaussian rendering. The separate attention/fusion pilot remains a one-clip, one-seed experiment. See the linked reports for exact values and limitations.

## Getting started: Gaussian backend

```bash
git clone https://github.com/christopherohit/Hybrid-3DGS.git
cd Hybrid-3DGS/backends/instag_temporal
python -B -m unittest -v test_temporal_bridge.py
python -B -m unittest -v test_trial_protocol.py
```

Ten component tests passed in the audited 5090 environment's CPU PyTorch runtime, and ten standard-library protocol tests passed manually for PR #13. The measured native runs used equivalent source-pinned edits; the generalized wrapper itself was not re-benchmarked on GPU. For a real native render, use an authorized, compatible **disposable InsTaG clone**, source pins, native dependencies, preprocessed video and compatible motion/mouth checkpoints. See the [exact native face protocol](backends/instag_temporal/README.md#exact-native-cli-for-this-matched-face-trial), the [fusion/attention experiment](backends/instag_temporal/README.md#applying-the-attention-overlay-to-a-private-native-clone) and the [multi-seed protocol and results](backends/instag_temporal/FACE_FOLLOWUP_RESULTS.md). The old NeRF installation below is not the Gaussian backend environment.

## Publication

| Item | Details |
| :--- | :--- |
| Paper | [Integrating Temporal Supervision and Self-Attention for Audio-Driven Head Synthesis](https://doi.org/10.1109/MAPR72750.2026.11685776) |
| Authors | **Nhan-Trong Huynh**, Nguyen N. D. Tran, Tuan-Anh Huynh, Hien D. Nguyen |
| Venue | MAPR 2026 (August 2026) |
| Scope | Original paper: NeRF. Subsequent thesis work: experimental transfer to native InsTaG Gaussian rendering. |
| Native Gaussian reference | [InsTaG, CVPR 2025](https://github.com/Fictionarry/InsTaG) |

---

## Legacy neural-field route

[Original Project Page](https://christopherohit.github.io/Hybrid-3DGS/) · [Legacy Colab Demo](https://colab.research.google.com/drive/1Egq0_ZK5sJAAawShxC0y4JRZQuVS2X-Z?usp=sharing) · [Preprocessing Pipeline](https://github.com/christopherohit/nerf_data_preprocessing)

![Legacy speech-driven talking-head example; not native Gaussian evidence](assets/teaser-talking-head.jpg)

```mermaid
flowchart LR
  A["Target Video & Speech Audio (.wav)"] --> B["Audio Feature Extraction<br/>(AVE / DeepSpeech / HuBERT)"]
  A --> C["Face Parsing & 3DMM Pose Tracking<br/>(nerf_data_preprocessing)"]
  B --> D["Audio Pooling & Tri-Plane Encoders<br/>(freqencoder / gridencoder / shencoder)"]
  C --> D
  D --> E["Neural Field & Raymarching<br/>(nerf_triplane / raymarching)"]
  E --> F["Head & Torso Rendering<br/>(NeRFAPI & app.py)"]
  F --> G["Synchronized Talking-Head Video"]
```

## Legacy NeRF setup (Linux)

### Installation

Tested on Ubuntu 18.04, Pytorch 1.12.1 and CUDA 11.3.
```bash
git clone https://github.com/christopherohit/Hybrid-3DGS.git
cd Hybrid-3DGS
```
#### Install dependency

```bash
conda create -n synctalk python==3.8.8
conda activate synctalk
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113
sudo apt-get install portaudio19-dev
pip install -r requirements.txt
pip install --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu113_pyt1121/download.html
pip install tensorflow-gpu==2.8.1
pip install ./freqencoder
pip install ./shencoder
pip install ./gridencoder
pip install ./raymarching
```
If you encounter problems installing PyTorch3D, you can use the following command to install it:
```bash
python ./scripts/install_pytorch3d.py
```

### Data Preparation
#### Pre-trained model
Please place the [May.zip](https://drive.google.com/file/d/18Q2H612CAReFxBd9kxr-i1dD8U1AUfsV/view?usp=sharing) in the **data** folder, the [trial_may.zip](https://drive.google.com/file/d/1C2639qi9jvhRygYHwPZDGs8pun3po3W7/view?usp=sharing) in the **model** folder, and then unzip them.
#### [New] Process your video
- Prepare face-parsing model.

  ```bash
  wget https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/face_parsing/79999_iter.pth?raw=true -O data_utils/face_parsing/79999_iter.pth
  ```

- Prepare the 3DMM model for head pose estimation.

  ```bash
  wget https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/face_tracking/3DMM/exp_info.npy?raw=true -O data_utils/face_tracking/3DMM/exp_info.npy
  wget https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/face_tracking/3DMM/keys_info.npy?raw=true -O data_utils/face_tracking/3DMM/keys_info.npy
  wget https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/face_tracking/3DMM/sub_mesh.obj?raw=true -O data_utils/face_tracking/3DMM/sub_mesh.obj
  wget https://github.com/YudongGuo/AD-NeRF/blob/master/data_util/face_tracking/3DMM/topology_info.npy?raw=true -O data_utils/face_tracking/3DMM/topology_info.npy
  ```

- Download 3DMM model from [Basel Face Model 2009](https://faces.dmi.unibas.ch/bfm/main.php?nav=1-1-0&id=details):

  ```
  # 1. copy 01_MorphableModel.mat to data_util/face_tracking/3DMM/
  # 2.
    cd data_utils/face_tracking
    python convert_BFM.py
  ```
- Put your video under `data/<ID>/<ID>.mp4`, and then run the following command to process the video.

  **[Note]** The video must be 25FPS, with all frames containing the talking person. The resolution should be about 512x512, and duration about 4-5 min.
  ```bash
  python data_utils/process.py data/<ID>/<ID>.mp4 --asr ave
  ```
  You can choose to use AVE, DeepSpeech or Hubert. The processed video will be saved in the **data** folder.


- [Optional] Obtain AU45 for eyes blinking

  Run `FeatureExtraction` in [OpenFace](https://github.com/TadasBaltrusaitis/OpenFace), rename and move the output CSV file to `data/<ID>/au.csv`.


  **[Note]** Since EmoTalk's blendshape capture is not open source, the preprocessing code here is replaced with mediapipe's blendshape capture. But according to some feedback, it doesn't work well, you can choose to replace it with AU45. If you want to compare with SyncTalk, some results from using EmoTalk capture can be obtained [here](https://drive.google.com/drive/folders/1LLFtQa2Yy2G0FaNOxwtZr0L974TXCYKh?usp=sharing) and videos from [GeneFace](https://drive.google.com/drive/folders/1vimGVNvP6d6nmmc8yAxtWuooxhJbkl68).

### Quick Start
#### Run the evaluation code
```bash
python main.py data/May --workspace model/trial_may -O --test --asr_model ave

python main.py data/May --workspace model/trial_may -O --test --asr_model ave --portrait
```
"ave" refers to our Audio Visual Encoder, "portrait" signifies pasting the generated face back onto the original image, representing higher quality.

If it runs correctly, you will get the following results.

| Setting                  | PSNR   | LPIPS  | LMD   |
|--------------------------|--------|--------|-------|
| SyncTalk (w/o Portrait)  | 32.201 | 0.0394 | 2.822 |
| SyncTalk (Portrait)      | 37.644 | 0.0117 | 2.825 |

This is for a single subject; the paper reports the average results for multiple subjects.

#### Inference with target audio
```bash
python main.py data/May --workspace model/trial_may -O --test --test_train --asr_model ave --portrait --aud ./demo/test.wav
```
Please use files with the ".wav" extension for inference, and the inference results will be saved in "model/trial_may/results/". If do not use Audio Visual Encoder, replace wav with the npy file path.
* DeepSpeech

  ```bash
  python data_utils/deepspeech_features/extract_ds_features.py --input data/<name>.wav # save to data/<name>.npy
  ```
* HuBERT

  ```bash
  # Borrowed from GeneFace. English pre-trained.
  python data_utils/hubert.py --wav data/<name>.wav # save to data/<name>_hu.npy
  ```
### Train
```bash
# by default, we load data from disk on the fly.
# we can also preload all data to CPU/GPU for faster training, but this is very memory-hungry for large datasets.
# `--preload 0`: load from disk (default, slower).
# `--preload 1`: load to CPU (slightly slower)
# `--preload 2`: load to GPU (fast)
python main.py data/May --workspace model/trial_may -O --iters 60000 --asr_model ave
python main.py data/May --workspace model/trial_may -O --iters 100000 --finetune_lips --patch_size 64 --asr_model ave

# or you can use the script to train
sh ./scripts/train_may.sh
```
**[Tips]** Audio visual encoder (AVE) is suitable for characters with accurate lip sync and large lip movements such as May and Shaheen. Using AVE in the inference stage can achieve more accurate lip sync. If your training results show lip jitter, please try using deepspeech or hubert model as audio feature encoder.

```bash
# Use deepspeech model
python main.py data/May --workspace model/trial_may -O --iters 60000 --asr_model deepspeech
python main.py data/May --workspace model/trial_may -O --iters 100000 --finetune_lips --patch_size 64 --asr_model deepspeech

# Use hubert model
python main.py data/May --workspace model/trial_may -O --iters 60000 --asr_model hubert
python main.py data/May --workspace model/trial_may -O --iters 100000 --finetune_lips --patch_size 64 --asr_model hubert
```

If you want to use the OpenFace au45 as the eye parameter, please add "--au45" to the command line.

```bash
# Use OpenFace AU45
python main.py data/May --workspace model/trial_may -O --iters 60000 --asr_model ave --au45
python main.py data/May --workspace model/trial_may -O --iters 100000 --finetune_lips --patch_size 64 --asr_model ave --au45
```

### Test
```bash
python main.py data/May --workspace model/trial_may -O --test --asr_model ave --portrait
```

### Train & Test Torso [Repair Double Chin]
If your character trained only the head appeared double chin problem, you can introduce torso training. By training the torso, this problem can be solved, but **you will not be able to use the "--portrait" mode.** If you add "--portrait", the torso model will fail!

```bash
# Train
# <head>.pth should be the latest checkpoint in trial_may
python main.py data/May/ --workspace model/trial_may_torso/ -O --torso --head_ckpt <head>.pth --iters 150000 --asr_model ave

# For example
python main.py data/May/ --workspace model/trial_may_torso/ -O --torso --head_ckpt model/trial_may/ngp_ep0019.pth --iters 150000 --asr_model ave

# Test
python main.py data/May --workspace model/trial_may_torso -O --torso --test --asr_model ave # not support --portrait

# Inference with target audio
python main.py data/May --workspace model/trial_may_torso -O --torso --test --test_train --asr_model ave --aud ./demo/test.wav # not support --portrait
```

## Citation

If you find this repository helpful in your research, please cite our MAPR 2026 paper:

```bibtex
@inproceedings{huynh2026integrating,
  title={Integrating Temporal Supervision and Self-Attention for Audio-Driven Head Synthesis},
  author={Huynh, Nhan-Trong and Tran, Nguyen N. D. and Huynh, Tuan-Anh and Nguyen, Hien D.},
  booktitle={2026 International Conference on Multimedia Analysis and Pattern Recognition (MAPR)},
  year={2026},
  month={aug}
}
```

### Upstream Reference

This codebase builds on the tri-plane talking-head implementation of SyncTalk:

```bibtex
@inproceedings{peng2024synctalk,
  title={SyncTalk: The Devil is in the Synchronization for Talking Head Synthesis},
  author={Peng, Ziqiao and Hu, Wentao and Shi, Yue and Zhu, Xiangyu and Zhang, Xiaomei and Zhao, Hao and He, Jun and Liu, Hongyan and Fan, Zhaoxin},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={666--676},
  year={2024}
}
```

## Acknowledgement
This code is developed heavily relying on [ER-NeRF](https://github.com/Fictionarry/ER-NeRF), and also [RAD-NeRF](https://github.com/ashawkey/RAD-NeRF), [GeneFace](https://github.com/yerfor/GeneFace), [DFRF](https://github.com/sstzal/DFRF), [DFA-NeRF](https://github.com/ShunyuYao/DFA-NeRF/), [AD-NeRF](https://github.com/YudongGuo/AD-NeRF), and [Deep3DFaceRecon_pytorch](https://github.com/sicxu/Deep3DFaceRecon_pytorch).

Thanks for these great projects. Thanks to [Tiandishihua](https://github.com/Tiandishihua) for helping us fix the bug that loss equals NaN.

## Disclaimer
By using the "SyncTalk", users agree to comply with all applicable laws and regulations, and acknowledge that misuse of the software, including the creation or distribution of harmful content, is strictly prohibited. The developers of the software disclaim all liability for any direct, indirect, or consequential damages arising from the use or misuse of the software.

# NeRF-Triplane API

This repository provides a clean API for running inference with the NeRF-Triplane model.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Command Line Interface

You can run inference using the command line interface:

```bash
python main.py data/May --workspace model/trial_may --asr_model ave --portrait
```

Arguments:
- `path`: Path to the data directory (required)
- `--workspace`: Path to the workspace directory (default: 'workspace')
- `--asr_model`: ASR model to use ('ave' or 'deepspeech', default: 'ave')
- `--portrait`: Only render face (flag)
- `--device`: Device to use ('cuda' or 'cpu')

### Python API

You can also use the API programmatically:

```python
from nerf_triplane.api import NeRFAPI

# Initialize API
api = NeRFAPI(
    data_path='data/May',
    workspace='model/trial_may',
    asr_model='ave',
    portrait=True
)

# Load checkpoint
api.load_checkpoint() # Uses latest checkpoint by default
# Or specify a checkpoint:
# api.load_checkpoint('path/to/checkpoint.pth')

# Run inference
test_loader = api.prepare_test_data()
results = api.inference(test_loader)
```

## API Reference

### NeRFAPI

The main API class that handles model initialization and inference.

#### Initialization

```python
api = NeRFAPI(
    data_path: str,
    workspace: str = 'workspace',
    asr_model: str = 'ave',
    portrait: bool = True,
    device: Optional[str] = None
)
```

#### Methods

- `load_checkpoint(checkpoint_path: Optional[str] = None)`: Load a model checkpoint
- `prepare_test_data() -> NeRFDataset`: Prepare the test dataset
- `inference(test_loader: Optional[NeRFDataset] = None) -> Dict[str, Any]`: Run inference on the test dataset

## Requirements

- Python 3.7+
- PyTorch 1.7+
- CUDA (for GPU acceleration)
