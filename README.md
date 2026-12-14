<div align="center">

# PhyMOT

### Seeing Through Extreme Weather: Physics-Guided Causal Tracking for Monocular Roadside Perception

**Jipu Li<sup>1</sup>, Shan Tian<sup>2</sup>, Helai Huang<sup>2</sup>, Zhongbin Luo<sup>3,*</sup>, Yanqiu Bi<sup>4</sup>**

*Communications in Transportation Research*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)

</div>

---

## Overview

Accurate roadside vehicle tracking is essential for traffic monitoring and cooperative vehicle–infrastructure control. Compared with costly LiDAR deployments, monocular roadside cameras suit city-wide infrastructure deployment, yet suffer severe missed detections (`FN`), wet-surface false positives (`FP`), and identity switches (`IDSW`) under dense fog, heavy rainstorms, blizzards, and nighttime glare.

**PhyMOT** is an end-to-end, closed-loop monocular roadside multi-object tracker requiring **no weather labels, no active radar/LiDAR sensors, and no pixel-space restoration** at deployment. It closes a strictly causal latent-space perception–prediction–verification loop via four sequential modules:

1. **Physics-Guided Degradation Estimator (`PGDE`)** (`udmot/flowtraj_mot/degradation_probe.py`): Extracts Beer–Lambert–Koschmieder radiometric attenuation statistics over valid pixels to estimate a global degradation severity $\alpha_t$, conditioning code $\mathbf{d}_t$, and 4-scale spatial attenuation fields $\{M_{\text{deg},t}^{(l)}\}_{l=1}^4$ while keeping feature shifts near zero under clear weather.
2. **Conditional Latent Flow Rectifier (`CLFR`)** (`udmot/flowtraj_mot/clfr.py`): Transports degraded multi-scale backbone features toward the clear-weather feature manifold via two-step Heun ODE integration, with foreground-salient horizon extrapolation to unseen extreme degradation intensities.
3. **Trajectory-Prior Spatial Feature Transform (`TP-SFT`)** (`udmot/flowtraj_mot/ssm_predictor.py`, `udmot/flowtraj_mot/tp_sft.py`): Uses an $O(1)$ diagonal selective state-space model (SSM) to propagate motion states and occlusion uncertainty, injecting SNR-modulated historical appearance prototypes into encoder memory within a strict RMS-bounded hyperbolic tangent gate before fixed-query decoding.
4. **Predictive-Counterfactual Confidence Calibrator (`PCC`)** (`udmot/flowtraj_mot/pc_dev.py`): Contrasts factual prior-enhanced features against counterfactual observation-only features and online roadside EMA background memory alongside newborn-neutral relative Mahalanobis ID decoding to suppress wet-road glare false alarms and cross-lane identity switches.

---

## Architecture

<div align="center">
  <img src="assets/architecture.png" alt="Overall closed-loop architecture of PhyMOT" width="100%"/>
  <p><em>Overall closed-loop architecture of PhyMOT integrating PGDE, CLFR, TP-SFT, and PCC.</em></p>
</div>

---

## Adverse-Weather Tracking Demo Videos (1080p)

Click any preview below to watch or download the corresponding full-HD (`1920 × 1080`, H.264) multi-model comparison video with synchronized live cumulative tracking error curves (`FN + FP + IDSW`).

### 1. Extreme Adverse Weather Benchmarks (CARLA Unseen Severity 90, 10 FPS)

Each video compares four representative paradigms side-by-side: **UniRestore + MOTIP** (two-stage diffusion restore-then-track), **Deformable-DETR + OC-SORT** (decoupled Transformer tracker), **MOTIP** (end-to-end Transformer baseline), and **PhyMOT (Ours)**.

| Dense Advection Fog (`Severity 90`) | Heavy Rainstorm & Wet-Road Glare (`Severity 90`) |
| :---: | :---: |
| [![Dense Advection Fog](assets/previews/01_CARLA_Dense_Fog_S90_preview.jpg)](assets/demo_videos/01_CARLA_Dense_Fog_S90.mp4) | [![Heavy Rainstorm](assets/previews/02_CARLA_Heavy_Rain_S90_preview.jpg)](assets/demo_videos/02_CARLA_Heavy_Rain_S90.mp4) |
| **[Watch / Download Fog Demo (.mp4)](assets/demo_videos/01_CARLA_Dense_Fog_S90.mp4)**<br/>`PhyMOT: 0 Errors (96.86% HOTA)` vs. `UniRestore: 97` / `MOTIP: 4` | **[Watch / Download Rain Demo (.mp4)](assets/demo_videos/02_CARLA_Heavy_Rain_S90.mp4)**<br/>`PhyMOT: 10 Errors (90.77% HOTA)` vs. `UniRestore: 93` / `MOTIP: 48` |

| Low-Light Nighttime Glare (`Severity 90`) | Heavy Blizzard Snow (`Severity 90`) |
| :---: | :---: |
| [![Nighttime Glare](assets/previews/03_CARLA_Night_Glare_S90_preview.jpg)](assets/demo_videos/03_CARLA_Night_Glare_S90.mp4) | [![Blizzard Snow](assets/previews/04_CARLA_Blizzard_Snow_S90_preview.jpg)](assets/demo_videos/04_CARLA_Blizzard_Snow_S90.mp4) |
| **[Watch / Download Night Demo (.mp4)](assets/demo_videos/03_CARLA_Night_Glare_S90.mp4)**<br/>`PhyMOT: 11 Errors (87.43% HOTA)` vs. `UniRestore: 100` / `MOTIP: 60` | **[Watch / Download Snow Demo (.mp4)](assets/demo_videos/04_CARLA_Blizzard_Snow_S90.mp4)**<br/>`PhyMOT: 19 Errors (87.60% HOTA)` vs. `Baselines: 433–539 (-96%)` |

### 2. Real-World Cross-Weather Generalization (UA-DETRAC, 25 FPS Blind Inference)

All models are fine-tuned **strictly on daytime `Sunny + Cloudy` videos only** (zero real `Rainy` or `Night` training sequences) and evaluated blindly at 720p on held-out real-world municipal surveillance footage, accompanied by real-time Beer–Lambert probe ($\alpha_t$) diagnostics.

| Real-World Nighttime Glare (`MVI_40763`) | Real-World Rainy Wet-Road Glare (`MVI_40901`) |
| :---: | :---: |
| [![UA-DETRAC Night](assets/previews/05_RealWorld_UADETRAC_Night_Glare_preview.jpg)](assets/demo_videos/05_RealWorld_UADETRAC_Night_Glare.mp4) | [![UA-DETRAC Rainy](assets/previews/06_RealWorld_UADETRAC_Rainy_Glare_preview.jpg)](assets/demo_videos/06_RealWorld_UADETRAC_Rainy_Glare.mp4) |
| **[Watch / Download Real Night Demo (.mp4)](assets/demo_videos/05_RealWorld_UADETRAC_Night_Glare.mp4)**<br/>`PhyMOT vs. MOTIP: -32.4% Errors (+21.44 MOTA)` | **[Watch / Download Real Rain Demo (.mp4)](assets/demo_videos/06_RealWorld_UADETRAC_Rainy_Glare.mp4)**<br/>`PhyMOT vs. MOTIP: -25.6% Errors (+11.09 MOTA)` |

---

## Key Quantitative Results

### CARLA Unseen Extreme Weather (`SevX`: 224 sequences; `S32`: 32 dual-OOD unseen intersections)

| Method | `SevX` HOTA↑ | `SevX` IDF1↑ | `SevX` MOTA↑ | `SevX` FN↓ | `SevX` FP↓ | `SevX` IDSW↓ | Hardest 12.5% HOTA↑ | `S32` HOTA↑ | Params (M) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO11 + ByteTrack | 84.24 | 93.80 | 91.53 | 6,392 | 1,747 | 79 | 68.60 | 82.90 | 25.28 |
| Deformable-DETR + ByteTrack | 86.89 | 96.30 | 95.61 | 3,652 | 904 | 104 | 71.89 | 83.88 | 40.72 |
| Deformable-DETR + OC-SORT | 91.37 | 97.37 | 96.02 | 3,370 | **848** | **29** | 74.11 | 86.56 | 40.72 |
| Deformable-DETR + UCMCTrack | 90.56 | 96.73 | 94.93 | 4,129 | 1,114 | 60 | 72.95 | 85.59 | 40.72 |
| UniRestore + MOTIP | 89.26 | 96.14 | 93.87 | 3,572 | 2,023 | 603 | 69.82 | 83.62 | 1,130.35 |
| TrackFormer | 87.74 | 93.35 | 94.40 | 4,216 | 1,324 | 356 | 65.56 | 83.13 | 45.32 |
| MOTIP | 91.38 | 97.08 | 95.71 | 3,010 | 1,001 | 512 | 73.17 | 86.05 | 59.15 |
| **PhyMOT (Ours)** | **92.97** | **98.95** | **98.31** | **611** | 889 | 66 | **87.33** | **87.35** | 62.01 |

### Real-World UA-DETRAC Cross-Weather Generalization (40 official test sequences / 56,340 frames)

| Metric | MOTIP | **PhyMOT (Ours)** | Gain |
| :--- | :---: | :---: | :---: |
| **HOTA↑** | 46.20 | **59.75** | **+13.55 (+29.3%)** |
| **DetA↑** | 49.19 | **56.45** | **+7.26** |
| **AssA↑** | 43.86 | **63.80** | **+19.94** |
| **IDF1↑** | 47.81 | **69.65** | **+21.84** |
| **MOTA↑** | 51.72 | **64.74** | **+13.02** |
| **Recall↑** | 57.51 | **67.27** | **+9.76 pp** |
| **MT%↑** | 42.96 | **51.90** | **+8.94 pp** |

---

## Repository Structure

```text
PhyMOT/
├── assets/
│   ├── architecture.png              # Closed-loop PhyMOT architecture diagram (PGDE, CLFR, TP-SFT, PCC)
│   ├── demo_videos/                  # 6 full-HD 1080p adverse-weather comparison videos (.mp4)
│   └── previews/                     # Preview keyframes for README gallery
├── scripts/
│   └── generate_demo_videos.py       # 1080p multi-model video synthesis script
├── udmot/flowtraj_mot/
│   ├── degradation_probe.py          # Module 1: Physics-Guided Degradation Estimator (PGDE)
│   ├── clfr.py                       # Module 2: Conditional Latent Flow Rectifier (CLFR)
│   ├── ssm_predictor.py              # Module 3a: O(1) Selective Kinematic State-Space Model (SSM)
│   ├── tp_sft.py                     # Module 3b: Manifold-Bounded Trajectory-Prior Spatial Feature Transform
│   ├── pc_dev.py                     # Module 4: Predictive-Counterfactual Confidence Calibrator (PCC)
│   ├── model.py                      # End-to-end PhyMOT wrapper & causal closed-loop forward pass
│   ├── losses.py                     # Multi-task CFM, degradation calibration, motion & counterfactual losses
│   ├── tracker.py                    # Causal online inference & newborn-neutral Mahalanobis ID fusion
│   ├── stage2_ddp.py                 # Multi-GPU distributed training & evaluation on CARLA
│   ├── ua_detrac/                    # Real-world UA-DETRAC cross-weather training, physics synthesis & eval
│   ├── sota_suite/                   # Unified SOTA baseline evaluation harness (OC-SORT, ByteTrack, UCMC, etc.)
│   └── tests/                        # Unit tests for modules, DDP parity, and tracking contracts
├── requirements.txt
└── LICENSE
```

---

## Quick Start

### 1. Environment Setup

PhyMOT builds on PyTorch and the official [MOTIP](https://github.com/MCG-NJU/MOTIP) Deformable-DETR backbone (`MultiScaleDeformableAttention` CUDA ops).

```bash
conda create -n phymot python=3.11 -y
conda activate phymot
pip install -r requirements.txt

# Clone MOTIP backbone under udmot/MOTIP and build deformable attention ops
git clone https://github.com/MCG-NJU/MOTIP.git udmot/MOTIP
cd udmot/MOTIP/models/ops && python setup.py build_ext --inplace && cd ../../../..
export PYTHONPATH=.:udmot/MOTIP:udmot/MOTIP/models/ops
```

### 2. Multi-GPU Training & Evaluation on CARLA

```bash
# Stage-2 4-GPU DDP training on mild-to-moderate weather (I10-I50)
torchrun --standalone --nproc_per_node=4 -m udmot.flowtraj_mot.stage2_ddp \
  --arm full --steps 300 --out-dir outputs/phymot_carla

# Zero-shot evaluation on unseen extreme weather (SevX / S32)
python -m udmot.flowtraj_mot.eval_pilot \
  --checkpoint outputs/phymot_carla/final_model.pth
```

### 3. Real-World Cross-Weather Training & Blind Evaluation on UA-DETRAC

```bash
# Strictly daytime-only (Sunny + Cloudy) fine-tuning with online physics degradation
torchrun --standalone --nproc_per_node=4 -m udmot.flowtraj_mot.ua_detrac.train_ua \
  --data-root data/ua_detrac \
  --arm full --steps 1600 --clip-length 8 --frame-interval 3 \
  --clean-prob 0.40 --extrap-prob 0.45 \
  --out-dir outputs/phymot_ua_detrac

# 100%-blind 720p evaluation on all 40 official UA-DETRAC test sequences
torchrun --standalone --nproc_per_node=4 -m udmot.flowtraj_mot.ua_detrac.eval_ua \
  --data-root data/ua_detrac \
  --motip-ckpt outputs/motip_ua_detrac/final_model.pth \
  --flowtraj-ckpt outputs/phymot_ua_detrac/final_model.pth \
  --max-shorter 720 --max-longer 1280 \
  --out-dir outputs/eval_ua_detrac
```

### 4. Unit Tests

```bash
pytest udmot/flowtraj_mot/tests -q
```

---

## Citation

If you find **PhyMOT** useful in your research, please consider citing our work:

```bibtex
@article{li2026phymot,
  title   = {Seeing through extreme weather: physics-guided causal tracking for monocular roadside perception},
  author  = {Li, Jipu and Tian, Shan and Huang, Helai and Luo, Zhongbin and Bi, Yanqiu},
  journal = {Communications in Transportation Research},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
