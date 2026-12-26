# Upstream Backbones & License Compliance

All **15 unique upstream backbones** used across the 4-generation teacher hierarchy (25 Fold-0 teacher checkpoints) and 4 deployed student models are **publicly accessible, non-gated general-domain `timm` pretrained weights** trained exclusively on natural-image or general web-image corpora (**ImageNet-21K/22K/1K**, **LAION-2B**, **Merged-38M**, **WebLI**).

> **Zero Medical Pretraining & Zero External Data Policy**: No medical-domain pretrained weights (e.g., BioViL, CheXzero, MedCLIP, RAD-DINO) and no external chest X-ray datasets (e.g., MIMIC-CXR, CheXpert, NIH ChestX-ray14, VinDr-CXR, PadChest) were used at any stage.

## Complete 15-Backbone Registry

| # | `timm` Model Identifier | Architecture Family | Upstream Pretraining Data | Role in Pipeline | Upstream License |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 1 | `tf_efficientnetv2_m.in21k_ft_in1k` | EfficientNetV2 (CNN) | ImageNet-21K → 1K | **Deployed M0 (768px)** & Teacher | Apache-2.0 |
| 2 | `convnextv2_base.fcmae_ft_in22k_in1k_384` | ConvNeXt V2 (FCMAE CNN) | ImageNet-22K → 1K | **Deployed M1 (512px)** & Teacher | CC-BY-NC-4.0* |
| 3 | `caformer_s36.sail_in22k_ft_in1k_384` | CAFormer (Hybrid CNN+ViT) | ImageNet-22K → 1K | **Deployed M2 (384px)** & Teacher | Apache-2.0 |
| 4 | `tf_efficientnetv2_xl.in21k_ft_in1k` | EfficientNetV2 (CNN) | ImageNet-21K → 1K | **Deployed M3 (768px)** & Teacher | Apache-2.0 |
| 5 | `tf_efficientnetv2_l.in21k_ft_in1k` | EfficientNetV2 (CNN) | ImageNet-21K → 1K | Gen-2/3/4 Teacher (640px/768px) | Apache-2.0 |
| 6 | `convnextv2_tiny.fcmae_ft_in22k_in1k_384` | ConvNeXt V2 (FCMAE CNN) | ImageNet-22K → 1K | Gen-1/2/3 Teacher (448px/768px) | CC-BY-NC-4.0* |
| 7 | `convnextv2_large.fcmae_ft_in22k_in1k_384` | ConvNeXt V2 (FCMAE CNN) | ImageNet-22K → 1K | Gen-4 Teacher (512px) | CC-BY-NC-4.0* |
| 8 | `caformer_b36.sail_in22k_ft_in1k_384` | CAFormer (Hybrid CNN+ViT) | ImageNet-22K → 1K | Gen-0/1 Teacher (384px) | Apache-2.0 |
| 9 | `convnext_small.fb_in22k_ft_in1k_384` | ConvNeXt (CNN) | ImageNet-22K → 1K | Gen-1 Teacher (384px/448px) | MIT |
| 10 | `convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384` | ConvNeXt-L (CLIP CNN) | LAION-2B → IN12K/1K | Gen-1 Giant Teacher (448px) | MIT |
| 11 | `swinv2_base_window12to24_192to384.ms_in22k_ft_in1k` | SwinV2 (Hierarchical ViT) | ImageNet-22K → 1K | Gen-0 Teacher (384px) | MIT |
| 12 | `swinv2_large_window12to24_192to384.ms_in22k_ft_in1k` | SwinV2 (Hierarchical ViT) | ImageNet-22K → 1K | Gen-1 Giant Teacher (384px) | MIT |
| 13 | `eva02_base_patch14_448.mim_in22k_ft_in22k_in1k` | EVA-02 (MIM ViT) | ImageNet-22K → 1K | Gen-0 Teacher (448px) | MIT |
| 14 | `eva02_large_patch14_448.mim_m38m_ft_in22k_in1k` | EVA-02 (MIM ViT) | Merged-38M → IN22K/1K | Gen-1 Giant Teacher (448px) | MIT |
| 15 | `vit_base_patch16_siglip_512` | SigLIP (ViT) | WebLI (General Web) | Gen-2 High-Res Teacher (512px) | Apache-2.0 |

\* *ConvNeXt V2 weights carry the Meta `CC-BY-NC-4.0` non-commercial license and were used strictly for non-commercial academic competition evaluation. For commercial deployment, replace M1 with an Apache-2.0 / MIT backbone such as `caformer_b36` or `convnext_base.fb_in22k_ft_in1k_384`.*

## References

- **EfficientNetV2**: Tan & Le, *EfficientNetV2: Smaller Models and Faster Training*, ICML 2021 (`arXiv:2104.00298`)
- **ConvNeXt / ConvNeXt V2**: Liu et al., CVPR 2022 (`arXiv:2201.03545`); Woo et al., CVPR 2023 (`arXiv:2301.00808`)
- **CAFormer (MetaFormer)**: Yu et al., *MetaFormer Baselines for Vision*, IEEE TPAMI 2023 (`arXiv:2210.13452`)
- **Swin Transformer V2**: Liu et al., CVPR 2022 (`arXiv:2111.09883`)
- **EVA-02**: Fang et al., *EVA-02: A Visual Representation for Neon Genesis*, 2023 (`arXiv:2303.11331`)
- **SigLIP**: Zhai et al., *Sigmoid Loss for Language Image Pre-Training*, ICCV 2023 (`arXiv:2303.15343`)
- **Query2Label**: Liu et al., *Query2Label: A Simple Transformer Way to Multi-Label Classification*, 2021 (`arXiv:2107.10834`)
- **Multi-Label Iterative Stratification**: Sechidis et al., ECML-PKDD 2011
