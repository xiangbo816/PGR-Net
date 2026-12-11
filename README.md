# PGR-Net
The offical implementation of "PGR-Net: Progressive Global Rectification Network for Medical Image Segmentation".

This is a heat map based on the Synapse dataset in the ablation study.
<img src="PGR-Net/2D/ablation_heat_map.jpg" width="80%" alt="数据图表">

## Datasets

We evaluate PGR-Net on three public medical image segmentation datasets. Please follow the official license and citation requirements of each dataset when using them.

| Dataset | Task | Modality | Download |
| --- | --- | --- | --- |
| Synapse | Multi-organ abdominal segmentation (8 organs) | Abdominal CT | [Official page](https://www.synapse.org/Synapse:syn3193805/wiki/217789) |
| ACDC | Cardiac segmentation (RV / Myo / LV) | Cardiac MRI (cine) | [Official page](https://www.creatis.insa-lyon.fr/Challenge/acdc/) |
| FIVES | Retinal vessel segmentation | Color fundus photograph | [Figshare](https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169) |

### Access notes

- **Synapse** — from the MICCAI 2015 Multi-Atlas Abdomen Labeling Challenge ("Beyond the Cranial Vault"). A free Synapse account and acceptance of the data-use terms are required before download. The 18/12 case split (2212 training slices) used in most papers follows the TransUNet protocol.
- **ACDC** — from the MICCAI 2017 Automated Cardiac Diagnosis Challenge. The challenge is closed, but the data and ground truth remain public; 100 annotated exams are available (direct database entry: [CREATIS Human Heart Project](https://humanheart-project.creatis.insa-lyon.fr/database/#collection/637218c173e9f0047faa00fb)).
- **FIVES** — 800 high-resolution fundus images (200 each: AMD / DR / Glaucoma / Normal), with pixel-wise vessel annotations, a quality-assessment table, and CC BY 4.0 license.

### Citation

If you use these datasets, please also cite their original papers:

- Synapse: Landman et al., *MICCAI 2015 Multi-Atlas Labeling Beyond the Cranial Vault — Workshop and Challenge*.
- ACDC: Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?", *IEEE TMI*, 37(11): 2514-2525, 2018. (required by the dataset provider)
- FIVES: Jin et al., "FIVES: A Fundus Image Dataset for Artificial Intelligence based Vessel Segmentation", *Scientific Data*, 9: 475, 2022.

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@article{ZHU2027105046,
  title     = {PGR-Net: Progressive Global Rectification Network for medical image segmentation},
  journal   = {Computer Vision and Image Understanding},
  volume    = {275},
  pages     = {105046},
  year      = {2027},
  issn      = {1077-3142},
  doi       = {10.1016/j.cviu.2026.105046},
  url       = {https://www.sciencedirect.com/science/article/pii/S1077314226004133},
  author    = {Xiangbo Zhu and Li Li and Jianyi Liu},
  keywords  = {Medical image, Image segmentation, Hybrid architecture, Progressive Global Rectification}
}
