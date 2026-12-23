# [ISBI 2025 Accept🎇] XLSTM-HVED: Cross-Modal Brain Tumor Segmentation and MRI Reconstruction Method Using Vision XLSTM and Heteromodal Variational Encoder-Decoder
The XLSTM-HVED is a PyTorch-based model for cross-modal brain tumor segmentation and MRI reconstruction, designed to address missing MRI modality issues in neuroglioma treatment. It integrates a Heterogeneous Variational Encoder-Decoder (HVED) and Vision XLSTM to leverage spatiotemporal features and enhance the fusion of available MRI modalities. The model incorporates a Single-Multimodal Variational Auto-Encoder (S-MVAE) to fuse multimodal features and a Squeeze-Fusion-Excitation Cross Awareness (SFECA) module to optimize interactions between segmentation and reconstruction tasks. This approach improves segmentation accuracy even with incomplete data, as demonstrated on the BraTS 2024 dataset​.

<br><br>
![](./imgs/XLSTM-HVED.png)
<br><br>

## Pre-requisties
- Linux
- python==3.10
- NVIDIA GPU (memory>=18G) + CUDA cuDNN

## How to train
### Data and dependencies

Install PyTorch and the matching torchvision build for your platform, then run
`python -m pip install -r requirements.txt`. Use separate subject directories
under `Dataset/train`, `Dataset/val`, and `Dataset/test`. Each case contains
`<case>-{t1c,t1n,t2f,t2w,seg}.nii.gz` files, aligned on a 1 mm grid. Input order
is T1c, T1, FLAIR, T2. The BraTS 2024 GLI region mapping is WT = {1,2,3},
TC = {1,3}, ET = {3}. Label 4 is the resection cavity and is excluded.
Remap other label conventions before training.

### Training and evaluation

```sh
python Pretrain.py
python train.py --pretrain_weights results_pretain/XLSTM_HVED/best_vloss_ckpt.pth.tar
python test.py --pretrain_weights results/XLSTM_HVED/best_dice_ckpt.pth.tar
```

Pretraining is optional. Use a new output directory when changing label conventions.
All three commands default to the available XLSTM_HVED class. Old checkpoints
for unavailable variants require their original implementations. Test loading
is strict and expects a state-dict checkpoint under `model_sd`.
Validation uses a center crop. Testing covers the full volume in windows for
all 15 nonempty combinations, one case per batch. Match columns by modality
name. The HD95 evaluation uses the maximum of the two directed 95th percentiles
on Sobel surfaces. It returns zero if either mask is empty, including a miss
or a false positive. This convention can understate errors. These code changes
do not constitute a rerun of the published experiments.

## Citation
```
@inproceedings{zhu2025xlstm,
  title={XLSTM-HVED: Cross-Modal Brain Tumor Segmentation and MRI Reconstruction Method Using Vision Xlstm and Heteromodal Variational Encoder-Decoder},
  author={Zhu, Shenghao and Chen, Yifei and Jiang, Shuo and Chen, Weihong and Liu, Chang and Wang, Yuanhan and Chen, Xu and Ke, Yifan and Qin, Feiwei and Wang, Changmiao and others},
  booktitle={2025 IEEE 22nd International Symposium on Biomedical Imaging (ISBI)},
  pages={1--5},
  year={2025},
  organization={IEEE}
}
```
