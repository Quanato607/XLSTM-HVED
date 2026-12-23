import argparse
import numpy as np
import torch
from BraTSdataset import GBMset, subject_fingerprints
from transform import transforms
from evaluation import eval_overlap
from utils import seed_everything, all_subsets
import classic_models

MODALITIES = [0,1,2,3]
SUBSETS_MODALITIES = all_subsets(MODALITIES)

def parse_args():
    parser = argparse.ArgumentParser(description="Test a model")
    parser.add_argument("--model_name", type=str, default='XLSTM_HVED', help="模型保存路径")
    parser.add_argument("--n_class", type=int, default=3, help="number of class")
    parser.add_argument("--save_dir", default='results_eval', help="the dir to save models and logs")
    parser.add_argument("--crop_size", type=int, nargs=3, default=[128,192,128], help="训练时的图像裁剪大小")
    parser.add_argument("--valid_batch", type=int, default=1, help="batch size for inference")
    parser.add_argument("--d_factor", type=int, default=1, help="Window stride divisor")
    parser.add_argument("--seed", type=int, default=1, help="seed")
    parser.add_argument("--pretrain_weights", type=str, default='', help="预训练权重保存路径")
    parser.add_argument("--test_dir", "--valid_dir", dest="valid_dir", type=str, default='./Dataset/test', help="训练数据集地址")
    args = parser.parse_args()
    
    return args


def main():
    args = parse_args()
    seed_everything(args.seed)
    if args.d_factor < 1:
        raise ValueError("Stride divisor must be positive")
    if args.valid_batch != 1 or args.n_class != 3:
        raise ValueError("Use one case per batch and three output regions")
    n_class = args.n_class
    model_name = args.model_name
    crop_size = args.crop_size
    ov_validset = GBMset(data_dir=args.valid_dir, transform=transforms(), m_full=True)
    ov_validloader = torch.utils.data.DataLoader(ov_validset, batch_size=1, shuffle=False)
    model = classic_models.find_model_using_name(args.model_name)(1, n_class, multi_stream=4, fusion_level=4, shared_recon=True,
                    recon_skip=True, MVAE_reduction=True, final_sigmoid=True, f_maps=4, layer_order='ilc')
    path = args.pretrain_weights or f'results/{model_name}/best_dice_ckpt.pth.tar'
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get("model_name", model_name) != model_name:
        raise ValueError("Checkpoint model does not match requested architecture")
    for key in ("train_subjects", "val_subjects"):
        if set(checkpoint.get(key, [])) & set(subject_fingerprints(ov_validset.subject_list)):
            raise ValueError(f"Test subjects overlap with {key}")
    state = checkpoint['model_sd']
    if all(k.startswith('module.') for k in state):
        state = {k[7:]: value for k, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    print('Modalities | Dice WT TC ET (%) | HD95 WT TC ET')
    tot_eval = np.zeros((2, n_class))
    for idx, subset in enumerate(SUBSETS_MODALITIES):
        names = ('T1c', 'T1', 'FLAIR', 'T2')
        result_text = '+'.join(name for name, active in zip(names, subset) if active)
        va_eval = eval_overlap(ov_validloader, model, idx, draw=None, patch_size=crop_size,
                               overlap_stepsize=[max(w // args.d_factor, 1) for w in crop_size], batch_size=1, num_classes=n_class)
        tot_eval += va_eval
        print(f'{result_text} {va_eval[0][0]*100:.2f} {va_eval[0][1]*100:.2f} {va_eval[0][2]*100:.2f} {va_eval[1][0]:.2f} {va_eval[1][1]:.2f} {va_eval[1][2]:.2f}')
    print(f'{"Average":16s}| {tot_eval[0][0]/15*100:.2f} {tot_eval[0][1]/15*100:.2f} {tot_eval[0][2]/15*100:.2f} {tot_eval[1][0]/15:.2f} {tot_eval[1][1]/15:.2f} {tot_eval[1][2]/15:.2f}')

    
if __name__ == '__main__':
    main()