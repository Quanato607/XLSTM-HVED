import unittest

import numpy as np
import torch

from classic_models import find_model_using_name
from evaluation import sliding_prediction, window_starts
from metrics import getHausdorff_KD
from transform import SegToMask, RandomFlip


class TestEvaluation(unittest.TestCase):
    def test_regions_and_flip(self):
        seg = np.array([0, 1, 2, 3, 4])
        _, masks = SegToMask()((None, seg))
        np.testing.assert_array_equal(masks, [[0,1,1,1,0], [0,1,0,1,0], [0,0,0,1,0]])
        x = np.arange(24).reshape(1, 2, 3, 4)
        image, mask = RandomFlip(axis_prob=-1)((x, x))
        np.testing.assert_array_equal(image, mask)

    def test_three_channels_and_empty_masks(self):
        hd = getHausdorff_KD()
        y = torch.zeros(1, 3, 12, 12, 12)
        y[:, :, 4, 4, 4] = 1
        z = y.clone()
        z[:, 2] = y[:, 2].roll(3, dims=-1)
        self.assertEqual(hd(z, y, 'WT'), 0)
        self.assertEqual(hd(z, y, 'TC'), 0)
        self.assertGreater(hd(z, y, 'ET'), 0)
        self.assertEqual(hd(z, y, 'ET'), hd(z, y, 'EC'))
        for a, b in [(0, 1), (1, 0), (0, 0)]:
            self.assertEqual(hd(z*a, y*b, 'ET'), 0)

    def test_tail_coverage(self):
        class Identity(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def forward(self, x, **kwargs):
                return x[:, :3] * self.scale, None
        self.assertEqual(window_starts(155, 128, 128), [0, 27])
        x = torch.rand(1, 4, 9, 10, 11)
        y = sliding_prediction(x, Identity(), 14, (6, 6, 6), (6, 5, 4), 3)
        torch.testing.assert_close(y, x[:, :3])

    @torch.no_grad()
    def test_missing_channels_cannot_leak(self):
        model = find_model_using_name('XLSTM_HVED')(
            1, 3, shared_recon=True, recon_skip=True, MVAE_reduction=True,
            f_maps=4, layer_order='ilc').eval()
        x = torch.rand(1, 4, 32, 32, 32)
        result = model(x, subset_idx_list=[0], valid=True)[0]
        x[:, 1:] = 0
        torch.testing.assert_close(model(x, subset_idx_list=[0], valid=True)[0], result)

    def test_subset_cardinalities(self):
        from utils import subset_idx, SUBSETS_MODALITIES
        self.assertEqual(subset_idx([4]), [14])
        for size in [1, 2, 3, 4]:
            self.assertEqual(SUBSETS_MODALITIES[subset_idx([size])[0]].sum(), size)
