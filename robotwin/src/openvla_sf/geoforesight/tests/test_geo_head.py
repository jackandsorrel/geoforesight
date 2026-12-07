"""PyTorch tests for the minimal GeoHead; run in the training environment."""

import unittest

import torch

from geoforesight.geo_head import GeoHead, cosine_align_loss


class GeoHeadTest(unittest.TestCase):
    def test_v4_shape_and_backward(self):
        head = GeoHead(llm_dim=12, vggt_dim=6, mode="single")
        h = torch.randn(2, 32, 12, requires_grad=True)
        pred = head(h)
        self.assertEqual(tuple(pred.shape), (2, 128, 6))
        loss = cosine_align_loss(pred, torch.randn_like(pred))
        loss.backward()
        self.assertIsNotNone(h.grad)
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_robotwin_single_view_shape_and_backward(self):
        head = GeoHead(llm_dim=12, vggt_dim=6, mode="single", num_views=1, num_tokens=16)
        h = torch.randn(2, 16, 12, requires_grad=True)
        pred = head(h)
        self.assertEqual(tuple(pred.shape), (2, 64, 6))
        loss = cosine_align_loss(pred, torch.randn_like(pred))
        loss.backward()
        self.assertIsNotNone(h.grad)
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_robotwin_three_view_shape_and_backward(self):
        head = GeoHead(llm_dim=12, vggt_dim=6, mode="single", num_views=3, num_tokens=48)
        h = torch.randn(2, 48, 12, requires_grad=True)
        pred = head(h)
        self.assertEqual(tuple(pred.shape), (2, 192, 6))
        loss = cosine_align_loss(pred, torch.randn_like(pred))
        loss.backward()
        self.assertIsNotNone(h.grad)
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_v5_shape_per_step_loss_and_backward(self):
        head = GeoHead(llm_dim=12, vggt_dim=6, mode="step")
        h = torch.randn(2, 32, 12, requires_grad=True)
        pred = head(h)
        self.assertEqual(tuple(pred.shape), (2, 8, 128, 6))
        target = torch.randn_like(pred)
        valid = torch.ones(2, 8)
        loss, per_step = cosine_align_loss(
            pred, target, valid=valid, return_per_step=True
        )
        self.assertEqual(tuple(per_step.shape), (8,))
        loss.backward()
        self.assertIsNotNone(h.grad)
        self.assertTrue(torch.isfinite(h.grad).all())

    def test_default_token_expands_to_2x2_patch(self):
        head = GeoHead(llm_dim=1, vggt_dim=1, mode="single")
        with torch.no_grad():
            head.token_proj.weight.fill_(1.0)
            head.token_proj.bias.zero_()
            head.patch_bias.zero_()
        h = torch.arange(32, dtype=torch.float32).reshape(1, 32, 1)
        grid = head(h).reshape(2, 8, 8)

        self.assertEqual(grid[0, 0, 0].item(), 0.0)
        self.assertEqual(grid[0, 0, 1].item(), 0.0)
        self.assertEqual(grid[0, 1, 0].item(), 0.0)
        self.assertEqual(grid[0, 1, 1].item(), 0.0)
        self.assertEqual(grid[0, 0, 2].item(), 1.0)
        self.assertEqual(grid[0, 2, 0].item(), 4.0)
        self.assertEqual(grid[1, 0, 0].item(), 16.0)


if __name__ == "__main__":
    unittest.main()
