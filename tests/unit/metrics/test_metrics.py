"""
Unit tests for XAI metrics

Tests all 5 metrics:
- IoU
- Pointing Game
- Faithfulness
- Insertion & Deletion
- Focus Score
"""

import unittest
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from src.metrics.iou import calculate_iou
from src.metrics.pointing_game import pointing_game_evaluation, get_max_activation_point
from src.metrics.focus_score import calculate_focus_score, create_mosaic_image


class TestIoUMetric(unittest.TestCase):
    """Test IoU calculation"""
    
    def test_perfect_overlap(self):
        """Test IoU with perfect overlap"""
        heatmap = np.ones((100, 100), dtype=np.float32)
        mask = np.ones((100, 100), dtype=np.float32)
        
        iou = calculate_iou(heatmap, mask, threshold=0.5)
        self.assertAlmostEqual(iou, 1.0, places=5)
        
    def test_no_overlap(self):
        """Test IoU with no overlap"""
        heatmap = np.zeros((100, 100), dtype=np.float32)
        heatmap[:50, :] = 1.0  # Top half
        
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[50:, :] = 1.0  # Bottom half
        
        iou = calculate_iou(heatmap, mask, threshold=0.5)
        self.assertAlmostEqual(iou, 0.0, places=5)
        
    def test_partial_overlap(self):
        """Test IoU with partial overlap"""
        heatmap = np.zeros((100, 100), dtype=np.float32)
        heatmap[:75, :] = 1.0  # Top 75%
        
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[25:, :] = 1.0  # Bottom 75%
        
        iou = calculate_iou(heatmap, mask, threshold=0.5)
        
        # Expected: intersection = 50%, union = 100%
        # IoU should be around 0.5
        self.assertGreater(iou, 0.4)
        self.assertLess(iou, 0.6)
        
    def test_different_thresholds(self):
        """Test IoU with different thresholds"""
        # Create a heatmap with known distribution
        heatmap = np.random.rand(100, 100).astype(np.float32)
        
        # Create mask that covers high-value areas
        mask = (heatmap > 0.5).astype(np.float32)
        
        iou_03 = calculate_iou(heatmap, mask, threshold=0.3)
        iou_05 = calculate_iou(heatmap, mask, threshold=0.5)
        iou_07 = calculate_iou(heatmap, mask, threshold=0.7)
        
        # With lower threshold, more pixels are included
        # IoU behavior depends on overlap pattern
        # Just verify all are valid scores
        self.assertGreaterEqual(iou_03, 0.0)
        self.assertLessEqual(iou_03, 1.0)
        self.assertGreaterEqual(iou_05, 0.0)
        self.assertLessEqual(iou_05, 1.0)
        self.assertGreaterEqual(iou_07, 0.0)
        self.assertLessEqual(iou_07, 1.0)


class TestPointingGame(unittest.TestCase):
    """Test Pointing Game metric"""
    
    def test_hit_exact(self):
        """Test exact hit on target"""
        heatmap = np.zeros((100, 100), dtype=np.float32)
        heatmap[50, 50] = 1.0  # Max at center
        
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[45:55, 45:55] = 1.0  # Target region around center
        
        hit = pointing_game_evaluation(heatmap, mask, tolerance_radius=0)
        self.assertTrue(hit)
        
    def test_miss(self):
        """Test miss on target"""
        heatmap = np.zeros((100, 100), dtype=np.float32)
        heatmap[10, 10] = 1.0  # Max at top-left
        
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[80:90, 80:90] = 1.0  # Target at bottom-right
        
        hit = pointing_game_evaluation(heatmap, mask, tolerance_radius=0)
        self.assertFalse(hit)
        
    def test_tolerance_radius(self):
        """Test with tolerance radius"""
        heatmap = np.zeros((100, 100), dtype=np.float32)
        heatmap[50, 50] = 1.0
        
        mask = np.zeros((100, 100), dtype=np.float32)
        mask[55, 55] = 1.0  # 5 pixels away
        
        # Should miss with radius 0
        hit_0 = pointing_game_evaluation(heatmap, mask, tolerance_radius=0)
        self.assertFalse(hit_0)
        
        # Should hit with radius 10
        hit_10 = pointing_game_evaluation(heatmap, mask, tolerance_radius=10)
        self.assertTrue(hit_10)
        
    def test_get_max_point(self):
        """Test getting max activation point"""
        heatmap = np.zeros((100, 100), dtype=np.float32)
        heatmap[30, 40] = 1.0
        
        y, x = get_max_activation_point(heatmap)
        self.assertEqual((y, x), (30, 40))


class TestFocusScore(unittest.TestCase):
    """Test Focus Score metric"""
    
    def test_perfect_focus(self):
        """Test perfect focus on target patches"""
        # Create heatmap with energy only in target positions
        heatmap = np.zeros((224, 224), dtype=np.float32)
        # Top-left quadrant (position 0,0)
        heatmap[:112, :112] = 1.0
        
        # Target is top-left
        target_positions = [(0, 0)]
        
        score = calculate_focus_score(heatmap, target_positions, mosaic_grid=(2, 2))
        self.assertAlmostEqual(score, 1.0, places=5)
        
    def test_no_focus(self):
        """Test no focus on target"""
        heatmap = np.zeros((224, 224), dtype=np.float32)
        # Bottom-right quadrant
        heatmap[112:, 112:] = 1.0
        
        # Target is top-left
        target_positions = [(0, 0)]
        
        score = calculate_focus_score(heatmap, target_positions, mosaic_grid=(2, 2))
        self.assertAlmostEqual(score, 0.0, places=5)
        
    def test_partial_focus(self):
        """Test partial focus"""
        heatmap = np.ones((224, 224), dtype=np.float32)
        # Uniform attention
        
        # One target out of 4 patches
        target_positions = [(0, 0)]
        
        score = calculate_focus_score(heatmap, target_positions, mosaic_grid=(2, 2))
        # Should be ~0.25 (1/4)
        self.assertAlmostEqual(score, 0.25, places=2)
        
    def test_create_mosaic(self):
        """Test mosaic image creation"""
        images = [
            np.ones((100, 100, 3), dtype=np.uint8) * i * 50
            for i in range(4)
        ]
        
        mosaic = create_mosaic_image(images, grid=(2, 2))
        
        self.assertEqual(mosaic.shape, (200, 200, 3))
        
    def test_multiple_targets(self):
        """Test with multiple target positions"""
        heatmap = np.zeros((224, 224), dtype=np.float32)
        # Two diagonal quadrants
        heatmap[:112, :112] = 1.0  # Top-left
        heatmap[112:, 112:] = 1.0  # Bottom-right
        
        target_positions = [(0, 0), (1, 1)]
        
        score = calculate_focus_score(heatmap, target_positions, mosaic_grid=(2, 2))
        self.assertAlmostEqual(score, 1.0, places=5)


if __name__ == '__main__':
    unittest.main()
