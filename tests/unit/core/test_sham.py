"""
Unit tests for SHAM core module

Tests the main SHAM algorithm functions including:
- calculate_gradcam()
- calculate_shap()
- calculate_sham()
- normalize_heatmap()
"""

import unittest
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from src.core.sham import (
    calculate_sham,
    normalize_heatmap,
    get_target_layer_for_model
)


class TestSHAMCore(unittest.TestCase):
    """Test core SHAM functionality"""
    
    def setUp(self):
        """Set up test fixtures"""
        # Create sample heatmaps
        self.heatmap_gc = np.random.rand(224, 224).astype(np.float32)
        self.heatmap_shap = np.random.rand(224, 224).astype(np.float32)
        
    def test_normalize_heatmap_basic(self):
        """Test heatmap normalization"""
        heatmap = np.array([[0, 5], [10, 15]], dtype=np.float32)
        normalized = normalize_heatmap(heatmap)
        
        # Check range [0, 1]
        self.assertGreaterEqual(normalized.min(), 0.0)
        self.assertLessEqual(normalized.max(), 1.0)
        
        # Check max is 1.0
        self.assertAlmostEqual(normalized.max(), 1.0, places=5)
        
    def test_normalize_heatmap_positive_only(self):
        """Test normalization with keep_positive_only flag"""
        heatmap = np.array([[-5, 0], [5, 10]], dtype=np.float32)
        normalized = normalize_heatmap(heatmap, keep_positive_only=True)
        
        # All values should be >= 0
        self.assertTrue(np.all(normalized >= 0))
        
    def test_calculate_sham_basic(self):
        """Test basic SHAM calculation"""
        alpha = 0.7
        gamma = 0.9
        
        sham_heatmap = calculate_sham(
            self.heatmap_gc,
            self.heatmap_shap,
            alpha=alpha,
            gamma=gamma
        )
        
        # Check output shape
        self.assertEqual(sham_heatmap.shape, (224, 224))
        
        # Check output type
        self.assertEqual(sham_heatmap.dtype, np.float32)
        
        # Check range [0, 1] approximately
        self.assertGreaterEqual(sham_heatmap.min(), 0.0)
        self.assertLessEqual(sham_heatmap.max(), 1.0)
        
    def test_calculate_sham_alpha_extremes(self):
        """Test SHAM with alpha=0 and alpha=1"""
        # Alpha = 1.0 (pure Grad-CAM)
        sham_gc = calculate_sham(self.heatmap_gc, self.heatmap_shap, alpha=1.0)
        self.assertIsNotNone(sham_gc)
        
        # Alpha = 0.0 (pure SHAP)
        sham_shap = calculate_sham(self.heatmap_gc, self.heatmap_shap, alpha=0.0)
        self.assertIsNotNone(sham_shap)
        
        # They should be different
        self.assertFalse(np.array_equal(sham_gc, sham_shap))
        
    def test_calculate_sham_with_denoising(self):
        """Test SHAM with denoising threshold"""
        sham_with_denoise = calculate_sham(
            self.heatmap_gc,
            self.heatmap_shap,
            alpha=0.7,
            denoise_threshold=0.1
        )
        
        sham_without_denoise = calculate_sham(
            self.heatmap_gc,
            self.heatmap_shap,
            alpha=0.7,
            denoise_threshold=0.0
        )
        
        # Denoised should have more zeros
        zeros_with = np.sum(sham_with_denoise == 0)
        zeros_without = np.sum(sham_without_denoise == 0)
        self.assertGreater(zeros_with, zeros_without)
        
    def test_get_target_layer_convnext(self):
        """Test target layer detection for ConvNeXt"""
        # Create a mock model with correct ConvNeXt structure
        
        class MockBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(1, 1, 1)
        
        class MockStage(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([MockBlock()])
        
        class MockConvNeXt(nn.Module):
            def __init__(self):
                super().__init__()
                self.stages = nn.ModuleList([MockStage()])
        
        model = MockConvNeXt()
        target_layer = get_target_layer_for_model(model, 'convnext_base')
        
        # Should return the last block of the last stage
        self.assertIsNotNone(target_layer)
        self.assertIsInstance(target_layer, MockBlock)


class TestSHAMEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""
    
    def test_zero_heatmaps(self):
        """Test with all-zero heatmaps"""
        heatmap_gc = np.zeros((224, 224), dtype=np.float32)
        heatmap_shap = np.zeros((224, 224), dtype=np.float32)
        
        sham = calculate_sham(heatmap_gc, heatmap_shap, alpha=0.5)
        
        # Should handle gracefully
        self.assertEqual(sham.shape, (224, 224))
        self.assertTrue(np.all(sham == 0))
        
    def test_constant_heatmaps(self):
        """Test with constant value heatmaps"""
        heatmap_gc = np.ones((224, 224), dtype=np.float32) * 5.0
        heatmap_shap = np.ones((224, 224), dtype=np.float32) * 3.0
        
        sham = calculate_sham(heatmap_gc, heatmap_shap, alpha=0.5)
        
        # Should handle gracefully
        self.assertEqual(sham.shape, (224, 224))


if __name__ == '__main__':
    unittest.main()
