# SHAM Test Suite

Comprehensive testing for SHAM project to ensure functionality before and after migration.

## Test Structure

```
tests/
├── run_tests.py              # Main test runner
├── unit/                     # Unit tests for individual modules
│   ├── core/
│   │   └── test_sham.py     # SHAM algorithm tests
│   ├── metrics/
│   │   └── test_metrics.py  # XAI metrics tests
│   └── utils/
│       └── test_utils.py    # Utility functions tests
├── integration/              # Integration tests for pipelines
│   └── test_pipelines.py    # Pipeline execution tests
└── fixtures/                 # Test data and fixtures
```

## Running Tests

### Run All Tests
```bash
python tests/run_tests.py
```

### Run Specific Test Suites
```bash
# Unit tests only
python tests/run_tests.py --unit

# Integration tests only
python tests/run_tests.py --integration

# Verbose output
python tests/run_tests.py --verbose
```

### Run Individual Test Files
```bash
# Test SHAM core
python -m unittest tests/unit/core/test_sham.py

# Test metrics
python -m unittest tests/unit/metrics/test_metrics.py

# Test pipelines
python -m unittest tests/integration/test_pipelines.py
```

## Test Coverage

### Unit Tests

#### Core Modules (`tests/unit/core/`)
- ✅ `test_sham.py` - SHAM algorithm
  - `calculate_sham()` with various alpha/gamma values
  - `normalize_heatmap()` with positive-only option
  - `get_target_layer_for_model()` for different architectures
  - Edge cases: zero heatmaps, constant values

#### Metrics (`tests/unit/metrics/`)
- ✅ `test_metrics.py` - All 5 XAI metrics
  - **IoU**: Perfect overlap, no overlap, partial overlap, thresholds
  - **Pointing Game**: Exact hits, misses, tolerance radius
  - **Focus Score**: Perfect focus, no focus, partial focus, mosaics
  - (Faithfulness and Insertion/Deletion tested in integration)

#### Utils (`tests/unit/utils/`)
- ⏳ `test_utils.py` - Utility functions (TODO)
  - Configuration loading
  - Visualization functions
  - I/O operations

### Integration Tests (`tests/integration/`)

- ✅ `test_pipelines.py` - End-to-end pipelines
  - `optimize_alpha.py` execution
  - `evaluate_sham.py` execution
  - Configuration loading
  - Output file generation

## Writing New Tests

### Unit Test Template
```python
import unittest
from src.module import function

class TestFeature(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures"""
        pass
    
    def test_basic_functionality(self):
        """Test description"""
        result = function(input)
        self.assertEqual(result, expected)
    
    def test_edge_case(self):
        """Test edge case"""
        pass

if __name__ == '__main__':
    unittest.main()
```

### Integration Test Template
```python
import unittest
import subprocess
import sys

class TestPipeline(unittest.TestCase):
    def test_pipeline_execution(self):
        """Test pipeline runs without errors"""
        result = subprocess.run(
            [sys.executable, 'src/pipelines/script.py', '--help'],
            capture_output=True,
            text=True
        )
        self.assertEqual(result.returncode, 0)
```

## Test Fixtures

Place test data in `tests/fixtures/`:
- Sample images (small CT scans)
- Sample masks
- Sample configurations
- Expected outputs

## CI/CD Integration

For automated testing:

```bash
# In CI pipeline
python tests/run_tests.py --verbose
```

## Troubleshooting

### Import Errors
Add project root to PYTHONPATH:
```bash
export PYTHONPATH="/root/kiet/Research/SHAM:$PYTHONPATH"
python tests/run_tests.py
```

### Missing Dependencies
```bash
pip install pytest pytest-cov  # Optional: for coverage
```

### Skipped Tests
Some integration tests are skipped if:
- Datasets not downloaded
- Model weights not available

This is normal for initial testing.

## Test Metrics

Track test coverage:
```bash
# With pytest (optional)
pytest tests/ --cov=src --cov-report=html

# With unittest and coverage
coverage run -m unittest discover tests/
coverage report
coverage html
```

## Next Steps

- [ ] Add more edge case tests
- [ ] Add performance benchmarks
- [ ] Add data validation tests
- [ ] Set up continuous integration
- [ ] Achieve 80%+ code coverage
