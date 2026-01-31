"""
Utility functions for I/O operations

Handles configuration loading, result saving, and directory management.
"""

import json
import csv
import yaml
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load YAML configuration file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_json(data: Dict, output_path: str, indent: int = 2):
    """
    Save dictionary as JSON file.
    
    Args:
        data: Dictionary to save
        output_path: Output file path
        indent: JSON indentation (default: 2)
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=indent)
    
    print(f"[INFO] Saved JSON to: {output_path}")


def save_csv(data: List[Dict], output_path: str):
    """
    Save list of dictionaries as CSV file.
    
    Args:
        data: List of dictionaries
        output_path: Output file path
    """
    if not data:
        print("[WARNING] No data to save to CSV")
        return
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False)
    
    print(f"[INFO] Saved CSV to: {output_path}")


def save_text(text: str, output_path: str):
    """
    Save text to file.
    
    Args:
        text: Text content
        output_path: Output file path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write(text)
    
    print(f"[INFO] Saved text to: {output_path}")


def create_output_directory(base_dir: str, subdir: str = None) -> Path:
    """
    Create output directory if it doesn't exist.
    
    Args:
        base_dir: Base directory path
        subdir: Optional subdirectory
        
    Returns:
        Path object
    """
    if subdir:
        output_dir = Path(base_dir) / subdir
    else:
        output_dir = Path(base_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def load_dataset_info(dataset_path: str) -> Dict:
    """
    Load dataset info.json file.
    
    Args:
        dataset_path: Path to dataset directory
        
    Returns:
        Dataset info dictionary
    """
    info_path = Path(dataset_path) / 'info.json'
    
    if not info_path.exists():
        print(f"[WARNING] Dataset info not found: {info_path}")
        return {}
    
    with open(info_path, 'r') as f:
        info = json.load(f)
    
    return info


__all__ = [
    'load_config',
    'save_json',
    'save_csv',
    'save_text',
    'create_output_directory',
    'load_dataset_info',
]
