"""
Quick script to train the ML model
Run this once to train the model before using the Flask app
"""

import sys
import os

# Add ml_model to path
sys.path.insert(0, os.path.dirname(__file__))

from ml_model.train_model import main

if __name__ == '__main__':
    print("Starting model training...")
    main()
