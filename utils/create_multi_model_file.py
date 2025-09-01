#!/usr/bin/env python3
"""
Create a multi-model file for testing compare-multi functionality.
"""

import pandas as pd
import numpy as np

# Generate sample data for multi-model testing
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.generate_sample_data import generate_realistic_sample_data
df = generate_realistic_sample_data(
    n_samples=100,
    prevalence=0.15,
    auc_target=0.75,
    random_seed=42,
    output_path=None  # Don't save intermediate file
)

# Create Model A data (original)
model_a = df.copy()
model_a['model_name'] = 'ModelA'

# Create Model B data (slightly modify predictions to simulate different model)
model_b = df.copy()
# Add some noise and slight bias to create different model performance
np.random.seed(123)
noise = np.random.normal(0, 0.05, len(model_b))
bias = 0.02
model_b['predicted'] = np.clip(model_b['predicted'] + noise + bias, 0, 1)
model_b['model_name'] = 'ModelB'

# Combine both models
multi_model_df = pd.concat([model_a, model_b], ignore_index=True)

# Reorder columns
multi_model_df = multi_model_df[['id', 'model_name', 'predicted', 'actual']]

# Save to file
output_path = './test_outputs/multi_model_test.csv'
multi_model_df.to_csv(output_path, index=False)

print(f"Created multi-model file with {len(multi_model_df)} rows")
print(f"Models: {multi_model_df['model_name'].unique()}")
print(f"Records per model: {multi_model_df['model_name'].value_counts().to_dict()}")
print("\nFirst few rows:")
print(multi_model_df.head(10))
