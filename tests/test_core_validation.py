"""
Unit tests for core data validation functionality.

Tests the DataValidator class with clinical ML compliance,
PHI detection, and security features.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os

# Import from the reorganized structure
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.evakit.core.validators import DataValidator
from src.evakit.config import DataValidationResult, PredictionType


class TestDataValidator:
    """Test suite for DataValidator class."""
    
    @pytest.fixture
    def validator(self):
        """Create a standard validator instance."""
        return DataValidator(clinical_mode=True, phi_detection=True)
        
    @pytest.fixture
    def valid_data(self):
        """Create valid test data."""
        np.random.seed(42)
        n = 1000
        return pd.DataFrame({
            'id': range(n),
            'predicted': np.random.beta(2, 5, n),  # Realistic probability distribution
            'actual': np.random.binomial(1, 0.15, n)  # 15% prevalence
        })
    
    @pytest.fixture  
    def minimal_valid_data(self):
        """Create minimal valid data for edge testing."""
        return pd.DataFrame({
            'predicted': [0.1, 0.3, 0.7, 0.9],
            'actual': [0, 0, 1, 1]
        })
        
    def test_valid_data_passes(self, validator, valid_data):
        """Test that valid clinical data passes validation."""
        df_processed, result = validator.validate(valid_data)
        
        assert result.is_valid
        assert result.n_samples == 1000
        assert result.prediction_type == PredictionType.CONTINUOUS
        assert 0.10 <= result.prevalence <= 0.20  # Around 15%
        assert len(result.errors) == 0
        
    def test_missing_required_columns(self, validator):
        """Test validation fails with missing required columns."""
        invalid_data = pd.DataFrame({'id': [1, 2, 3], 'predicted': [0.1, 0.5, 0.9]})
        
        df_processed, result = validator.validate(invalid_data)
        
        assert not result.is_valid
        assert any('Missing required columns' in error for error in result.errors)
        
    def test_empty_dataframe(self, validator):
        """Test validation handles empty dataframe gracefully."""
        empty_data = pd.DataFrame()
        
        df_processed, result = validator.validate(empty_data)
        
        assert not result.is_valid
        assert any('empty' in error.lower() for error in result.errors)
        
    def test_invalid_actual_values(self, validator):
        """Test validation catches invalid actual values."""
        invalid_data = pd.DataFrame({
            'id': [1, 2, 3, 4],
            'predicted': [0.1, 0.5, 0.8, 0.9],
            'actual': [0, 1, 2, -1]  # Invalid values
        })
        
        df_processed, result = validator.validate(invalid_data)
        
        assert not result.is_valid
        assert any('actual' in error and ('0 and 1' in error) for error in result.errors)
        
    def test_out_of_range_predictions(self, validator):
        """Test validation catches out-of-range predictions."""
        invalid_data = pd.DataFrame({
            'id': [1, 2, 3, 4],
            'predicted': [-0.1, 0.5, 1.5, 2.0],  # Out of [0,1] range
            'actual': [0, 1, 0, 1]
        })
        
        df_processed, result = validator.validate(invalid_data)
        
        assert not result.is_valid
        assert any('must be in [0, 1]' in error for error in result.errors)
        
    def test_missing_values_handling(self, validator):
        """Test handling of missing values."""
        data_with_na = pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'predicted': [0.1, np.nan, 0.8, 0.9, 0.2],
            'actual': [0, 1, np.nan, 1, 0]
        })
        
        df_processed, result = validator.validate(data_with_na)
        
        assert not result.is_valid
        assert any('missing values' in error for error in result.errors)
        
    def test_clinical_sample_size_requirements(self, validator):
        """Test clinical mode sample size validation."""
        small_data = pd.DataFrame({
            'id': range(20),  # Below clinical minimum
            'predicted': np.random.rand(20),
            'actual': [1] * 5 + [0] * 15
        })
        
        df_processed, result = validator.validate(small_data)
        
        # Should be valid but with warnings in clinical mode
        assert result.is_valid  
        assert any('clinical minimum' in warning for warning in result.warnings)
        
    def test_clinical_event_requirements(self, validator):
        """Test clinical mode minimum events validation."""
        low_events_data = pd.DataFrame({
            'id': range(100),
            'predicted': np.random.rand(100),
            'actual': [1] * 5 + [0] * 95  # Only 5 events
        })
        
        df_processed, result = validator.validate(low_events_data)
        
        assert result.is_valid
        assert any('positive cases below clinical minimum' in warning for warning in result.warnings)
        
    def test_id_column_auto_generation(self, validator, minimal_valid_data):
        """Test automatic ID column generation."""
        # Remove ID column
        data_no_id = minimal_valid_data.drop('id', axis=1, errors='ignore')
        
        df_processed, result = validator.validate(data_no_id)
        
        assert 'id' in df_processed.columns
        assert any('synthetic ID' in warning for warning in result.warnings)
        
    def test_binary_prediction_detection(self, validator):
        """Test binary prediction type detection."""
        binary_data = pd.DataFrame({
            'id': [1, 2, 3, 4],
            'predicted': [0, 1, 0, 1],  # Binary predictions
            'actual': [0, 1, 0, 1]
        })
        
        df_processed, result = validator.validate(binary_data)
        
        assert result.prediction_type == PredictionType.BINARY
        
    def test_duplicate_id_detection(self, validator):
        """Test duplicate ID detection."""
        duplicate_id_data = pd.DataFrame({
            'id': [1, 2, 2, 3],  # Duplicate ID
            'predicted': [0.1, 0.5, 0.8, 0.9],
            'actual': [0, 1, 0, 1]
        })
        
        df_processed, result = validator.validate(duplicate_id_data)
        
        assert not result.is_valid
        assert any('duplicate IDs' in error for error in result.errors)
        
    def test_phi_detection(self, validator):
        """Test basic PHI detection functionality."""
        # Create data with potential PHI patterns
        phi_data = pd.DataFrame({
            'id': ['123-45-6789', 'normal_id_2', 'normal_id_3'],  # SSN-like pattern
            'predicted': [0.1, 0.5, 0.8],
            'actual': [0, 1, 0]
        })
        
        df_processed, result = validator.validate(phi_data)
        
        # Should be valid but with PHI warnings
        assert result.is_valid
        assert any('PHI detected' in warning for warning in result.warnings)
        
    def test_non_clinical_mode(self):
        """Test validator behavior in non-clinical mode."""
        non_clinical_validator = DataValidator(clinical_mode=False)
        
        small_data = pd.DataFrame({
            'id': range(20),
            'predicted': np.random.rand(20),
            'actual': [1] * 3 + [0] * 17
        })
        
        df_processed, result = non_clinical_validator.validate(small_data)
        
        # Should have different warning thresholds
        assert result.is_valid
        # Should not have clinical-specific warnings
        assert not any('clinical minimum' in warning for warning in result.warnings)
        
    def test_strict_validation_mode(self, minimal_valid_data):
        """Test strict validation mode converts warnings to errors."""
        strict_validator = DataValidator(clinical_mode=True, strict_validation=True)
        
        # Small dataset that would normally generate warnings
        small_data = minimal_valid_data.head(2)  # Only 2 samples
        
        df_processed, result = strict_validator.validate(small_data)
        
        # Should fail in strict mode due to sample size
        assert not result.is_valid
        assert any('clinical minimum' in error for error in result.errors)
        
    def test_extreme_prevalence_warnings(self, validator):
        """Test warnings for extreme prevalence values."""
        # Very low prevalence
        low_prev_data = pd.DataFrame({
            'id': range(1000),
            'predicted': np.random.rand(1000),
            'actual': [1] * 2 + [0] * 998  # 0.2% prevalence
        })
        
        df_processed, result = validator.validate(low_prev_data)
        
        assert result.is_valid
        assert any('low prevalence' in warning.lower() for warning in result.warnings)
        
    def test_prediction_variance_warnings(self, validator):
        """Test warnings for low prediction variance."""
        low_variance_data = pd.DataFrame({
            'id': range(100),
            'predicted': [0.5] * 100,  # No variance
            'actual': [1] * 15 + [0] * 85
        })
        
        df_processed, result = validator.validate(low_variance_data)
        
        assert result.is_valid
        assert any('low variance' in warning.lower() for warning in result.warnings)
        
    def test_file_security_validation(self, validator):
        """Test file security validation features."""
        # Create a temporary file for testing
        with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp_file:
            tmp_path = tmp_file.name
            
        try:
            # Test file security validation
            security_warnings = validator.validate_file_security(tmp_path)
            
            # Should detect temporary file location
            assert any('temporary directory' in warning for warning in security_warnings)
            
        finally:
            # Clean up
            os.unlink(tmp_path)


class TestValidationEdgeCases:
    """Test edge cases and error conditions."""
    
    @pytest.fixture
    def validator(self):
        return DataValidator(clinical_mode=True)
    
    def test_infinite_values_in_predictions(self, validator):
        """Test handling of infinite values."""
        infinite_data = pd.DataFrame({
            'id': [1, 2, 3, 4],
            'predicted': [0.1, np.inf, -np.inf, 0.9],
            'actual': [0, 1, 0, 1]
        })
        
        df_processed, result = validator.validate(infinite_data)
        
        assert not result.is_valid
        assert any('non-finite' in error for error in result.errors)
        
    def test_all_same_predictions(self, validator):
        """Test handling when all predictions are identical."""
        same_pred_data = pd.DataFrame({
            'id': range(100),
            'predicted': [0.7] * 100,
            'actual': [1] * 20 + [0] * 80
        })
        
        df_processed, result = validator.validate(same_pred_data)
        
        assert result.is_valid
        assert any('variance' in warning.lower() for warning in result.warnings)
        
    def test_all_positive_outcomes(self, validator):
        """Test handling when all outcomes are positive."""
        all_positive_data = pd.DataFrame({
            'id': range(100),
            'predicted': np.random.rand(100),
            'actual': [1] * 100
        })
        
        df_processed, result = validator.validate(all_positive_data)
        
        assert result.is_valid
        assert result.prevalence == 1.0
        assert any('high prevalence' in warning.lower() for warning in result.warnings)
        
    def test_model_column_validation(self, validator):
        """Test validation with model_name column."""
        multi_model_data = pd.DataFrame({
            'id': [1, 2, 3, 4, 1, 2, 3, 4],
            'model_name': ['ModelA'] * 4 + ['ModelB'] * 4,
            'predicted': np.random.rand(8),
            'actual': [0, 1, 0, 1, 1, 0, 1, 0]
        })
        
        df_processed, result = validator.validate(multi_model_data)
        
        assert result.is_valid
        assert result.has_model_column
        assert len(result.unique_models) == 2
        assert 'ModelA' in result.unique_models
        assert 'ModelB' in result.unique_models


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
