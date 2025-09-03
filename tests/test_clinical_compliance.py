"""
Clinical ML compliance and regulatory testing.

Tests specific to clinical machine learning requirements including:
- Clinical sample size validation
- PHI detection and privacy compliance  
- Audit trail verification
- Regulatory compliance features
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import json
import logging

# Import from the reorganized structure
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.evakit.core.validators import DataValidator
from src.evakit.core.pipeline import EvaluationPipeline
from src.evakit.config import EvalConfig, ModelMetadata, ModelType


class TestClinicalCompliance:
    """Test suite for clinical ML compliance features."""
    
    @pytest.fixture
    def clinical_validator(self):
        """Create validator with strict clinical compliance."""
        return DataValidator(
            clinical_mode=True,
            phi_detection=True,
            strict_validation=False
        )
    
    @pytest.fixture
    def strict_clinical_validator(self):
        """Create validator with strict clinical compliance."""
        return DataValidator(
            clinical_mode=True,
            phi_detection=True,
            strict_validation=True
        )
    
    def test_clinical_sample_size_thresholds(self, clinical_validator):
        """Test clinical sample size requirements are enforced."""
        # Below clinical minimum (50 samples)
        small_clinical_data = pd.DataFrame({
            'id': range(30),
            'predicted': np.random.rand(30),
            'actual': [1] * 5 + [0] * 25
        })
        
        df_processed, result = clinical_validator.validate(small_clinical_data)
        
        assert result.is_valid  # Should be valid but with warnings
        assert any('clinical minimum' in warning for warning in result.warnings)
        assert any('50' in warning for warning in result.warnings)  # Should mention threshold
    
    def test_clinical_event_count_requirements(self, clinical_validator):
        """Test minimum positive case requirements."""
        # Below 10 positive cases
        low_events_data = pd.DataFrame({
            'id': range(100),
            'predicted': np.random.rand(100), 
            'actual': [1] * 5 + [0] * 95  # Only 5 positive cases
        })
        
        df_processed, result = clinical_validator.validate(low_events_data)
        
        assert result.is_valid
        assert any('positive cases below clinical minimum' in warning for warning in result.warnings)
        assert any('10' in warning for warning in result.warnings)
    
    def test_strict_clinical_validation_fails(self, strict_clinical_validator):
        """Test strict clinical validation converts warnings to errors."""
        inadequate_data = pd.DataFrame({
            'id': range(20),  # Below minimum
            'predicted': np.random.rand(20),
            'actual': [1] * 3 + [0] * 17  # Below minimum events
        })
        
        df_processed, result = strict_clinical_validator.validate(inadequate_data)
        
        assert not result.is_valid
        assert len(result.errors) > 0
        assert any('clinical minimum' in error for error in result.errors)
    
    def test_clinical_prevalence_boundaries(self, clinical_validator):
        """Test clinical prevalence threshold warnings."""
        # Very low prevalence (0.2%)
        low_prev_data = pd.DataFrame({
            'id': range(1000),
            'predicted': np.random.rand(1000),
            'actual': [1] * 2 + [0] * 998
        })
        
        df_processed, result = clinical_validator.validate(low_prev_data)
        
        assert result.is_valid
        assert result.prevalence < 0.005
        assert any('very low prevalence' in warning.lower() for warning in result.warnings)
        
        # Very high prevalence (97%)
        high_prev_data = pd.DataFrame({
            'id': range(100),
            'predicted': np.random.rand(100),
            'actual': [1] * 97 + [0] * 3
        })
        
        df_processed, result = clinical_validator.validate(high_prev_data)
        
        assert result.is_valid
        assert result.prevalence > 0.95
        assert any('very high prevalence' in warning.lower() for warning in result.warnings)


class TestPHIDetection:
    """Test PHI detection and privacy compliance."""
    
    @pytest.fixture
    def phi_validator(self):
        return DataValidator(phi_detection=True)
    
    def test_ssn_pattern_detection(self, phi_validator):
        """Test detection of Social Security Number patterns."""
        phi_data = pd.DataFrame({
            'patient_id': ['123-45-6789', '987-65-4321', 'NORMAL_ID_123'],
            'predicted': [0.1, 0.5, 0.8],
            'actual': [0, 1, 0]
        })
        
        df_processed, result = phi_validator.validate(phi_data)
        
        assert result.is_valid
        assert any('PHI detected' in warning for warning in result.warnings)
        assert any('patient_id' in warning for warning in result.warnings)
    
    def test_email_pattern_detection(self, phi_validator):
        """Test detection of email patterns."""
        phi_data = pd.DataFrame({
            'contact_info': ['patient@email.com', 'doctor@hospital.org', 'normal_text'],
            'predicted': [0.1, 0.5, 0.8], 
            'actual': [0, 1, 0]
        })
        
        df_processed, result = phi_validator.validate(phi_data)
        
        assert result.is_valid
        assert any('PHI detected' in warning for warning in result.warnings)
    
    def test_phi_column_name_detection(self, phi_validator):
        """Test detection of PHI-indicative column names."""
        suspicious_data = pd.DataFrame({
            'patient_name': ['John', 'Jane', 'Bob'],
            'social_security': ['xxx', 'yyy', 'zzz'],
            'predicted': [0.1, 0.5, 0.8],
            'actual': [0, 1, 0]
        })
        
        df_processed, result = phi_validator.validate(suspicious_data)
        
        assert result.is_valid
        assert any('column names may indicate PHI' in warning.lower() for warning in result.warnings)
    
    def test_long_id_detection(self, phi_validator):
        """Test detection of potentially identifying long IDs."""
        long_id_data = pd.DataFrame({
            'id': ['VERY_LONG_PATIENT_IDENTIFIER_12345', 'SHORT_ID', '12345'],
            'predicted': [0.1, 0.5, 0.8],
            'actual': [0, 1, 0]
        })
        
        df_processed, result = phi_validator.validate(long_id_data)
        
        assert result.is_valid
        assert any('long identifiers' in warning for warning in result.warnings)
    
    def test_clean_data_no_phi_warnings(self, phi_validator):
        """Test that clean data doesn't trigger PHI warnings."""
        clean_data = pd.DataFrame({
            'id': ['P001', 'P002', 'P003'],
            'predicted': [0.1, 0.5, 0.8],
            'actual': [0, 1, 0]
        })
        
        df_processed, result = phi_validator.validate(clean_data)
        
        assert result.is_valid
        # Should not have PHI-related warnings
        phi_warnings = [w for w in result.warnings if 'PHI' in w or 'phi' in w.lower()]
        assert len(phi_warnings) == 0


class TestAuditTrail:
    """Test audit trail and logging compliance."""
    
    @pytest.fixture
    def temp_output_dir(self):
        """Create temporary output directory."""
        temp_dir = Path(tempfile.mkdtemp())
        yield temp_dir
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)
    
    @pytest.fixture
    def audit_pipeline(self, temp_output_dir):
        """Create pipeline configured for audit compliance."""
        config = EvalConfig(
            output_dir=temp_output_dir,
            bootstrap_enabled=False,  # Faster for testing
            generate_plots=False,     # Faster for testing
            verbose=True
        )
        return EvaluationPipeline(config=config)
    
    def test_audit_logging_enabled(self, audit_pipeline, caplog):
        """Test that audit logging captures required information."""
        test_data = pd.DataFrame({
            'id': range(100),
            'predicted': np.random.rand(100),
            'actual': np.random.binomial(1, 0.15, 100)
        })
        
        metadata = ModelMetadata(
            name="Test_Clinical_Model",
            model_type=ModelType.LOGISTIC_REGRESSION,
            version="1.0.0"
        )
        
        with caplog.at_level(logging.INFO):
            results = audit_pipeline.run_complete_evaluation(test_data, metadata)
        
        # Verify audit trail elements are logged
        log_messages = [record.message for record in caplog.records]
        
        assert any('clinical ML evaluation' in msg.lower() for msg in log_messages)
        assert any('model_name' in str(record.extra) for record in caplog.records if hasattr(record, 'extra'))
        assert any('audit' in str(record.extra) for record in caplog.records if hasattr(record, 'extra'))
    
    def test_model_metadata_preservation(self, audit_pipeline, temp_output_dir):
        """Test that model metadata is preserved for audit trail."""
        test_data = pd.DataFrame({
            'id': range(50),
            'predicted': np.random.rand(50),
            'actual': [1] * 10 + [0] * 40
        })
        
        metadata = ModelMetadata(
            name="Audited_Model",
            model_type=ModelType.NEURAL_NETWORK,
            features=["feature1", "feature2", "feature3"],
            training_dataset="Clinical_Dataset_v2",
            version="2.1.0",
            notes="Clinical validation study"
        )
        
        results = audit_pipeline.run_complete_evaluation(test_data, metadata)
        audit_pipeline.save_results(results, temp_output_dir)
        
        # Verify metadata is saved in results
        summary_file = temp_output_dir / 'metrics_summary.json'
        assert summary_file.exists()
        
        with open(summary_file, 'r') as f:
            summary_data = json.load(f)
        
        assert summary_data['model_name'] == "Audited_Model"
        assert summary_data['model_type'] == "neural_network"
    
    def test_validation_error_audit_trail(self, audit_pipeline, caplog):
        """Test audit trail captures validation errors."""
        # Invalid data that should trigger validation errors
        invalid_data = pd.DataFrame({
            'predicted': [0.1, 1.5, -0.2, 0.8],  # Out of range values
            'actual': [0, 1, 0, 1]
        })
        
        metadata = ModelMetadata(name="Invalid_Test", model_type=ModelType.OTHER)
        
        with caplog.at_level(logging.ERROR):
            with pytest.raises((ValueError, RuntimeError)):
                audit_pipeline.run_complete_evaluation(invalid_data, metadata)
        
        # Verify error logging includes audit information
        error_logs = [record for record in caplog.records if record.levelname == 'ERROR']
        assert len(error_logs) > 0
        
        # Should include validation error details
        assert any('validation' in record.message.lower() for record in error_logs)


class TestSecurityCompliance:
    """Test security and file handling compliance."""
    
    def test_file_security_validation(self):
        """Test file security validation features."""
        validator = DataValidator()
        
        # Create temporary file for testing
        with tempfile.NamedTemporaryFile(delete=False, suffix='.csv', dir='/tmp') as tmp_file:
            tmp_path = Path(tmp_file.name)
        
        try:
            security_warnings = validator.validate_file_security(tmp_path)
            
            # Should detect temporary directory location
            assert any('temporary directory' in warning for warning in security_warnings)
            
            # Test large file warning
            # Create a mock large file scenario (without actually creating large file)
            import os
            original_stat = os.stat
            
            def mock_stat(path):
                result = original_stat(path)
                # Mock a large file (> 1GB)
                class MockStat:
                    def __init__(self, original):
                        for attr in dir(original):
                            if not attr.startswith('_'):
                                setattr(self, attr, getattr(original, attr))
                        self.st_size = 1500 * 1024 * 1024  # 1.5 GB
                
                return MockStat(result)
            
            os.stat = mock_stat
            try:
                large_file_warnings = validator.validate_file_security(tmp_path)
                assert any('large file' in warning.lower() for warning in large_file_warnings)
            finally:
                os.stat = original_stat
                
        finally:
            tmp_path.unlink(missing_ok=True)
    
    def test_secure_temp_file_handling(self):
        """Test secure temporary file handling recommendations."""
        validator = DataValidator()
        
        # Test various temporary directory patterns
        temp_patterns = [
            '/tmp/test_file.csv',
            '/var/tmp/data.csv', 
            '/Users/user/temp/clinical_data.csv',
            '/home/user/Temp/model_output.csv'
        ]
        
        for pattern in temp_patterns:
            warnings = validator.validate_file_security(Path(pattern))
            if 'tmp' in pattern.lower() or 'temp' in pattern.lower():
                assert any('temporary directory' in warning for warning in warnings)


class TestRegulatoryCompliance:
    """Test features specific to regulatory compliance."""
    
    def test_clinical_thresholds_documentation(self):
        """Test that clinical thresholds are properly documented."""
        validator = DataValidator(clinical_mode=True)
        
        # Verify clinical thresholds are set to reasonable values
        assert validator.MIN_SAMPLE_SIZE_CLINICAL == 50
        assert validator.MIN_EVENTS_CLINICAL == 10
        assert validator.MAX_PREVALENCE_CLINICAL == 0.95
        assert validator.MIN_PREVALENCE_CLINICAL == 0.005
    
    def test_statistical_validity_requirements(self):
        """Test statistical validity requirements for clinical use."""
        validator = DataValidator(clinical_mode=True)
        
        # Edge case: exactly at thresholds
        threshold_data = pd.DataFrame({
            'id': range(50),  # Exactly at minimum
            'predicted': np.random.rand(50),
            'actual': [1] * 10 + [0] * 40  # Exactly 10 events
        })
        
        df_processed, result = validator.validate(threshold_data)
        
        assert result.is_valid
        assert result.n_samples == 50
        assert result.n_events == 10
        
        # Should not have warnings at exact thresholds
        clinical_warnings = [w for w in result.warnings if 'clinical minimum' in w]
        assert len(clinical_warnings) == 0
    
    def test_balanced_dataset_requirements(self):
        """Test recommendations for balanced datasets."""
        validator = DataValidator(clinical_mode=True)
        
        # Imbalanced dataset with too few negative cases
        imbalanced_data = pd.DataFrame({
            'id': range(100),
            'predicted': np.random.rand(100),
            'actual': [1] * 95 + [0] * 5  # Only 5 negative cases
        })
        
        df_processed, result = validator.validate(imbalanced_data)
        
        assert result.is_valid
        assert any('negative cases' in warning for warning in result.warnings)
        assert any('balanced sampling' in warning for warning in result.warnings)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
