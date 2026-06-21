import pytest
import math
from data_pipeline.anomaly_detector import detect_anomalies

def test_static_limits():
    timestamps = [1.0, 2.0, 3.0, 4.0, 5.0]
    values = [50.0, 10.0, 55.0, 90.0, 40.0]
    
    # limits: min 20, max 80
    alerts = detect_anomalies(timestamps, values, min_limit=20.0, max_limit=80.0)
    
    assert len(alerts) == 2
    
    assert alerts[0]["type"] == "MIN_LIMIT_VIOLATION"
    assert alerts[0]["timestamp"] == 2.0
    assert alerts[0]["value"] == 10.0
    assert alerts[0]["limit"] == 20.0
    
    assert alerts[1]["type"] == "MAX_LIMIT_VIOLATION"
    assert alerts[1]["timestamp"] == 4.0
    assert alerts[1]["value"] == 90.0
    assert alerts[1]["limit"] == 80.0

def test_rate_of_change():
    timestamps = [1.0, 2.0, 3.0, 3.5, 4.0]
    values = [10.0, 12.0, 15.0, 30.0, 31.0] # Spike between 3.0 and 3.5: rate = 15/0.5 = 30
    
    alerts = detect_anomalies(timestamps, values, max_rate=25.0)
    
    assert len(alerts) == 1
    assert alerts[0]["type"] == "RATE_OF_CHANGE_VIOLATION"
    assert alerts[0]["timestamp"] == 3.5
    assert alerts[0]["value"] == 30.0
    assert alerts[0]["limit"] == 25.0

def test_negative_rate_of_change():
    timestamps = [1.0, 2.0, 3.0]
    values = [50.0, 50.0, 10.0] # Drop of 40 in 1 unit: rate = -40, abs(rate) = 40
    
    alerts = detect_anomalies(timestamps, values, max_rate=30.0)
    
    assert len(alerts) == 1
    assert alerts[0]["type"] == "RATE_OF_CHANGE_VIOLATION"
    assert alerts[0]["timestamp"] == 3.0
    assert alerts[0]["value"] == -40.0
    assert alerts[0]["limit"] == 30.0

def test_instability_detection():
    timestamps = [1.0, 2.0, 3.0, 4.0]
    values = [10.0, 10.0, 10.0, 10.0]
    
    variance_timestamps = [2.0, 3.0, 4.0]
    variance_values = [0.1, 0.2, 5.0]
    
    alerts = detect_anomalies(
        timestamps, values,
        variance_timestamps=variance_timestamps,
        variance_values=variance_values,
        max_variance=2.0
    )
    
    assert len(alerts) == 1
    assert alerts[0]["type"] == "INSTABILITY_DETECTED"
    assert alerts[0]["timestamp"] == 4.0
    assert alerts[0]["value"] == 5.0
    assert alerts[0]["limit"] == 2.0

def test_missing_optional_arguments():
    timestamps = [1.0, 2.0]
    values = [10.0, 20.0]
    
    # Should not crash or alert
    alerts = detect_anomalies(timestamps, values)
    assert len(alerts) == 0

def test_length_mismatch_values():
    timestamps = [1.0, 2.0, 3.0]
    values = [10.0, 20.0]
    
    with pytest.raises(ValueError, match="timestamps and values must have the same length"):
        detect_anomalies(timestamps, values)

def test_length_mismatch_variance():
    timestamps = [1.0, 2.0]
    values = [10.0, 20.0]
    variance_timestamps = [1.0]
    variance_values = [0.1, 0.2]
    
    with pytest.raises(ValueError, match="variance_timestamps and variance_values must have the same length"):
        detect_anomalies(timestamps, values, variance_timestamps=variance_timestamps, variance_values=variance_values)

def test_zero_time_delta_handled_gracefully():
    timestamps = [1.0, 2.0, 2.0, 3.0]
    values = [10.0, 20.0, 30.0, 40.0]
    
    # Between index 1 and 2, time_delta is 0, should ignore calculation rather than crash.
    alerts = detect_anomalies(timestamps, values, max_rate=50.0)
    assert len(alerts) == 0
