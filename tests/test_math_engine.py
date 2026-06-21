# pyrefly: ignore [missing-import]  
import pytest
import math
# pyrefly: ignore [missing-import]
from data_pipeline.math_engine import moving_average_filter, low_pass_filter


def test_moving_average_calculates_correctly():
    """Verify that a step signal is smoothed exactly as mathematically expected."""
    raw_data = [0.0, 0.0, 10.0, 10.0]
    window = 2

    output = moving_average_filter(raw_data, window_size=window)

    # Theoretical steps: [0.0, (0+0)/2, (0+10)/2, (10+10)/2] -> [0.0, 0.0, 5.0, 10.0]
    expected = [0.0, 0.0, 5.0, 10.0]

    assert output == pytest.approx(expected, abs=1e-6)


def test_moving_average_negative_window_raises_error():
    """Ensure the system refuses to run with invalid physical parameters."""
    with pytest.raises(ValueError):
        moving_average_filter([1.0, 2.0, 3.0], window_size=-3)


def test_low_pass_filter_calculates_correctly():
    """Verify that adaptive exponential smoothing correctly tracks a simple step signal."""
    # We want alpha = 0.5. 
    # alpha = dt / (tau + dt) => dt = tau for alpha=0.5
    # tau = 1 / (2 * pi * cutoff_freq)
    # Let cutoff_freq = 1 / (2 * pi), then tau = 1.0. 
    # If dt = 1.0, alpha = 0.5.
    
    timestamps = [0.0, 1.0, 2.0, 3.0]
    raw_data = [0.0, 0.0, 10.0, 10.0]
    cutoff_freq = 1.0 / (2.0 * math.pi)
    
    output = low_pass_filter(timestamps, raw_data, cutoff_freq=cutoff_freq)
    
    # Expected: 
    # y[0] = 0.0
    # y[1] = 0.5*0.0 + 0.5*0.0 = 0.0
    # y[2] = 0.5*10.0 + 0.5*0.0 = 5.0
    # y[3] = 0.5*10.0 + 0.5*5.0 = 7.5
    expected = [0.0, 0.0, 5.0, 7.5]
    
    assert output == pytest.approx(expected, abs=1e-6)


def test_low_pass_filter_invalid_cutoff():
    """Ensure the system refuses to run with invalid cutoff frequency."""
    timestamps = [0.0, 1.0, 2.0]
    values = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="Filter cutoff frequency must be greater than 0.0"):
        low_pass_filter(timestamps, values, cutoff_freq=-0.1)
    
    with pytest.raises(ValueError, match="Filter cutoff frequency must be greater than 0.0"):
        low_pass_filter(timestamps, values, cutoff_freq=0.0)

def test_low_pass_filter_mismatched_lengths():
    """Ensure the system raises an error if timestamps and values length differ."""
    timestamps = [0.0, 1.0]
    values = [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="Timestamps and values must have the same length"):
        low_pass_filter(timestamps, values, cutoff_freq=1.0)