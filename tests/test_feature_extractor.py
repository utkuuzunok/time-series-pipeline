import pytest
import math
from data_pipeline.feature_extractor import compute_sliding_features

def test_static_array():
    # A window of all 2.0s should have an RMS of 2.0, variance of 0.0, and P2P of 0.0
    timestamps = [1.0, 2.0, 3.0, 4.0, 5.0]
    values = [2.0, 2.0, 2.0, 2.0, 2.0]
    
    result = compute_sliding_features(timestamps, values, window_size=3, step_size=1)
    
    assert len(result["timestamps"]) == 3
    # The timestamps should be the last of each window
    assert result["timestamps"] == [3.0, 4.0, 5.0]
    
    for rms in result["rms"]:
        assert math.isclose(rms, 2.0)
        
    for p2p in result["p2p"]:
        assert math.isclose(p2p, 0.0)
        
    for var in result["variance"]:
        assert math.isclose(var, 0.0)

def test_varying_array():
    # Simple varying array: [1.0, 2.0, 3.0, 4.0, 5.0]
    # Window size 3, step size 1
    # Windows:
    # 1: [1.0, 2.0, 3.0] -> mean=2.0. Var: ((1-2)^2 + (2-2)^2 + (3-2)^2)/3 = (1 + 0 + 1)/3 = 2/3. RMS: sqrt((1+4+9)/3) = sqrt(14/3). P2P: 3-1 = 2
    # 2: [2.0, 3.0, 4.0] -> mean=3.0. Var: (1+0+1)/3 = 2/3. RMS: sqrt((4+9+16)/3) = sqrt(29/3). P2P: 4-2 = 2
    timestamps = [0.1, 0.2, 0.3, 0.4, 0.5]
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    
    result = compute_sliding_features(timestamps, values, window_size=3, step_size=1)
    
    assert result["timestamps"] == [0.3, 0.4, 0.5]
    
    assert math.isclose(result["variance"][0], 2/3)
    assert math.isclose(result["variance"][1], 2/3)
    assert math.isclose(result["variance"][2], 2/3)
    
    assert math.isclose(result["rms"][0], math.sqrt(14/3))
    assert math.isclose(result["rms"][1], math.sqrt(29/3))
    assert math.isclose(result["rms"][2], math.sqrt(50/3))
    
    assert result["p2p"] == [2.0, 2.0, 2.0]

def test_step_size():
    # Test with step size 2
    timestamps = [1.0, 2.0, 3.0, 4.0, 5.0]
    values = [1.0, 1.0, 1.0, 1.0, 1.0]
    
    # Windows of size 2, step 2
    # w1: [1.0, 1.0] (t=2.0)
    # w2: [1.0, 1.0] (t=4.0)
    # Total windows: 2
    result = compute_sliding_features(timestamps, values, window_size=2, step_size=2)
    
    assert result["timestamps"] == [2.0, 4.0]
    assert len(result["rms"]) == 2

def test_input_shorter_than_window():
    timestamps = [1.0, 2.0]
    values = [1.0, 2.0]
    
    with pytest.raises(ValueError, match="Input length is shorter than window_size"):
        compute_sliding_features(timestamps, values, window_size=3)

def test_mismatched_lengths():
    timestamps = [1.0, 2.0, 3.0]
    values = [1.0, 2.0]
    
    with pytest.raises(ValueError, match="same length"):
        compute_sliding_features(timestamps, values, window_size=2)

def test_invalid_window_or_step():
    timestamps = [1.0, 2.0]
    values = [1.0, 2.0]
    
    with pytest.raises(ValueError, match="window_size must be greater than 0"):
        compute_sliding_features(timestamps, values, window_size=0)
        
    with pytest.raises(ValueError, match="window_size must be greater than 0"):
        compute_sliding_features(timestamps, values, window_size=-1)

    with pytest.raises(ValueError, match="step_size must be greater than 0"):
        compute_sliding_features(timestamps, values, window_size=1, step_size=0)
