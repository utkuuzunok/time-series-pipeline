import math

def compute_sliding_features(timestamps: list[float], values: list[float], window_size: int, step_size: int = 1) -> dict[str, list[float]]:
    """
    Computes rolling statistics (RMS, P2P, Variance) over a sliding window.

    Args:
        timestamps: List of timestamps corresponding to the values.
        values: List of time-series values.
        window_size: The number of elements in each sliding window.
        step_size: The number of elements to advance the window by each step.

    Returns:
        A dictionary containing lists of computed features and corresponding timestamps.
    """
    if len(timestamps) != len(values):
        raise ValueError("timestamps and values must have the same length")
    
    if window_size <= 0:
        raise ValueError("window_size must be greater than 0")
        
    if step_size <= 0:
        raise ValueError("step_size must be greater than 0")

    if len(values) < window_size:
        raise ValueError("Input length is shorter than window_size")

    result_timestamps = []
    rms_list = []
    p2p_list = []
    variance_list = []

    n = len(values)
    i = 0

    while i + window_size <= n:
        window_values = values[i : i + window_size]
        # Use the timestamp at the end of the window to represent the current time
        window_timestamp = timestamps[i + window_size - 1]
        
        # Calculate RMS
        rms = math.sqrt(sum(v ** 2 for v in window_values) / window_size)
        
        # Calculate P2P
        p2p = max(window_values) - min(window_values)
        
        # Calculate Variance
        mean = sum(window_values) / window_size
        variance = sum((v - mean) ** 2 for v in window_values) / window_size
        
        result_timestamps.append(window_timestamp)
        rms_list.append(rms)
        p2p_list.append(p2p)
        variance_list.append(variance)
        
        i += step_size

    return {
        "timestamps": result_timestamps,
        "rms": rms_list,
        "p2p": p2p_list,
        "variance": variance_list
    }
