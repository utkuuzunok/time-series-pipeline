"""Computational core for signal processing algorithms."""

import math
from typing import List


def moving_average_filter(data: List[float], window_size: int) -> List[float]:
    """Smooths out a noisy list of numbers using a causal moving average."""
    if window_size <= 0:
        raise ValueError("Filter window size must be a positive integer.")

    if not data:
        return []

    # Handle a window size larger than the dataset itself safely
    if window_size > len(data):
        window_size = len(data)

    filtered_signal: List[float] = []

    for i in range(len(data)):
        if i < window_size - 1:
            # Handle startup transient phase using available history
            available_window = data[0 : i + 1]
            filtered_signal.append(sum(available_window) / len(available_window))
        else:
            current_window = data[i - window_size + 1 : i + 1]
            filtered_signal.append(sum(current_window) / window_size)
    return filtered_signal


def low_pass_filter(timestamps: List[float], values: List[float], cutoff_freq: float) -> List[float]:
    """Smooths out a noisy list of numbers using an adaptive first-order exponential smoothing filter."""
    if len(timestamps) != len(values):
        raise ValueError("Timestamps and values must have the same length.")
    if cutoff_freq <= 0.0:
        raise ValueError("Filter cutoff frequency must be greater than 0.0.")

    if not values:
        return []

    tau = 1.0 / (2.0 * math.pi * cutoff_freq)
    filtered_signal: List[float] = [values[0]]

    for i in range(1, len(values)):
        dt = timestamps[i] - timestamps[i - 1]
        if dt <= 0.0:
            alpha = 0.0
        else:
            alpha = dt / (tau + dt)
            
        current_filtered = alpha * values[i] + (1.0 - alpha) * filtered_signal[i - 1]
        filtered_signal.append(current_filtered)

    return filtered_signal