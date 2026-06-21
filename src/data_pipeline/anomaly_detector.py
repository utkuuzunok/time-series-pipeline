from typing import Optional

def detect_anomalies(
    timestamps: list[float], 
    values: list[float], 
    variance_timestamps: Optional[list[float]] = None,
    variance_values: Optional[list[float]] = None,
    min_limit: Optional[float] = None, 
    max_limit: Optional[float] = None, 
    max_rate: Optional[float] = None,
    max_variance: Optional[float] = None
) -> list[dict]:
    """
    Scans for limit violations, rate of change spikes, and instability across time-series data.

    Args:
        timestamps: List of timestamps corresponding to the values.
        values: List of time-series values.
        variance_timestamps: Optional list of timestamps corresponding to the variance_values.
        variance_values: Optional list of rolling variance values.
        min_limit: Optional absolute minimum allowed value.
        max_limit: Optional absolute maximum allowed value.
        max_rate: Optional maximum allowed rate of change between consecutive points.
        max_variance: Optional maximum allowed variance value.

    Returns:
        A list of alert dictionaries.
    """
    if len(timestamps) != len(values):
        raise ValueError("timestamps and values must have the same length")
        
    if variance_timestamps is not None and variance_values is not None:
        if len(variance_timestamps) != len(variance_values):
            raise ValueError("variance_timestamps and variance_values must have the same length")

    alerts = []

    # 1. Check absolute limits and rate of change
    for i in range(len(values)):
        timestamp = timestamps[i]
        value = values[i]

        if min_limit is not None and value < min_limit:
            alerts.append({
                "timestamp": timestamp,
                "type": "MIN_LIMIT_VIOLATION",
                "value": value,
                "limit": min_limit
            })

        if max_limit is not None and value > max_limit:
            alerts.append({
                "timestamp": timestamp,
                "type": "MAX_LIMIT_VIOLATION",
                "value": value,
                "limit": max_limit
            })

        if max_rate is not None and i > 0:
            prev_timestamp = timestamps[i - 1]
            prev_value = values[i - 1]
            time_delta = timestamp - prev_timestamp
            
            if time_delta > 0:
                rate = (value - prev_value) / time_delta
                if abs(rate) > max_rate:
                    alerts.append({
                        "timestamp": timestamp,
                        "type": "RATE_OF_CHANGE_VIOLATION",
                        "value": rate,
                        "limit": max_rate
                    })

    # 2. Check variance (instability)
    if variance_timestamps is not None and variance_values is not None and max_variance is not None:
        for i in range(len(variance_values)):
            var_timestamp = variance_timestamps[i]
            var_value = variance_values[i]
            
            if var_value > max_variance:
                alerts.append({
                    "timestamp": var_timestamp,
                    "type": "INSTABILITY_DETECTED",
                    "value": var_value,
                    "limit": max_variance
                })

    return alerts
