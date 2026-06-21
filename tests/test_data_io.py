import os
import tempfile
import pytest
import csv
import sys

from data_pipeline.data_io import parse_sensor_csv

def create_temp_csv(rows):
    fd, path = tempfile.mkstemp(suffix='.csv')
    with os.fdopen(fd, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(rows)
    return path

def test_valid_data_with_header():
    rows = [
        ["timestamp", "value"],
        ["1.0", "10.5"],
        ["2.0", "11.0"],
        ["3.5", "9.8"]
    ]
    path = create_temp_csv(rows)
    try:
        timestamps, values = parse_sensor_csv(path, has_header=True)
        assert timestamps == [1.0, 2.0, 3.5]
        assert values == [10.5, 11.0, 9.8]
    finally:
        os.remove(path)

def test_valid_data_without_header():
    rows = [
        ["1.0", "10.5"],
        ["2.0", "11.0"],
        ["3.5", "9.8"]
    ]
    path = create_temp_csv(rows)
    try:
        timestamps, values = parse_sensor_csv(path, has_header=False)
        assert timestamps == [1.0, 2.0, 3.5]
        assert values == [10.5, 11.0, 9.8]
    finally:
        os.remove(path)

def test_missing_or_empty_values():
    rows = [
        ["timestamp", "value"],
        ["1.0", "10.5"],
        ["2.0", ""],          # missing value
        ["", "11.0"],         # missing timestamp
        ["4.0", "12.1"],
        ["5.0"]               # missing entire column
    ]
    path = create_temp_csv(rows)
    try:
        timestamps, values = parse_sensor_csv(path, has_header=True)
        assert timestamps == [1.0, 4.0]
        assert values == [10.5, 12.1]
    finally:
        os.remove(path)

def test_corrupted_data():
    rows = [
        ["timestamp", "value"],
        ["1.0", "10.5"],
        ["2.0", "corrupt"],
        ["bad_ts", "11.0"],
        ["4.0", "12.1"]
    ]
    path = create_temp_csv(rows)
    try:
        timestamps, values = parse_sensor_csv(path, has_header=True)
        assert timestamps == [1.0, 4.0]
        assert values == [10.5, 12.1]
    finally:
        os.remove(path)

def test_header_flag_handling_false_with_text_header():
    # If has_header=False but the file has a header, the try/except should naturally drop the header row.
    rows = [
        ["timestamp", "value"],
        ["1.0", "10.5"],
        ["2.0", "11.0"]
    ]
    path = create_temp_csv(rows)
    try:
        timestamps, values = parse_sensor_csv(path, has_header=False)
        assert timestamps == [1.0, 2.0]
        assert values == [10.5, 11.0]
    finally:
        os.remove(path)
