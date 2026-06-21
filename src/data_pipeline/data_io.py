import csv

def parse_sensor_csv(file_path: str, has_header: bool = True) -> tuple[list[float], list[float]]:
    timestamps = []
    values = []
    
    with open(file_path, mode='r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        
        if has_header:
            next(reader, None)
            
        for row in reader:
            if len(row) < 2:
                continue
                
            try:
                timestamp = float(row[0])
                value = float(row[1])
                timestamps.append(timestamp)
                values.append(value)
            except ValueError:
                continue
                
    return timestamps, values
