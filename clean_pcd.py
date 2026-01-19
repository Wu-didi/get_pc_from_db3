#!/usr/bin/env python3
"""
Clean PCD file by removing points with NaN values
"""
import sys

def clean_pcd_file(input_file, output_file):
    """Remove NaN points from PCD file"""
    print(f"Reading {input_file}...")

    with open(input_file, 'r') as f_in:
        # Read header lines
        header_lines = []
        line_count = 0

        # Read until we hit DATA line
        while True:
            line = f_in.readline()
            line_count += 1
            header_lines.append(line)

            if line.startswith('DATA'):
                break

        print(f"Header has {line_count} lines")

        # Now process data lines
        valid_points = []
        total_data_lines = 0
        nan_count = 0

        print("Processing data points...")
        for line in f_in:
            total_data_lines += 1

            # Check if line contains nan
            if 'nan' in line.lower():
                nan_count += 1
            else:
                valid_points.append(line)

            # Progress indicator
            if total_data_lines % 1000000 == 0:
                print(f"  Processed {total_data_lines:,} points, found {nan_count:,} NaN points")

    print(f"\nTotal points processed: {total_data_lines:,}")
    print(f"NaN points found: {nan_count:,}")
    print(f"Valid points: {len(valid_points):,}")

    # Update header with new point count
    updated_header = []
    for line in header_lines:
        if line.startswith('WIDTH'):
            updated_header.append(f'WIDTH {len(valid_points)}\n')
        elif line.startswith('POINTS'):
            updated_header.append(f'POINTS {len(valid_points)}\n')
        else:
            updated_header.append(line)

    # Write cleaned file
    print(f"\nWriting cleaned file to {output_file}...")
    with open(output_file, 'w') as f_out:
        # Write header
        f_out.writelines(updated_header)

        # Write valid points
        for i, point in enumerate(valid_points):
            f_out.write(point)

            if (i + 1) % 1000000 == 0:
                print(f"  Written {i + 1:,} points")

    print(f"\nDone! Cleaned file saved to {output_file}")
    print(f"Removed {nan_count:,} NaN points ({nan_count/total_data_lines*100:.2f}%)")

if __name__ == '__main__':
    input_file = 'meiyuan_wd.pcd'
    output_file = 'meiyuan_wd_cleaned.pcd'

    if len(sys.argv) > 1:
        input_file = sys.argv[1]
    if len(sys.argv) > 2:
        output_file = sys.argv[2]

    clean_pcd_file(input_file, output_file)
