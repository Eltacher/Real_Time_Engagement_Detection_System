"""
Build Segments for Manual Labeling

Divides videos into fixed-length chunks for efficient human annotation.
Labeling 5-second segments is faster and more reliable than per-frame
labeling, since engagement is a sustained state rather than instantaneous.
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path


def build_segments(input_csv, window_sec=5.0, output_csv='labels/segments_to_label.csv'):
    
    print(f"\n{'='*70}")
    print(f"  BUILD SEGMENTS FOR MANUAL LABELING")
    print(f"{'='*70}\n")

    print(f"[1/3] Loading features from: {input_csv}")
    df = pd.read_csv(input_csv)
    print(f"  Loaded {len(df)} rows")

    # Detect time column
    time_col = None
    if 'timestamp' in df.columns:
        time_col = 'timestamp'
    elif 'elapsed_sec' in df.columns:
        time_col = 'elapsed_sec'
    elif 'frame_idx' in df.columns and 'fps' in df.columns:
        print("  [WARNING] No timestamp column found, computing from frame_idx and fps")
        df['timestamp'] = df['frame_idx'] / df['fps']
        time_col = 'timestamp'
    elif 'frame_idx' in df.columns:
        print("  [WARNING] No timestamp or fps found, using frame_idx (assuming 30 fps)")
        df['timestamp'] = df['frame_idx'] / 30.0
        time_col = 'timestamp'
    else:
        raise ValueError("Cannot find timestamp, elapsed_sec, or frame_idx column")

    print(f"  Using time column: {time_col}")

    # Check for video_id
    if 'video_id' not in df.columns:
        raise ValueError("video_id column not found in CSV")

    print(f"\n[2/3] Creating {window_sec}-second segments...")

    segments = []
    segment_id = 0

    for video_id in sorted(df['video_id'].unique()):
        video_df = df[df['video_id'] == video_id].copy()
        video_df = video_df.sort_values(time_col)

        min_time = video_df[time_col].min()
        max_time = video_df[time_col].max()
        duration = max_time - min_time

        # Create segments
        start_time = min_time
        while start_time < max_time:
            end_time = min(start_time + window_sec, max_time)

            # Count frames in this segment
            segment_frames = video_df[
                (video_df[time_col] >= start_time) &
                (video_df[time_col] < end_time)
            ]

            if len(segment_frames) > 0:
                segments.append({
                    'segment_id': segment_id,
                    'video_id': video_id,
                    'start_time': start_time,
                    'end_time': end_time,
                    'frame_count': len(segment_frames),
                    'label': np.nan  # To be filled by labeling tool
                })
                segment_id += 1

            start_time = end_time

        print(f"  Video {video_id}: {duration:.1f}s → {len([s for s in segments if s['video_id'] == video_id])} segments")

    print(f"\n[3/3] Saving segments table...")
    segments_df = pd.DataFrame(segments)

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    segments_df.to_csv(output_path, index=False)

    print(f"  Saved {len(segments_df)} segments to: {output_csv}")
    print(f"\nSummary:")
    print(f"  Total videos: {df['video_id'].nunique()}")
    print(f"  Total segments: {len(segments_df)}")
    print(f"  Avg segments per video: {len(segments_df) / df['video_id'].nunique():.1f}")
    print(f"\nNext step:")
    print(f"  python src/label_segments.py --segments {output_csv} --video-dir data/raw_videos --out labels/segment_labels.csv")
    print()


def main():
    parser = argparse.ArgumentParser(
        description='Build segments for manual labeling',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python src/build_segments.py --window-sec 5 --input features/combined_all_visual.csv --out labels/segments_to_label.csv
        """
    )

    parser.add_argument(
        '--input',
        type=str,
        default='features/combined_all_visual.csv',
        help='Input features CSV (default: features/combined_all_visual.csv)'
    )
    parser.add_argument(
        '--window-sec',
        type=float,
        default=5.0,
        help='Segment window size in seconds (default: 5.0)'
    )
    parser.add_argument(
        '--out',
        type=str,
        default='labels/segments_to_label.csv',
        help='Output segments CSV (default: labels/segments_to_label.csv)'
    )

    args = parser.parse_args()

    build_segments(
        input_csv=args.input,
        window_sec=args.window_sec,
        output_csv=args.out
    )


if __name__ == '__main__':
    main()
