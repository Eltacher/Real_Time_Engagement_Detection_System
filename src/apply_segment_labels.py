"""
Apply Segment Labels to Frame-Level Features

Propagates human-assigned segment labels to individual frames for training.
Each frame inherits the label of its parent segment, converting 5-second
decisions into per-frame ground truth the model can learn from.
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path


def apply_segment_labels(features_csv, segments_csv, output_csv):
    """
    Apply segment labels to frame-level features.

    Args:
        features_csv: Input frame-level features CSV
        segments_csv: Labeled segments CSV
        output_csv: Output frame-level CSV with segment_label column
    """
    print(f"\n{'='*70}")
    print(f"  APPLY SEGMENT LABELS TO FRAME-LEVEL FEATURES")
    print(f"{'='*70}\n")

    print(f"[1/4] Loading features from: {features_csv}")
    df = pd.read_csv(features_csv)
    print(f"  Loaded {len(df)} rows")

    print(f"\n[2/4] Loading segment labels from: {segments_csv}")
    segments = pd.read_csv(segments_csv)
    print(f"  Loaded {len(segments)} segments")

    # Check how many are labeled
    labeled_count = segments['label'].notna().sum()
    print(f"  Labeled segments: {labeled_count}/{len(segments)} ({labeled_count/len(segments)*100:.1f}%)")

    if labeled_count == 0:
        print("\n[ERROR] No segments have labels! Please run label_segments.py first.")
        return

    # Detect time column
    time_col = None
    if 'timestamp' in df.columns:
        time_col = 'timestamp'
    elif 'elapsed_sec' in df.columns:
        time_col = 'elapsed_sec'
    elif 'frame_idx' in df.columns and 'fps' in df.columns:
        print("  [WARNING] No timestamp column, computing from frame_idx and fps")
        df['timestamp'] = df['frame_idx'] / df['fps']
        time_col = 'timestamp'
    elif 'frame_idx' in df.columns:
        print("  [WARNING] No timestamp or fps, using frame_idx (assuming 30 fps)")
        df['timestamp'] = df['frame_idx'] / 30.0
        time_col = 'timestamp'
    else:
        raise ValueError("Cannot find timestamp, elapsed_sec, or frame_idx column")

    print(f"  Using time column: {time_col}")

    print(f"\n[3/4] Assigning segment labels to frames...")

    # Initialize segment_label column
    df['segment_label'] = np.nan

    frames_labeled = 0
    frames_unlabeled = 0

    for video_id in df['video_id'].unique():
        video_mask = df['video_id'] == video_id
        video_segments = segments[segments['video_id'] == video_id]

        for _, segment in video_segments.iterrows():
            if pd.isna(segment['label']):
                continue

            # Find frames in this segment
            segment_mask = (
                video_mask &
                (df[time_col] >= segment['start_time']) &
                (df[time_col] < segment['end_time'])
            )

            # Assign label
            df.loc[segment_mask, 'segment_label'] = segment['label']
            frames_labeled += segment_mask.sum()

    frames_unlabeled = df['segment_label'].isna().sum()

    print(f"  Frames with labels: {frames_labeled}/{len(df)} ({frames_labeled/len(df)*100:.1f}%)")
    print(f"  Frames without labels: {frames_unlabeled}/{len(df)} ({frames_unlabeled/len(df)*100:.1f}%)")

    # Print label distribution
    if frames_labeled > 0:
        label_counts = df['segment_label'].value_counts().sort_index()
        print(f"\n  Label distribution:")
        for label, count in label_counts.items():
            label_name = {0.0: 'Disengaged', 1.0: 'Engaged', -1.0: 'Ambiguous'}.get(label, 'Unknown')
            print(f"    {int(label):>2} ({label_name:>12}): {count:>6} frames ({count/frames_labeled*100:>5.1f}%)")

    print(f"\n[4/4] Saving labeled features...")
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"  Saved to: {output_csv}")
    print(f"\nNext step:")
    print(f"  python src/train_model.py --input {output_csv} --label-source segment --drop-ambiguous --binary-labels --cv-strategy video")
    print()


def main():
    parser = argparse.ArgumentParser(
        description='Apply segment labels to frame-level features',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python src/apply_segment_labels.py --input features/combined_all_visual.csv --segments labels/segment_labels.csv --out features/combined_all_visual_segment_labeled.csv
        """
    )

    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input frame-level features CSV'
    )
    parser.add_argument(
        '--segments',
        type=str,
        required=True,
        help='Labeled segments CSV (from label_segments.py)'
    )
    parser.add_argument(
        '--out',
        type=str,
        required=True,
        help='Output frame-level CSV with segment_label column'
    )

    args = parser.parse_args()

    apply_segment_labels(
        features_csv=args.input,
        segments_csv=args.segments,
        output_csv=args.out
    )


if __name__ == '__main__':
    main()
