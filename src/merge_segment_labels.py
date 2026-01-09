"""
Merge Segment Labels

Combines human-reviewed labels with model-generated labels into one file.
Manual labels take priority over auto-labels when both exist, ensuring
human corrections override model mistakes.
"""

import pandas as pd
import numpy as np
import argparse
from pathlib import Path


def merge_segment_labels(manual_csv, auto_csv, output_csv,
                         include_auto=True, include_unlabeled=True):
    print("\n" + "="*60)
    print("MERGE SEGMENT LABELS")
    print("="*60)

    # -------------------------------------------------------------------------
    # Load manual labels
    # -------------------------------------------------------------------------
    print(f"\n[1/4] Loading manual labels from: {manual_csv}")

    manual_path = Path(manual_csv)
    if not manual_path.exists():
        print(f"  [WARNING] Manual labels file not found: {manual_csv}")
        print("  Creating empty manual labels DataFrame")
        manual_df = pd.DataFrame(columns=['segment_id', 'video_id', 'start_time', 'end_time', 'label'])
    else:
        manual_df = pd.read_csv(manual_csv)
        print(f"  Loaded {len(manual_df)} segments from manual labels")

        # Count actual labels
        labeled_count = manual_df['label'].notna().sum()
        print(f"  Segments with labels: {labeled_count}")

        # Show label distribution
        if labeled_count > 0:
            label_counts = manual_df[manual_df['label'].notna()]['label'].value_counts().sort_index()
            for label, count in label_counts.items():
                label_name = {0: 'Disengaged', 1: 'Engaged', -1: 'Ambiguous'}.get(int(label), f'Unknown({label})')
                print(f"    Label {int(label)} ({label_name}): {count}")

    # -------------------------------------------------------------------------
    # Load auto labels
    # -------------------------------------------------------------------------
    print(f"\n[2/4] Loading auto labels from: {auto_csv}")

    auto_path = Path(auto_csv)
    if not auto_path.exists():
        print(f"  [WARNING] Auto labels file not found: {auto_csv}")
        print("  Creating empty auto labels DataFrame")
        auto_df = pd.DataFrame(columns=['segment_id', 'video_id', 'start_time', 'end_time', 'suggested_label'])
    else:
        auto_df = pd.read_csv(auto_csv)
        print(f"  Loaded {len(auto_df)} auto-labeled segments")

        # Rename suggested_label to label for consistency
        if 'suggested_label' in auto_df.columns:
            auto_df = auto_df.rename(columns={'suggested_label': 'label'})

        # Show label distribution
        if len(auto_df) > 0 and 'label' in auto_df.columns:
            label_counts = auto_df['label'].value_counts().sort_index()
            for label, count in label_counts.items():
                label_name = {0: 'Disengaged', 1: 'Engaged'}.get(int(label), f'Unknown({label})')
                print(f"    Label {int(label)} ({label_name}): {count}")

    # -------------------------------------------------------------------------
    # Merge labels
    # -------------------------------------------------------------------------
    print(f"\n[3/4] Merging labels...")

    # Start with manual labels (these take precedence)
    # Filter to only labeled rows from manual
    manual_labeled = manual_df[manual_df['label'].notna()].copy()
    print(f"  Manual labeled segments: {len(manual_labeled)}")

    # Get auto-labeled segments (exclude any that were manually labeled)
    if include_auto and len(auto_df) > 0:
        manual_segment_ids = set(manual_labeled['segment_id'].values)
        auto_filtered = auto_df[~auto_df['segment_id'].isin(manual_segment_ids)].copy()
        print(f"  Auto-labeled segments (not in manual): {len(auto_filtered)}")
    else:
        auto_filtered = pd.DataFrame(columns=['segment_id', 'video_id', 'start_time', 'end_time', 'label'])
        if not include_auto:
            print("  Auto-labeling disabled by --no-auto flag")

    # Combine manual and auto
    required_cols = ['segment_id', 'video_id', 'start_time', 'end_time', 'label']

    # Ensure columns exist
    for df in [manual_labeled, auto_filtered]:
        for col in required_cols:
            if col not in df.columns:
                df[col] = np.nan

    merged = pd.concat([
        manual_labeled[required_cols],
        auto_filtered[required_cols]
    ], ignore_index=True)

    # Sort by segment_id for consistency
    merged = merged.sort_values('segment_id').reset_index(drop=True)

    print(f"  Total merged segments: {len(merged)}")

    # -------------------------------------------------------------------------
    # Add unlabeled segments if requested
    # -------------------------------------------------------------------------
    if include_unlabeled:
        # Need to find segments that weren't labeled at all
        # Load original segments file to get full list
        unlabeled_from_manual = manual_df[manual_df['label'].isna()].copy()

        # Exclude segments that got auto-labeled
        if len(auto_filtered) > 0:
            auto_segment_ids = set(auto_filtered['segment_id'].values)
            unlabeled_from_manual = unlabeled_from_manual[
                ~unlabeled_from_manual['segment_id'].isin(auto_segment_ids)
            ]

        # Exclude segments already in merged
        merged_segment_ids = set(merged['segment_id'].values)
        unlabeled_from_manual = unlabeled_from_manual[
            ~unlabeled_from_manual['segment_id'].isin(merged_segment_ids)
        ]

        if len(unlabeled_from_manual) > 0:
            print(f"  Unlabeled segments (kept as NaN): {len(unlabeled_from_manual)}")
            merged = pd.concat([
                merged,
                unlabeled_from_manual[required_cols]
            ], ignore_index=True)
            merged = merged.sort_values('segment_id').reset_index(drop=True)

    # -------------------------------------------------------------------------
    # Save output
    # -------------------------------------------------------------------------
    print(f"\n[4/4] Saving merged labels to: {output_csv}")

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    merged.to_csv(output_csv, index=False)

    # Final statistics
    print("\n" + "-"*40)
    print("MERGE SUMMARY")
    print("-"*40)

    total_labeled = merged['label'].notna().sum()
    total_unlabeled = merged['label'].isna().sum()

    print(f"  Total segments: {len(merged)}")
    print(f"  Labeled: {total_labeled}")
    print(f"  Unlabeled: {total_unlabeled}")

    if total_labeled > 0:
        print("\n  Label distribution:")
        label_counts = merged[merged['label'].notna()]['label'].value_counts().sort_index()
        for label, count in label_counts.items():
            label_name = {0: 'Disengaged', 1: 'Engaged', -1: 'Ambiguous'}.get(int(label), f'Unknown({label})')
            pct = count / total_labeled * 100
            print(f"    {int(label)} ({label_name}): {count} ({pct:.1f}%)")

    print("\n" + "="*60)
    print("NEXT STEPS")
    print("="*60)
    print(f"""
1. Apply segment labels to frame-level data:
   python src/apply_segment_labels.py \\
       --features data/engagement_features.csv \\
       --segments {output_csv} \\
       --out data/engagement_features_labeled.csv

2. Train model on segment labels:
   python src/train_model.py \\
       --input data/engagement_features_labeled.csv \\
       --label-source segment \\
       --drop-ambiguous \\
       --model randomforest \\
       --binary
""")

    return merged


def main():
    parser = argparse.ArgumentParser(
        description='Merge manual and auto segment labels',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic merge (manual + auto):
  python src/merge_segment_labels.py \\
      --manual labels/segment_labels_manual.csv \\
      --auto labels/segments_auto_labeled.csv \\
      --out labels/segment_labels.csv

  # Manual labels only (no auto):
  python src/merge_segment_labels.py \\
      --manual labels/segment_labels_manual.csv \\
      --auto labels/segments_auto_labeled.csv \\
      --out labels/segment_labels.csv \\
      --no-auto

  # Exclude unlabeled segments:
  python src/merge_segment_labels.py \\
      --manual labels/segment_labels_manual.csv \\
      --auto labels/segments_auto_labeled.csv \\
      --out labels/segment_labels.csv \\
      --no-unlabeled
"""
    )

    parser.add_argument(
        '--manual',
        type=str,
        default='labels/segment_labels_manual.csv',
        help='Path to manual labels CSV (default: labels/segment_labels_manual.csv)'
    )

    parser.add_argument(
        '--auto',
        type=str,
        default='labels/segments_auto_labeled.csv',
        help='Path to auto-labeled segments CSV (default: labels/segments_auto_labeled.csv)'
    )

    parser.add_argument(
        '--out',
        type=str,
        default='labels/segment_labels.csv',
        help='Output path for merged labels (default: labels/segment_labels.csv)'
    )

    parser.add_argument(
        '--no-auto',
        action='store_true',
        help='Exclude auto-labeled segments (use manual labels only)'
    )

    parser.add_argument(
        '--no-unlabeled',
        action='store_true',
        help='Exclude unlabeled segments from output'
    )

    args = parser.parse_args()

    merge_segment_labels(
        manual_csv=args.manual,
        auto_csv=args.auto,
        output_csv=args.out,
        include_auto=not args.no_auto,
        include_unlabeled=not args.no_unlabeled
    )


if __name__ == '__main__':
    main()
