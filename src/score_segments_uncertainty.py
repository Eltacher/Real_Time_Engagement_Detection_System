"""
Score Segments by Uncertainty for Active Labeling

Reduces manual labeling effort by auto-labeling confident segments.
Only borderline cases (probability near 0.5) require human review,
typically saving 50-70% of labeling time while maintaining quality.
"""

import pandas as pd
import numpy as np
import pickle
import argparse
from pathlib import Path
from tqdm import tqdm


def score_segments_uncertainty(segments_csv, features_csv, model_path,
                               uncertainty_threshold=0.10, std_threshold=0.15,
                               valid_ratio_threshold=0.60, auto_label_threshold=0.80,
                               output_ranked='labels/segments_ranked.csv',
                               output_uncertain='labels/segments_needing_label.csv',
                               output_autolabeled='labels/segments_auto_labeled.csv'):

    print(f"\n{'='*70}")
    print(f"  SEGMENT UNCERTAINTY SCORING FOR ACTIVE LABELING")
    print(f"{'='*70}\n")

    # Load model
    print(f"[1/5] Loading model from: {model_path}")
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        print(f"  [OK] Model loaded: {type(model).__name__}")
    except Exception as e:
        raise ValueError(f"Failed to load model: {e}")

    # Load segments
    print(f"\n[2/5] Loading segments from: {segments_csv}")
    segments = pd.read_csv(segments_csv)
    print(f"  Loaded {len(segments)} segments")

    # Load features
    print(f"\n[3/5] Loading features from: {features_csv}")
    features = pd.read_csv(features_csv)
    print(f"  Loaded {len(features)} rows")

    # Detect time column
    time_col = None
    if 'timestamp' in features.columns:
        time_col = 'timestamp'
    elif 'elapsed_sec' in features.columns:
        time_col = 'elapsed_sec'
    elif 'frame_idx' in features.columns and 'fps' in features.columns:
        print("  [WARNING] No timestamp column, computing from frame_idx and fps")
        features['timestamp'] = features['frame_idx'] / features['fps']
        time_col = 'timestamp'
    elif 'frame_idx' in features.columns:
        print("  [WARNING] No timestamp or fps, using frame_idx (assuming 30 fps)")
        features['timestamp'] = features['frame_idx'] / 30.0
        time_col = 'timestamp'
    else:
        raise ValueError("Cannot find timestamp, elapsed_sec, or frame_idx column")

    print(f"  Using time column: {time_col}")

    # Feature columns (visual only)
    feature_cols = ['left_ear', 'right_ear', 'avg_ear', 'mar',
                   'head_yaw', 'head_pitch', 'head_roll',
                   'gaze_deviation', 'face_detected']

    # Verify features exist
    missing = [col for col in feature_cols if col not in features.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    # Score each segment
    print(f"\n[4/5] Scoring {len(segments)} segments...")

    results = []

    for _, segment in tqdm(segments.iterrows(), total=len(segments), desc="Processing segments"):
        video_id = segment['video_id']
        start_time = segment['start_time']
        end_time = segment['end_time']

        # Get frames in this segment
        segment_features = features[
            (features['video_id'] == video_id) &
            (features[time_col] >= start_time) &
            (features[time_col] < end_time)
        ].copy()

        total_frames = len(segment_features)

        if total_frames == 0:
            # No frames in segment
            results.append({
                'segment_id': segment['segment_id'],
                'video_id': video_id,
                'start_time': start_time,
                'end_time': end_time,
                'frame_count': segment['frame_count'],
                'total_frames': 0,
                'valid_frames': 0,
                'valid_frame_ratio': 0.0,
                'segment_proba': np.nan,
                'uncertainty': np.nan,
                'std_proba': np.nan,
                'suggested_label': np.nan,
                'needs_manual': True
            })
            continue

        # Filter valid frames (face_detected == 1)
        valid_mask = segment_features['face_detected'] == 1
        valid_features = segment_features[valid_mask]
        valid_frames = len(valid_features)
        valid_ratio = valid_frames / total_frames if total_frames > 0 else 0.0

        if valid_frames == 0:
            # No valid frames
            results.append({
                'segment_id': segment['segment_id'],
                'video_id': video_id,
                'start_time': start_time,
                'end_time': end_time,
                'frame_count': segment['frame_count'],
                'total_frames': total_frames,
                'valid_frames': 0,
                'valid_frame_ratio': 0.0,
                'segment_proba': np.nan,
                'uncertainty': np.nan,
                'std_proba': np.nan,
                'suggested_label': np.nan,
                'needs_manual': True
            })
            continue

        # Predict probabilities for valid frames
        X = valid_features[feature_cols].values

        # Check for NaN
        nan_mask = np.isnan(X).any(axis=1)
        if nan_mask.all():
            # All frames have NaN
            results.append({
                'segment_id': segment['segment_id'],
                'video_id': video_id,
                'start_time': start_time,
                'end_time': end_time,
                'frame_count': segment['frame_count'],
                'total_frames': total_frames,
                'valid_frames': valid_frames,
                'valid_frame_ratio': valid_ratio,
                'segment_proba': np.nan,
                'uncertainty': np.nan,
                'std_proba': np.nan,
                'suggested_label': np.nan,
                'needs_manual': True
            })
            continue

        # Filter out NaN rows
        X_clean = X[~nan_mask]

        if len(X_clean) == 0:
            results.append({
                'segment_id': segment['segment_id'],
                'video_id': video_id,
                'start_time': start_time,
                'end_time': end_time,
                'frame_count': segment['frame_count'],
                'total_frames': total_frames,
                'valid_frames': valid_frames,
                'valid_frame_ratio': valid_ratio,
                'segment_proba': np.nan,
                'uncertainty': np.nan,
                'std_proba': np.nan,
                'suggested_label': np.nan,
                'needs_manual': True
            })
            continue

        # Predict probabilities
        try:
            frame_probas = model.predict_proba(X_clean)[:, 1]  # Probability of class 1 (engaged)

            # Segment-level statistics
            segment_proba = np.mean(frame_probas)
            std_proba = np.std(frame_probas)
            uncertainty = abs(segment_proba - 0.5)  # Distance from decision boundary

            # Determine if needs manual labeling
            needs_manual = (
                (uncertainty <= uncertainty_threshold) or  # Close to decision boundary
                (std_proba >= std_threshold) or            # High variance
                (valid_ratio < valid_ratio_threshold)      # Low valid frame ratio
            )

            # Suggest auto-label for confident segments
            suggested_label = np.nan
            if not needs_manual and valid_ratio >= valid_ratio_threshold:
                if segment_proba >= (0.5 + auto_label_threshold / 2):  # e.g., >= 0.9
                    suggested_label = 1
                elif segment_proba <= (0.5 - auto_label_threshold / 2):  # e.g., <= 0.1
                    suggested_label = 0

            results.append({
                'segment_id': segment['segment_id'],
                'video_id': video_id,
                'start_time': start_time,
                'end_time': end_time,
                'frame_count': segment['frame_count'],
                'total_frames': total_frames,
                'valid_frames': len(X_clean),
                'valid_frame_ratio': valid_ratio,
                'segment_proba': segment_proba,
                'uncertainty': uncertainty,
                'std_proba': std_proba,
                'suggested_label': suggested_label,
                'needs_manual': needs_manual
            })

        except Exception as e:
            print(f"\n  [ERROR] Prediction failed for segment {segment['segment_id']}: {e}")
            results.append({
                'segment_id': segment['segment_id'],
                'video_id': video_id,
                'start_time': start_time,
                'end_time': end_time,
                'frame_count': segment['frame_count'],
                'total_frames': total_frames,
                'valid_frames': valid_frames,
                'valid_frame_ratio': valid_ratio,
                'segment_proba': np.nan,
                'uncertainty': np.nan,
                'std_proba': np.nan,
                'suggested_label': np.nan,
                'needs_manual': True
            })

    # Convert to DataFrame
    results_df = pd.DataFrame(results)

    # Save ranked segments
    print(f"\n[5/5] Saving results...")
    Path(output_ranked).parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_ranked, index=False)
    print(f"  Saved all segments to: {output_ranked}")

    # Split into manual and auto-labeled
    manual_df = results_df[results_df['needs_manual'] == True].copy()
    auto_df = results_df[(results_df['needs_manual'] == False) & (results_df['suggested_label'].notna())].copy()

    # Save manual subset
    manual_df.to_csv(output_uncertain, index=False)
    print(f"  Saved {len(manual_df)} uncertain segments to: {output_uncertain}")

    # Save auto-labeled subset
    auto_df['label'] = auto_df['suggested_label'].astype(int)
    auto_output = auto_df[['segment_id', 'video_id', 'start_time', 'end_time', 'label']].copy()
    auto_output.to_csv(output_autolabeled, index=False)
    print(f"  Saved {len(auto_df)} auto-labeled segments to: {output_autolabeled}")

    # Print summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}\n")
    print(f"Total segments: {len(results_df)}")
    print(f"  Needs manual labeling: {len(manual_df)} ({len(manual_df)/len(results_df)*100:.1f}%)")
    print(f"  Auto-labeled: {len(auto_df)} ({len(auto_df)/len(results_df)*100:.1f}%)")

    if len(auto_df) > 0:
        auto_label_counts = auto_df['label'].value_counts().sort_index()
        print(f"\n  Auto-label distribution:")
        for label, count in auto_label_counts.items():
            label_name = {0: 'Disengaged', 1: 'Engaged'}.get(label, 'Unknown')
            print(f"    {int(label)} ({label_name}): {count}")

    print(f"\nUncertainty distribution (manual segments):")
    if len(manual_df) > 0 and manual_df['uncertainty'].notna().any():
        print(f"  Mean uncertainty: {manual_df['uncertainty'].mean():.3f}")
        print(f"  Median uncertainty: {manual_df['uncertainty'].median():.3f}")
        print(f"  Std uncertainty: {manual_df['uncertainty'].std():.3f}")

    print(f"\nNext step:")
    print(f"  python src/label_segments_active.py --segments {output_uncertain} --ranked {output_ranked} --video-dir data/raw_videos --out labels/segment_labels_manual.csv")
    print(f"\nThen merge manual + auto labels:")
    print(f"  python src/merge_segment_labels.py --manual labels/segment_labels_manual.csv --auto {output_autolabeled} --out labels/segment_labels.csv")
    print()


def main():
    parser = argparse.ArgumentParser(
        description='Score segments by uncertainty for active labeling',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python src/score_segments_uncertainty.py \\
    --segments labels/segments_to_label.csv \\
    --features features/combined_all_visual.csv \\
    --model models/rf_binary_final.pkl \\
    --uncertainty-threshold 0.10 \\
    --out-ranked labels/segments_ranked.csv \\
    --out-uncertain labels/segments_needing_label.csv \\
    --out-auto labels/segments_auto_labeled.csv
        """
    )

    parser.add_argument(
        '--segments',
        type=str,
        required=True,
        help='Input segments CSV (from build_segments.py)'
    )
    parser.add_argument(
        '--features',
        type=str,
        required=True,
        help='Frame-level features CSV'
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Trained model pickle file'
    )
    parser.add_argument(
        '--uncertainty-threshold',
        type=float,
        default=0.10,
        help='Max distance from 0.5 to require manual label (default: 0.10)'
    )
    parser.add_argument(
        '--std-threshold',
        type=float,
        default=0.15,
        help='Min std(proba) to require manual label (default: 0.15)'
    )
    parser.add_argument(
        '--valid-ratio-threshold',
        type=float,
        default=0.60,
        help='Min valid frame ratio for auto-labeling (default: 0.60)'
    )
    parser.add_argument(
        '--auto-label-threshold',
        type=float,
        default=0.80,
        help='Min proba distance from 0.5 for auto-labeling (default: 0.80)'
    )
    parser.add_argument(
        '--out-ranked',
        type=str,
        default='labels/segments_ranked.csv',
        help='Output CSV with all segments ranked (default: labels/segments_ranked.csv)'
    )
    parser.add_argument(
        '--out-uncertain',
        type=str,
        default='labels/segments_needing_label.csv',
        help='Output CSV with uncertain segments (default: labels/segments_needing_label.csv)'
    )
    parser.add_argument(
        '--out-auto',
        type=str,
        default='labels/segments_auto_labeled.csv',
        help='Output CSV with auto-labeled segments (default: labels/segments_auto_labeled.csv)'
    )

    args = parser.parse_args()

    score_segments_uncertainty(
        segments_csv=args.segments,
        features_csv=args.features,
        model_path=args.model,
        uncertainty_threshold=args.uncertainty_threshold,
        std_threshold=args.std_threshold,
        valid_ratio_threshold=args.valid_ratio_threshold,
        auto_label_threshold=args.auto_label_threshold,
        output_ranked=args.out_ranked,
        output_uncertain=args.out_uncertain,
        output_autolabeled=args.out_auto
    )


if __name__ == '__main__':
    main()
