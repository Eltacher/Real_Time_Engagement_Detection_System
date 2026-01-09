"""
Active Labeling Tool with Model Suggestions

Speeds up annotation by showing the model's prediction as a default.
Annotators can accept with Enter (fast) or override when they disagree.
This human-in-the-loop approach catches model errors while reducing effort.
"""

import pandas as pd
import numpy as np
import cv2
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime

# Import base labeling functionality
import sys
sys.path.insert(0, str(Path(__file__).parent))


class ActiveSegmentLabeler:
    
    def __init__(self, segments_csv, ranked_csv, video_dir, output_csv, features_csv=None):
        self.segments_csv = segments_csv
        self.ranked_csv = ranked_csv
        self.video_dir = Path(video_dir)
        self.output_csv = output_csv
        self.features_csv = features_csv

        # Load segments needing labels
        self.segments = pd.read_csv(segments_csv)

        # Load ranked data for suggestions (only if columns not already present)
        needed_cols = ['segment_proba', 'uncertainty', 'valid_frame_ratio']
        missing_cols = [col for col in needed_cols if col not in self.segments.columns]

        if missing_cols:
            self.ranked = pd.read_csv(ranked_csv)
            merge_cols = ['segment_id'] + missing_cols
            self.segments = self.segments.merge(
                self.ranked[merge_cols],
                on='segment_id',
                how='left'
            )
        else:
            # Columns already present in segments file
            self.ranked = None

        # Load existing labels if output file exists
        output_path = Path(output_csv)
        if output_path.exists():
            print(f"[INFO] Loading existing labels from: {output_csv}")
            existing = pd.read_csv(output_csv)
            self.segments = self.segments.merge(
                existing[['segment_id', 'label']],
                on='segment_id',
                how='left',
                suffixes=('', '_existing')
            )
            if 'label_existing' in self.segments.columns:
                self.segments['label'] = self.segments['label_existing'].fillna(self.segments['label'] if 'label' in self.segments.columns else np.nan)
                self.segments = self.segments.drop(columns=['label_existing'])
        elif 'label' not in self.segments.columns:
            self.segments['label'] = np.nan

        # Load features for preview mode
        self.features_df = None
        if features_csv:
            self.features_df = pd.read_csv(features_csv)

        self.current_idx = 0
        self.find_next_unlabeled()

    def find_next_unlabeled(self):
        """Find next unlabeled segment."""
        while self.current_idx < len(self.segments):
            label = self.segments.iloc[self.current_idx]['label']
            if pd.isna(label):
                return
            self.current_idx += 1

    def save_progress(self):
        """Save current labels to CSV."""
        output_path = Path(self.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        save_df = self.segments[['segment_id', 'video_id', 'start_time', 'end_time', 'label']].copy()
        save_df.to_csv(output_path, index=False)

        labeled_count = save_df['label'].notna().sum()
        print(f"\n[SAVED] Progress: {labeled_count}/{len(save_df)} segments labeled")

    def get_suggestion_text(self, segment):
        """Get suggestion text based on model prediction."""
        if pd.isna(segment['segment_proba']):
            return "No suggestion (invalid features)", (128, 128, 128)

        proba = segment['segment_proba']

        if proba >= 0.9:
            return f"SUGGEST: Engaged ({proba:.2f})", (0, 255, 0)
        elif proba >= 0.7:
            return f"Suggest: Engaged ({proba:.2f})", (100, 255, 100)
        elif proba <= 0.1:
            return f"SUGGEST: Disengaged ({proba:.2f})", (0, 0, 255)
        elif proba <= 0.3:
            return f"Suggest: Disengaged ({proba:.2f})", (100, 100, 255)
        else:
            return f"Uncertain ({proba:.2f}) - Manual label", (255, 165, 0)

    def get_suggested_label(self, segment):
        """Get suggested label from model prediction."""
        if pd.isna(segment['segment_proba']):
            return None

        proba = segment['segment_proba']
        if proba >= 0.7:
            return 1
        elif proba <= 0.3:
            return 0
        else:
            return None

    def show_video_segment(self, segment):
        """Show video segment with suggestion overlay."""
        video_id = segment['video_id']
        start_time = segment['start_time']
        end_time = segment['end_time']

        # Try different video file patterns
        video_paths = [
            self.video_dir / f"{video_id}.mp4",
            self.video_dir / f"{video_id}.avi",
            self.video_dir / f"{video_id}.mov",
        ]

        video_path = None
        for vp in video_paths:
            if vp.exists():
                video_path = vp
                break

        if video_path is None:
            print(f"\n  [WARNING] Video file not found for: {video_id}")
            print(f"  Tried: {video_id}.mp4, {video_id}.avi, {video_id}.mov")
            print(f"  Falling back to feature preview mode...")
            return False

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"\n  [ERROR] Cannot open video: {video_path}")
            print(f"  Falling back to feature preview mode...")
            return False

        fps = cap.get(cv2.CAP_PROP_FPS)
        start_frame = int(start_time * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        # Get suggestion
        suggestion_text, suggestion_color = self.get_suggestion_text(segment)

        print(f"\n  [VIDEO MODE] Playing segment: {start_time:.1f}s - {end_time:.1f}s")
        print(f"  Video path: {video_path}")
        print(f"  Model suggestion: {suggestion_text}")
        print(f"  Watch the video, then press a key to label...")

        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if current_time >= end_time:
                    break

                h, w = frame.shape[:2]

                # Segment info (top)
                cv2.rectangle(frame, (10, 10), (w-10, 90), (0, 0, 0), -1)
                cv2.rectangle(frame, (10, 10), (w-10, 90), (0, 255, 0), 2)
                cv2.putText(frame, f"Segment {segment['segment_id']}: {current_time:.1f}s",
                           (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

                # Model suggestion
                cv2.rectangle(frame, (10, 100), (w-10, 160), (0, 0, 0), -1)
                cv2.rectangle(frame, (10, 100), (w-10, 160), suggestion_color, 2)
                cv2.putText(frame, suggestion_text,
                           (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.9, suggestion_color, 2)

                # Instructions (bottom)
                cv2.rectangle(frame, (10, h-140), (w-10, h-10), (0, 0, 0), -1)
                cv2.rectangle(frame, (10, h-140), (w-10, h-10), (0, 255, 255), 2)

                cv2.putText(frame, "0=Disengaged | 1=Engaged | -=Ambiguous | ENTER=Accept",
                           (20, h-100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(frame, "SPACE=Replay | N=Next | P=Prev | Q=Quit",
                           (20, h-60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(frame, "ENTER accepts model suggestion",
                           (20, h-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 255, 100), 2)

                cv2.imshow('Active Segment Labeling', frame)

                key = cv2.waitKey(30) & 0xFF
                if key != 255:
                    cap.release()
                    cv2.destroyAllWindows()
                    return key

            # Segment ended
            text = "SEGMENT ENDED - Press key to label"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
            text_x = (w - text_size[0]) // 2
            text_y = h // 2

            padding = 20
            cv2.rectangle(frame,
                         (text_x - padding, text_y - text_size[1] - padding),
                         (text_x + text_size[0] + padding, text_y + padding),
                         (0, 0, 0), -1)
            cv2.rectangle(frame,
                         (text_x - padding, text_y - text_size[1] - padding),
                         (text_x + text_size[0] + padding, text_y + padding),
                         (0, 0, 255), 3)

            cv2.putText(frame, text,
                       (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.imshow('Active Segment Labeling', frame)

            key = cv2.waitKey(0) & 0xFF
            if key != ord(' '):
                cap.release()
                cv2.destroyAllWindows()
                return key

    def show_feature_preview(self, segment):
        """Show feature preview with suggestion."""
        if self.features_df is None:
            print("\n  [ERROR] No features CSV provided for preview mode")
            print("  Skipping to next segment...")
            return None

        video_id = segment['video_id']
        start_time = segment['start_time']
        end_time = segment['end_time']

        suggestion_text, _ = self.get_suggestion_text(segment)

        print(f"\n  [FEATURE PREVIEW MODE] Showing feature plots...")
        print(f"  Model suggestion: {suggestion_text}")

        time_col = 'timestamp' if 'timestamp' in self.features_df.columns else 'elapsed_sec'

        segment_data = self.features_df[
            (self.features_df['video_id'] == video_id) &
            (self.features_df[time_col] >= start_time) &
            (self.features_df[time_col] < end_time)
        ]

        if len(segment_data) == 0:
            print("\n  [WARNING] No features found for this segment")
            return None

        fig, axes = plt.subplots(3, 1, figsize=(12, 8))
        fig.suptitle(f"Segment {segment['segment_id']}: {video_id} ({start_time:.1f}-{end_time:.1f}s)\n{suggestion_text}",
                     fontsize=14, fontweight='bold')

        # Plot EAR
        if 'avg_ear' in segment_data.columns:
            axes[0].plot(segment_data[time_col], segment_data['avg_ear'], 'b-', linewidth=2)
            axes[0].set_ylabel('Avg EAR (Eye Openness)', fontsize=11)
            axes[0].axhline(y=0.2, color='r', linestyle='--', alpha=0.5, label='Blink threshold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

        # Plot MAR
        if 'mar' in segment_data.columns:
            axes[1].plot(segment_data[time_col], segment_data['mar'], 'g-', linewidth=2)
            axes[1].set_ylabel('MAR (Mouth Opening)', fontsize=11)
            axes[1].grid(True, alpha=0.3)

        # Plot head pose
        if 'head_yaw' in segment_data.columns:
            axes[2].plot(segment_data[time_col], segment_data['head_yaw'], 'r-', linewidth=2, label='Yaw')
        if 'head_pitch' in segment_data.columns:
            axes[2].plot(segment_data[time_col], segment_data['head_pitch'], 'orange', linewidth=2, label='Pitch')
        axes[2].set_ylabel('Head Pose (degrees)', fontsize=11)
        axes[2].set_xlabel('Time (seconds)', fontsize=11)
        axes[2].axhline(y=0, color='k', linestyle='-', alpha=0.3)
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()

        instruction_text = f"MODEL SUGGESTION: {suggestion_text}\n\nClose plot window, then press:\n0=Disengaged | 1=Engaged | -=Ambiguous | ENTER=Accept | N=Next | P=Prev | Q=Quit"
        fig.text(0.5, 0.02, instruction_text,
                ha='center', fontsize=11, weight='bold',
                bbox=dict(boxstyle='round,pad=0.8', facecolor='yellow', alpha=0.9, edgecolor='black', linewidth=2))

        plt.show()

        print("\n  Enter label (0=Disengaged, 1=Engaged, -=Ambiguous, ENTER=Accept suggestion, n=Next, p=Prev, q=Quit): ", end='')
        user_input = input().strip().lower()

        key_map = {
            '0': ord('0'),
            '1': ord('1'),
            '-': ord('-'),
            '': 13,  # Enter key
            'n': ord('n'),
            'p': ord('p'),
            'q': ord('q'),
        }

        return key_map.get(user_input, ord('n'))

    def label_segment(self, segment):
        """Label a single segment with suggestion."""
        print(f"\n{'='*70}")
        print(f"Segment {segment['segment_id']} / {len(self.segments)-1}")
        print(f"  Video: {segment['video_id']}")
        print(f"  Time: {segment['start_time']:.1f}s - {segment['end_time']:.1f}s")
        print(f"  Valid frame ratio: {segment['valid_frame_ratio']:.1%}")
        print(f"  Uncertainty: {segment['uncertainty']:.3f} (0=very uncertain, 0.5=very confident)")
        print(f"{'='*70}")
        print(f"\n  CONTROLS:")
        print(f"    0 = Disengaged  |  1 = Engaged  |  - = Ambiguous")
        print(f"    ENTER = Accept model suggestion")
        print(f"    N = Next  |  P = Previous  |  Q = Quit & Save")
        print(f"    SPACE = Replay (video mode only)")
        print()

        # Try video first
        key = self.show_video_segment(segment)

        # Fallback to feature preview
        if key is False:
            print("\n  [FALLBACK] Using feature preview mode...")
            key = self.show_feature_preview(segment)

        if key is None:
            return 'skip'

        # Process key
        if key == ord('0'):
            return 0
        elif key == ord('1'):
            return 1
        elif key == ord('-'):
            return -1
        elif key == 13:  # Enter key - accept suggestion
            suggested = self.get_suggested_label(segment)
            if suggested is not None:
                return ('accept', suggested)
            else:
                print("  [WARNING] No clear suggestion to accept, skipping...")
                return 'skip'
        elif key == ord('n'):
            return 'next'
        elif key == ord('p'):
            return 'prev'
        elif key == ord('q'):
            return 'quit'
        else:
            print(f"  [WARNING] Unknown key: {chr(key) if key < 128 else key}")
            return 'skip'

    def run(self):
        """Run active labeling session."""
        print(f"\n{'='*70}")
        print(f"  ACTIVE SEGMENT LABELING TOOL")
        print(f"  (Only uncertain segments + Model suggestions)")
        print(f"{'='*70}\n")
        print(f"Total segments: {len(self.segments)} (uncertain only)")
        print(f"Already labeled: {self.segments['label'].notna().sum()}")
        print(f"Remaining: {self.segments['label'].isna().sum()}\n")
        print(f"NEW FEATURE: Press ENTER to accept model suggestion!")
        print(f"\nProgress autosaves every 10 segments.\n")

        autosave_counter = 0

        try:
            while self.current_idx < len(self.segments):
                segment = self.segments.iloc[self.current_idx]

                result = self.label_segment(segment)

                if result == 'quit':
                    print("\n[INFO] Quitting...")
                    break
                elif result == 'next':
                    self.current_idx += 1
                elif result == 'prev':
                    self.current_idx = max(0, self.current_idx - 1)
                elif result == 'skip':
                    self.current_idx += 1
                elif result in [0, 1, -1]:
                    self.segments.at[self.current_idx, 'label'] = result
                    print(f"  ✓ Labeled as: {result}")

                    autosave_counter += 1
                    if autosave_counter >= 10:
                        self.save_progress()
                        autosave_counter = 0

                    self.current_idx += 1
                elif isinstance(result, tuple) and result[0] == 'accept':
                    label = result[1]
                    self.segments.at[self.current_idx, 'label'] = label
                    print(f"  ✓ ACCEPTED suggestion: {label}")

                    autosave_counter += 1
                    if autosave_counter >= 10:
                        self.save_progress()
                        autosave_counter = 0

                    self.current_idx += 1

        except KeyboardInterrupt:
            print("\n\n[INFO] Interrupted by user (Ctrl+C)")

        finally:
            self.save_progress()

            print(f"\n{'='*70}")
            print(f"  LABELING SESSION COMPLETE")
            print(f"{'='*70}\n")

            labeled = self.segments['label'].notna().sum()
            total = len(self.segments)
            print(f"Progress: {labeled}/{total} ({labeled/total*100:.1f}%)")

            if labeled > 0:
                label_counts = self.segments['label'].value_counts().sort_index()
                print(f"\nLabel distribution:")
                for label, count in label_counts.items():
                    label_name = {0.0: 'Disengaged', 1.0: 'Engaged', -1.0: 'Ambiguous'}.get(label, 'Unknown')
                    print(f"  {int(label):>2} ({label_name:>12}): {count:>4} ({count/labeled*100:>5.1f}%)")

            print(f"\nSaved to: {self.output_csv}")
            print()


def main():
    parser = argparse.ArgumentParser(
        description='Active segment labeling with model suggestions',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python src/label_segments_active.py \\
    --segments labels/segments_needing_label.csv \\
    --ranked labels/segments_ranked.csv \\
    --video-dir data/raw_videos \\
    --features features/combined_all_visual.csv \\
    --out labels/segment_labels_manual.csv
        """
    )

    parser.add_argument('--segments', type=str, required=True,
                       help='Uncertain segments CSV (from score_segments_uncertainty.py)')
    parser.add_argument('--ranked', type=str, required=True,
                       help='Ranked segments CSV with predictions')
    parser.add_argument('--video-dir', type=str, required=True,
                       help='Directory containing video files')
    parser.add_argument('--out', type=str, default='labels/segment_labels_manual.csv',
                       help='Output labeled segments CSV')
    parser.add_argument('--features', type=str, default=None,
                       help='Optional: features CSV for preview mode')

    args = parser.parse_args()

    labeler = ActiveSegmentLabeler(
        segments_csv=args.segments,
        ranked_csv=args.ranked,
        video_dir=args.video_dir,
        output_csv=args.out,
        features_csv=args.features
    )

    labeler.run()


if __name__ == '__main__':
    main()
