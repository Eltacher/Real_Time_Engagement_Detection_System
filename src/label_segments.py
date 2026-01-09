"""
Interactive Segment Labeling Tool

Plays video segments and captures human engagement judgments for training data.
The ambiguous (-1) option lets annotators skip unclear cases rather than
forcing a guess that would add noise to the dataset.
"""

import pandas as pd
import numpy as np
import cv2
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime


class SegmentLabeler:
    """Interactive labeling tool for video segments."""

    def __init__(self, segments_csv, video_dir, output_csv, features_csv=None):
        self.segments_csv = segments_csv
        self.video_dir = Path(video_dir)
        self.output_csv = output_csv
        self.features_csv = features_csv

        # Load segments
        self.segments = pd.read_csv(segments_csv)

        # Load existing labels if output file exists
        output_path = Path(output_csv)
        if output_path.exists():
            print(f"[INFO] Loading existing labels from: {output_csv}")
            existing = pd.read_csv(output_csv)
            # Merge with segments
            self.segments = self.segments.merge(
                existing[['segment_id', 'label']],
                on='segment_id',
                how='left',
                suffixes=('', '_existing')
            )
            if 'label_existing' in self.segments.columns:
                self.segments['label'] = self.segments['label_existing'].fillna(self.segments['label'])
                self.segments = self.segments.drop(columns=['label_existing'])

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

        # Save only segment_id and label
        save_df = self.segments[['segment_id', 'video_id', 'start_time', 'end_time', 'label']].copy()
        save_df.to_csv(output_path, index=False)

        labeled_count = save_df['label'].notna().sum()
        print(f"\n[SAVED] Progress: {labeled_count}/{len(save_df)} segments labeled")

    def show_video_segment(self, segment):
        """Show video segment if available."""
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

        # Seek to start time
        start_frame = int(start_time * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        print(f"\n  [VIDEO MODE] Playing segment: {start_time:.1f}s - {end_time:.1f}s")
        print(f"  Video path: {video_path}")
        print(f"  Watch the video, then press a key to label...")

        while True:
            # Reset to start
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            # Play segment
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                current_time = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if current_time >= end_time:
                    break

                # Add overlay with background rectangles for visibility
                h, w = frame.shape[:2]

                # Segment info (top)
                cv2.rectangle(frame, (10, 10), (w-10, 70), (0, 0, 0), -1)
                cv2.rectangle(frame, (10, 10), (w-10, 70), (0, 255, 0), 2)
                cv2.putText(frame, f"Segment {segment['segment_id']}: {current_time:.1f}s",
                           (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

                # Instructions (bottom) - dark background
                cv2.rectangle(frame, (10, h-110), (w-10, h-10), (0, 0, 0), -1)
                cv2.rectangle(frame, (10, h-110), (w-10, h-10), (0, 255, 255), 2)

                cv2.putText(frame, "0=Disengaged | 1=Engaged | -=Ambiguous",
                           (20, h-70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.putText(frame, "SPACE=Replay | N=Next | P=Prev | Q=Quit",
                           (20, h-30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

                cv2.imshow('Segment Labeling', frame)

                key = cv2.waitKey(30) & 0xFF
                if key != 255:  # Key pressed
                    cap.release()
                    cv2.destroyAllWindows()
                    return key

            # Wait for input after segment ends
            # Add dark background for visibility
            text = "SEGMENT ENDED - Press key to continue"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
            text_x = (w - text_size[0]) // 2
            text_y = h // 2

            # Background rectangle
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
            cv2.imshow('Segment Labeling', frame)

            key = cv2.waitKey(0) & 0xFF
            if key != ord(' '):  # Not replay
                cap.release()
                cv2.destroyAllWindows()
                return key

    def show_feature_preview(self, segment):
        """Show feature preview if video not available."""
        if self.features_df is None:
            print("\n  [ERROR] No features CSV provided for preview mode")
            print("  Skipping to next segment...")
            return None

        video_id = segment['video_id']
        start_time = segment['start_time']
        end_time = segment['end_time']

        print(f"\n  [FEATURE PREVIEW MODE] Showing feature plots...")
        print(f"  Video not available, using extracted features instead")

        # Get time column
        time_col = 'timestamp' if 'timestamp' in self.features_df.columns else 'elapsed_sec'

        # Filter segment data
        segment_data = self.features_df[
            (self.features_df['video_id'] == video_id) &
            (self.features_df[time_col] >= start_time) &
            (self.features_df[time_col] < end_time)
        ]

        if len(segment_data) == 0:
            print("\n  [WARNING] No features found for this segment")
            print("  Skipping to next segment...")
            return None

        # Plot features
        fig, axes = plt.subplots(3, 1, figsize=(12, 8))
        fig.suptitle(f"Segment {segment['segment_id']}: {video_id} ({start_time:.1f}-{end_time:.1f}s)",
                     fontsize=14, fontweight='bold')

        # Plot EAR (eye aspect ratio)
        if 'avg_ear' in segment_data.columns:
            axes[0].plot(segment_data[time_col], segment_data['avg_ear'], 'b-', linewidth=2)
            axes[0].set_ylabel('Avg EAR (Eye Openness)', fontsize=11)
            axes[0].axhline(y=0.2, color='r', linestyle='--', alpha=0.5, label='Blink threshold')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

        # Plot MAR (mouth aspect ratio)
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

        # Add instructions with better visibility
        instruction_text = "Close plot window, then press:\n0=Disengaged | 1=Engaged | -=Ambiguous | N=Next | P=Prev | Q=Quit"
        fig.text(0.5, 0.02, instruction_text,
                ha='center', fontsize=12, weight='bold',
                bbox=dict(boxstyle='round,pad=0.8', facecolor='yellow', alpha=0.9, edgecolor='black', linewidth=2))

        plt.show()

        # Get keyboard input after plot closes
        print("\n  Enter label (0=Disengaged, 1=Engaged, -=Ambiguous, n=Next, p=Prev, q=Quit): ", end='')
        user_input = input().strip().lower()

        key_map = {
            '0': ord('0'),
            '1': ord('1'),
            '-': ord('-'),
            'n': ord('n'),
            'p': ord('p'),
            'q': ord('q'),
        }

        return key_map.get(user_input, ord('n'))

    def label_segment(self, segment):
        """Label a single segment."""
        print(f"\n{'='*70}")
        print(f"Segment {segment['segment_id']} / {len(self.segments)-1}")
        print(f"  Video: {segment['video_id']}")
        print(f"  Time: {segment['start_time']:.1f}s - {segment['end_time']:.1f}s ({segment['end_time']-segment['start_time']:.1f}s)")
        print(f"  Frames: {segment['frame_count']}")
        print(f"{'='*70}")
        print(f"\n  CONTROLS:")
        print(f"    0 = Disengaged  |  1 = Engaged  |  - = Ambiguous")
        print(f"    N = Next  |  P = Previous  |  Q = Quit & Save")
        print(f"    SPACE = Replay (video mode only)")
        print()

        # Try video first
        key = self.show_video_segment(segment)

        # Fallback to feature preview if video failed
        if key is False:
            print("\n  [FALLBACK] Using feature preview mode...")
            key = self.show_feature_preview(segment)

        if key is None:
            return 'skip'

        # Process key
        if key == ord('0'):
            return 0  # Disengaged
        elif key == ord('1'):
            return 1  # Engaged
        elif key == ord('-'):
            return -1  # Ambiguous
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
        """Run interactive labeling session."""
        print(f"\n{'='*70}")
        print(f"  SEGMENT LABELING TOOL")
        print(f"{'='*70}\n")
        print(f"Total segments: {len(self.segments)}")
        print(f"Already labeled: {self.segments['label'].notna().sum()}")
        print(f"Remaining: {self.segments['label'].isna().sum()}\n")
        print(f"Controls:")
        print(f"  0 = Disengaged (low attention)")
        print(f"  1 = Engaged (high attention)")
        print(f"  - = Ambiguous/transition (exclude from training)")
        print(f"  N = Skip to next")
        print(f"  P = Go to previous")
        print(f"  Q = Quit and save")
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
                    # Save label
                    self.segments.at[self.current_idx, 'label'] = result
                    print(f"  ✓ Labeled as: {result}")

                    autosave_counter += 1
                    if autosave_counter >= 10:
                        self.save_progress()
                        autosave_counter = 0

                    self.current_idx += 1

        except KeyboardInterrupt:
            print("\n\n[INFO] Interrupted by user (Ctrl+C)")

        finally:
            # Final save
            self.save_progress()

            # Print summary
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
            print(f"\nNext step:")
            print(f"  python src/apply_segment_labels.py --input features/combined_all_visual.csv --segments {self.output_csv} --out features/combined_all_visual_segment_labeled.csv")
            print()


def main():
    parser = argparse.ArgumentParser(
        description='Interactive segment labeling tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python src/label_segments.py --segments labels/segments_to_label.csv --video-dir data/raw_videos --out labels/segment_labels.csv

  # With feature preview fallback:
  python src/label_segments.py --segments labels/segments_to_label.csv --video-dir data/raw_videos --features features/combined_all_visual.csv --out labels/segment_labels.csv
        """
    )

    parser.add_argument(
        '--segments',
        type=str,
        required=True,
        help='Input segments CSV (from build_segments.py)'
    )
    parser.add_argument(
        '--video-dir',
        type=str,
        required=True,
        help='Directory containing video files'
    )
    parser.add_argument(
        '--out',
        type=str,
        default='labels/segment_labels.csv',
        help='Output labeled segments CSV (default: labels/segment_labels.csv)'
    )
    parser.add_argument(
        '--features',
        type=str,
        default=None,
        help='Optional: features CSV for preview mode fallback'
    )

    args = parser.parse_args()

    labeler = SegmentLabeler(
        segments_csv=args.segments,
        video_dir=args.video_dir,
        output_csv=args.out,
        features_csv=args.features
    )

    labeler.run()


if __name__ == '__main__':
    main()
