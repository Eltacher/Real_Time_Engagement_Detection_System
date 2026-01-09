"""
Batch Video Processing for Engagement Detection

Automates the tedious process of running extract_visual.py on each video.
Filename conventions (p01_high.mp4) assign labels automatically, so the
entire feature extraction + labeling pipeline runs with a single command.
"""

import argparse
import sys
from pathlib import Path
import re

import pandas as pd

# Fix Windows console encoding for UTF-8
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')


class BatchVideoProcessor:
  
    def __init__(self, video_dir, output_csv, features_dir):

        self.video_dir = Path(video_dir)
        self.output_csv = Path(output_csv)
        self.features_dir = Path(features_dir)

        self.video_files = []
        self.processed_count = 0
        self.failed_count = 0

    def find_videos(self):
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']

        self.video_files = []
        for ext in video_extensions:
            self.video_files.extend(self.video_dir.glob(f'*{ext}'))

        self.video_files.sort()

        print(f"[OK] Found {len(self.video_files)} video files in {self.video_dir}")
        return len(self.video_files)

    def extract_label_from_filename(self, filename):
        """
        Extract engagement label from filename.

        Expected format: pXX_engagement.mp4 or pXX_task_engagement.mp4
        (case-insensitive)

        Returns:
            engagement_level (str): 'high', 'medium', or 'low'
            participant_id (str): 'p01', 'p02', etc.
        """
        stem = filename.stem.lower()  # Convert to lowercase for matching

        # (case-insensitive)
        patterns = [
            r'p(\d+)_(high|medium|low)',           
            r'p(\d+)_\w+_(high|medium|low)',       
        ]

        for pattern in patterns:
            match = re.search(pattern, stem, re.IGNORECASE)
            if match:
                participant_id = f"p{match.group(1).zfill(2)}"
                engagement_level = match.group(2).lower()  # Normalize to lowercase
                return engagement_level, participant_id

        # If no match, warn and return None
        print(f"  [WARNING] Could not extract label from filename: {filename.name}")
        return None, None

    def process_single_video(self, video_path):
        import subprocess

        # Generate output CSV path
        video_name = video_path.stem
        output_csv = self.features_dir / f"{video_name}_visual.csv"

        # Run extract_visual.py as subprocess
        cmd = [
            sys.executable,
            "src/extract_visual.py",
            "--input", str(video_path),
            "--output", str(output_csv)
        ]

        print(f"\n  Processing: {video_path.name}")
        print(f"    Running: extract_visual.py")

        try:
            result = subprocess.run(
                cmd,
                cwd=Path.cwd(),
                capture_output=True,
                text=True,
                timeout=600  # 10 minute timeout
            )

            if result.returncode == 0:
                print(f"    [OK] Features saved to: {output_csv.name}")
                return output_csv
            else:
                print(f"    [ERROR] Failed to process video")
                print(f"    Error: {result.stderr[:200]}")
                return None

        except subprocess.TimeoutExpired:
            print(f"    [ERROR] Processing timeout (>10 minutes)")
            return None
        except Exception as e:
            print(f"    [ERROR] {e}")
            return None

    def combine_features(self, feature_csv_paths):

        print(f"\n[OK] Combining {len(feature_csv_paths)} feature files...")

        all_data = []

        for csv_path in feature_csv_paths:
            # Read features
            df = pd.read_csv(csv_path)

            # Extract label from filename
            video_name = csv_path.stem.replace('_visual', '')
            engagement_level, participant_id = self.extract_label_from_filename(Path(video_name))

            if engagement_level is None:
                print(f"  [WARNING] Skipping {csv_path.name} - no label")
                continue

            # Convert engagement level to numeric (for 3-class or binary)
            # 3-class: low=0, medium=1, high=2
            label_map = {'low': 0, 'medium': 1, 'high': 2}
            df['engagement_label'] = label_map[engagement_level]
            df['participant_id'] = participant_id
            df['video_id'] = video_name

            all_data.append(df)
            print(f"  Added: {video_name} ({len(df)} samples, label={engagement_level})")

        # Combine all dataframes
        combined_df = pd.concat(all_data, ignore_index=True)

        print(f"\n[OK] Combined dataset:")
        print(f"  Total samples: {len(combined_df)}")
        print(f"  Total participants: {combined_df['participant_id'].nunique()}")
        print(f"  Features: {len([c for c in combined_df.columns if c not in ['timestamp', 'engagement_label', 'participant_id', 'video_id']])}")

        # Class distribution
        print(f"\n  Class distribution:")
        for label, count in combined_df['engagement_label'].value_counts().sort_index().items():
            label_name = ['low', 'medium', 'high'][label]
            print(f"    {label} ({label_name}): {count} samples ({count/len(combined_df)*100:.1f}%)")

        return combined_df

    def run(self):
        
        print("="*60)
        print("BATCH VIDEO PROCESSING")
        print("="*60)

        # Find videos
        num_videos = self.find_videos()
        if num_videos == 0:
            print(f"\n[ERROR] No videos found in {self.video_dir}")
            print("  Please place videos in data/raw_videos/")
            return False

        # Create features directory
        self.features_dir.mkdir(parents=True, exist_ok=True)

        # Process each video
        print(f"\n{'='*60}")
        print(f"PROCESSING {num_videos} VIDEOS")
        print(f"{'='*60}")

        feature_csv_paths = []

        for i, video_path in enumerate(self.video_files, 1):
            print(f"\n[{i}/{num_videos}] {video_path.name}")

            output_csv = self.process_single_video(video_path)

            if output_csv and output_csv.exists():
                feature_csv_paths.append(output_csv)
                self.processed_count += 1
            else:
                self.failed_count += 1

        # Summary
        print(f"\n{'='*60}")
        print("PROCESSING SUMMARY")
        print(f"{'='*60}")
        print(f"  Successful: {self.processed_count}/{num_videos}")
        print(f"  Failed: {self.failed_count}/{num_videos}")

        if self.processed_count == 0:
            print("\n[ERROR] No videos processed successfully")
            return False

        # Combine features
        combined_df = self.combine_features(feature_csv_paths)

        # Save combined dataset
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        combined_df.to_csv(self.output_csv, index=False)

        print(f"\n[OK] Saved combined dataset to: {self.output_csv}")
        print(f"  Rows: {len(combined_df)}")
        print(f"  Columns: {len(combined_df.columns)}")

        print("\n[SUCCESS] Batch processing complete!")
        print(f"\nNext steps:")
        print(f"  1. Review dataset: features/combined_all_visual.csv")
        print(f"  2. Train model: python src/train_baseline.py --input {self.output_csv}")

        return True


def main():
    
    parser = argparse.ArgumentParser(
        description="Batch process videos for engagement detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all videos in default directory
  python src/batch_process_videos.py

  # Custom directories
  python src/batch_process_videos.py --video-dir data/raw_videos --output features/combined.csv

File Naming Convention:
  Videos should be named: pXX_engagement.mp4

  Examples:
    p01_high.mp4      (participant 1, high engagement)
    p01_medium.mp4    (participant 1, medium engagement)
    p01_low.mp4       (participant 1, low engagement)
    p02_high.mp4      (participant 2, high engagement)
    ...

  Alternative with task:
    p01_reading_high.mp4
    p01_watching_low.mp4

Output:
  - Individual feature CSVs: features/visual/pXX_engagement_visual.csv
  - Combined dataset: features/combined_all_visual.csv
        """
    )

    parser.add_argument(
        '--video-dir',
        type=str,
        default='data/raw_videos',
        help='Directory containing video files (default: data/raw_videos)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='features/combined_all_visual.csv',
        help='Output combined CSV file (default: features/combined_all_visual.csv)'
    )

    parser.add_argument(
        '--features-dir',
        type=str,
        default='features/visual',
        help='Directory to save individual feature CSVs (default: features/visual)'
    )

    args = parser.parse_args()

    try:
        processor = BatchVideoProcessor(
            video_dir=args.video_dir,
            output_csv=args.output,
            features_dir=args.features_dir
        )

        success = processor.run()

        if not success:
            sys.exit(1)

    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
