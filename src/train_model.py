"""
Engagement Model Training with Leakage-Free Cross-Validation

Standard k-fold CV leaks information when consecutive frames from the same video
appear in both train and test sets. This module uses StratifiedGroupKFold to
ensure all frames from a video stay together, giving realistic performance estimates.

Supports two CV strategies:
- video: Tests generalization to new videos (recommended for model selection)
- participant: Tests generalization to new people (hardest, for final evaluation)
"""

import argparse
import pickle
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    GroupKFold,
    LeaveOneGroupOut,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

# Fix Windows console encoding for UTF-8
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except AttributeError:
        import codecs
        sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
        sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')


class EngagementModelTrainer:
    
    def __init__(self, input_path, model_type='lightgbm', cv_strategy='video',
                 cv_folds=5, feature_engineering=False, regularized=False, binary_labels=False,
                 label_source='original', drop_ambiguous=False):
        """
        Initialize trainer.
            input_path: Path to labeled features CSV
            model_type: 'randomforest' or 'lightgbm'
            cv_strategy: 'stratified', 'video', or 'participant'
            cv_folds: Number of CV folds
            feature_engineering: Whether to add engineered features
            regularized: Use strong regularization for LightGBM
            binary_labels: Convert to binary (high+medium vs low)
            label_source: 'original' or 'segment' - which label column to use
            drop_ambiguous: Drop ambiguous labels (label == -1) when using segment labels
        """
        self.input_path = Path(input_path)
        self.model_type = model_type.lower()
        self.cv_strategy = cv_strategy.lower()
        self.cv_folds = cv_folds
        self.feature_engineering = feature_engineering
        self.regularized = regularized
        self.binary_labels = binary_labels
        self.label_source = label_source
        self.drop_ambiguous = drop_ambiguous

        self.df = None
        self.X = None
        self.y = None
        self.groups = None
        self.feature_names = None
        self.model = None
        self.cv_results = {}

    def load_data(self):
        """Load and prepare dataset."""
        if not self.input_path.exists():
            raise FileNotFoundError(f"Input file not found: {self.input_path}")

        self.df = pd.read_csv(self.input_path)

        print(f"[OK] Loaded data from: {self.input_path}")
        print(f"  Total rows: {len(self.df)}")

        # Determine label column based on label source
        if self.label_source == 'segment':
            if 'segment_label' not in self.df.columns:
                raise ValueError("--label-source segment requires 'segment_label' column. Run apply_segment_labels.py first.")

            label_col = 'segment_label'
            print(f"\n[INFO] Using segment labels from column: {label_col}")

            # Remove unlabeled rows
            before_count = len(self.df)
            labeled_df = self.df[~self.df[label_col].isna()].copy()
            after_count = len(labeled_df)
            if before_count - after_count > 0:
                print(f"  Dropped {before_count - after_count} rows without segment labels")

            # Drop ambiguous labels if requested
            if self.drop_ambiguous:
                before_count = len(labeled_df)
                labeled_df = labeled_df[labeled_df[label_col] != -1].copy()
                after_count = len(labeled_df)
                if before_count - after_count > 0:
                    print(f"  Dropped {before_count - after_count} ambiguous labels (label == -1)")

            # Use segment_label as the engagement_label
            labeled_df['engagement_label'] = labeled_df[label_col].astype(int)

        else:
            # Use original labels
            if 'engagement_label' not in self.df.columns:
                raise ValueError("'engagement_label' column not found")

            label_col = 'engagement_label'
            print(f"\n[INFO] Using original labels from column: {label_col}")

            # Remove unlabeled rows
            labeled_df = self.df[~self.df[label_col].isna()].copy()
            unlabeled_count = len(self.df) - len(labeled_df)

            if unlabeled_count > 0:
                print(f"  [WARNING] Removed {unlabeled_count} unlabeled rows")

        # Check for video_id
        if 'video_id' not in self.df.columns:
            raise ValueError("'video_id' column not found (required for GroupKFold)")

        if len(labeled_df) == 0:
            raise ValueError("No labeled data found!")

        print(f"  Labeled rows: {len(labeled_df)}")

        # Feature engineering
        if self.feature_engineering:
            print("\n[OK] Applying feature engineering...")
            labeled_df = self._add_engineered_features(labeled_df)

        # Prepare features - VISUAL ONLY
        exclude_cols = [
            'timestamp', 'engagement_label', 'segment_label',
            'participant_id', 'video_id',
            'mouse_move_count', 'mouse_click_count',
            'key_press_count', 'total_interactions'
        ]

        visual_features = [
            'left_ear', 'right_ear', 'avg_ear', 'mar',
            'head_yaw', 'head_pitch', 'head_roll',
            'gaze_deviation', 'face_detected'
        ]

        # Get available features
        available_cols = set(labeled_df.columns)
        self.feature_names = [col for col in labeled_df.columns
                             if col not in exclude_cols and col in available_cols]

        print(f"\n  Features: {len(self.feature_names)}")
        if self.feature_engineering:
            eng_features = [f for f in self.feature_names if f not in visual_features]
            print(f"    Base features: {len(visual_features)}")
            print(f"    Engineered features: {len(eng_features)}")
            if eng_features:
                print(f"      {', '.join(eng_features[:5])}...")
        else:
            print(f"    {', '.join(self.feature_names[:5])}...")

        # Prepare X, y, groups
        self.X = labeled_df[self.feature_names].values
        self.y = labeled_df['engagement_label'].values.astype(int)

        # Convert to binary labels if requested
        if self.binary_labels:
            # Convert: low=0, medium+high=1 (engaged)
            self.y = (self.y >= 1).astype(int)
            print("\n  [INFO] Converted to binary labels: 0=low (disengaged), 1=medium+high (engaged)")

        # Groups for GroupKFold
        if self.cv_strategy == 'video':
            self.groups = labeled_df['video_id'].values
        elif self.cv_strategy == 'participant':
            if 'participant_id' not in labeled_df.columns:
                raise ValueError("'participant_id' column required for participant-based CV")
            self.groups = labeled_df['participant_id'].values
        else:
            self.groups = None

        # Dataset info
        unique_labels, counts = np.unique(self.y, return_counts=True)
        print(f"\n  Class distribution:")

        if len(unique_labels) == 2:
            class_names = {0: 'disengaged', 1: 'engaged'}
        elif len(unique_labels) == 3:
            class_names = {0: 'low', 1: 'medium', 2: 'high'}
        else:
            class_names = {i: f'class_{i}' for i in unique_labels}

        for cls, count in zip(unique_labels, counts):
            label_name = class_names.get(cls, f'class_{cls}')
            print(f"    Class {cls} ({label_name}): {count} samples ({count/len(self.y)*100:.1f}%)")

        # Group info
        if self.groups is not None:
            unique_groups = np.unique(self.groups)
            print(f"\n  Groups: {len(unique_groups)} unique {self.cv_strategy}s")

    def _add_engineered_features(self, df):
        """
        Add temporal features that capture behavior patterns over time.

        Raw per-frame values miss context: a single low EAR could be a blink
        or drowsiness. Rolling averages and velocities help distinguish
        momentary events from sustained states.
        """
        df = df.copy()

        # Sort by video_id and timestamp for proper rolling windows
        df = df.sort_values(['video_id', 'timestamp']).reset_index(drop=True)

        # Rolling averages (3-frame window)
        for col in ['avg_ear', 'gaze_deviation', 'head_yaw']:
            if col in df.columns:
                df[f'{col}_rolling_mean'] = df.groupby('video_id')[col].transform(
                    lambda x: x.rolling(window=3, min_periods=1).mean()
                )

        # Velocities (rate of change)
        for col in ['gaze_deviation', 'head_yaw', 'head_pitch']:
            if col in df.columns:
                df[f'{col}_velocity'] = df.groupby('video_id')[col].transform(
                    lambda x: x.diff().fillna(0)
                )

        # Blink rate proxy (sudden drops in avg_ear)
        if 'avg_ear' in df.columns:
            ear_diff = df.groupby('video_id')['avg_ear'].transform(lambda x: x.diff().fillna(0))
            df['blink_indicator'] = (ear_diff < -0.1).astype(int)

        return df

    def build_model(self):
        print(f"\n[OK] Building {self.model_type.upper()} pipeline...")

        if self.model_type == 'randomforest':
            classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                min_samples_split=10,
                min_samples_leaf=4,
                random_state=42,
                n_jobs=-1
            )
            print("  RandomForestClassifier:")
            print("    n_estimators=100, max_depth=8")

        elif self.model_type == 'lightgbm':
            if self.regularized:
                # Strongly regularized to reduce overfitting
                classifier = lgb.LGBMClassifier(
                    num_leaves=15,
                    max_depth=4,
                    learning_rate=0.05,
                    n_estimators=100,
                    min_child_samples=80,
                    reg_alpha=0.5,
                    reg_lambda=2.0,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1
                )
                print("  LGBMClassifier (REGULARIZED):")
                print("    num_leaves=15, max_depth=4, min_child_samples=80")
                print("    reg_lambda=2.0, subsample=0.8, colsample_bytree=0.8")
            else:
                # Default configuration
                classifier = lgb.LGBMClassifier(
                    num_leaves=31,
                    learning_rate=0.05,
                    n_estimators=200,
                    min_child_samples=20,
                    reg_alpha=0.1,
                    reg_lambda=0.1,
                    random_state=42,
                    n_jobs=-1,
                    verbose=-1
                )
                print("  LGBMClassifier:")
                print("    num_leaves=31, learning_rate=0.05, n_estimators=200")

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        # Pipeline with imputation
        self.model = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('classifier', classifier)
        ])

    def cross_validate_model(self):
        """
        Evaluate model performance with the chosen CV strategy.

        Reports both train and test scores to detect overfitting (large gap
        between them indicates the model memorized training data).
        """
        print(f"\n[OK] Running {self.cv_folds}-fold {self.cv_strategy.upper()} cross-validation...")

        # Select CV splitter
        if self.cv_strategy == 'stratified':
            cv_splitter = StratifiedKFold(
                n_splits=self.cv_folds,
                shuffle=True,
                random_state=42
            )
            print("  [WARNING] StratifiedKFold may have data leakage (same video in train/test)")
            cv_groups = None

        elif self.cv_strategy == 'video':
            # Use StratifiedGroupKFold to ensure all classes present in every fold
            cv_splitter = StratifiedGroupKFold(n_splits=self.cv_folds)
            cv_groups = self.groups
            print(f"  StratifiedGroupKFold by video_id (no leakage, stratified)")

        elif self.cv_strategy == 'participant':
            # Determine optimal n_splits for participant-based CV
            n_participants = len(np.unique(self.groups))
            max_splits = min(self.cv_folds, n_participants)

            if max_splits < self.cv_folds:
                print(f"  [INFO] Adjusting folds from {self.cv_folds} to {max_splits} (only {n_participants} participants)")

            cv_splitter = GroupKFold(n_splits=max_splits)
            cv_groups = self.groups
            print(f"  GroupKFold by participant_id ({max_splits} folds, no leakage)")

        else:
            raise ValueError(f"Unknown CV strategy: {self.cv_strategy}")

        # Print fold diagnostics before CV
        if cv_groups is not None:
            print(f"\n  Fold diagnostics:")
            for fold_idx, (train_idx, test_idx) in enumerate(cv_splitter.split(self.X, self.y, cv_groups), 1):
                y_test = self.y[test_idx]
                unique_test, counts_test = np.unique(y_test, return_counts=True)

                class_str = ', '.join([f"class {cls}={count}" for cls, count in zip(unique_test, counts_test)])
                print(f"    Fold {fold_idx}: {len(test_idx)} test samples ({class_str})")

        # Cross-validate
        scoring = {
            'accuracy': 'accuracy',
            'precision': 'precision_macro',
            'recall': 'recall_macro',
            'f1': 'f1_macro'
        }

        self.cv_results = cross_validate(
            self.model,
            self.X,
            self.y,
            groups=cv_groups,
            cv=cv_splitter,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1
        )

        print("\n  Cross-validation complete!")

        # Print results
        print(f"\n  Results (mean ± std):")
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            test_scores = self.cv_results[f'test_{metric}']
            train_scores = self.cv_results[f'train_{metric}']
            print(f"    {metric.capitalize()}:")
            print(f"      Test:  {test_scores.mean():.3f} ± {test_scores.std():.3f}")
            print(f"      Train: {train_scores.mean():.3f} ± {train_scores.std():.3f}")

        # Overfitting check
        train_acc = self.cv_results['train_accuracy'].mean()
        test_acc = self.cv_results['test_accuracy'].mean()
        gap = train_acc - test_acc
        if gap > 0.15:
            print(f"\n  [WARNING] Large train-test gap ({gap:.3f}) - possible overfitting")

    def train_final_model(self):
        """Train final model on all data."""
        print("\n[OK] Training final model on full dataset...")

        self.model.fit(self.X, self.y)

        # Feature importance
        classifier = self.model.named_steps['classifier']

        if self.model_type == 'randomforest':
            importances = classifier.feature_importances_
        elif self.model_type == 'lightgbm':
            importances = classifier.feature_importances_
        else:
            importances = None

        if importances is not None:
            indices = np.argsort(importances)[::-1]
            print("\n  Feature Importance (top 10):")
            for i, idx in enumerate(indices[:min(10, len(indices))]):
                print(f"    {i+1:2d}. {self.feature_names[idx]:30s}: {importances[idx]:.4f}")

        # Training set performance
        y_pred = self.model.predict(self.X)
        train_acc = accuracy_score(self.y, y_pred)
        print(f"\n  Training Set Accuracy: {train_acc:.3f}")

    def save_model(self, output_path):
        """Save trained model."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'wb') as f:
            pickle.dump(self.model, f)

        print(f"\n[OK] Saved model to: {output_path}")

    def save_report(self, report_path):
        """Generate detailed report."""
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)

        lines = []
        lines.append("="*60)
        lines.append(f"ENGAGEMENT MODEL TRAINING REPORT")
        lines.append("="*60)
        lines.append("")

        # Model configuration
        lines.append(f"Model Type: {self.model_type.upper()}")
        lines.append(f"CV Strategy: {self.cv_strategy}")
        lines.append(f"CV Folds: {self.cv_folds}")
        lines.append(f"Feature Engineering: {self.feature_engineering}")
        lines.append("")

        # Dataset
        lines.append(f"Dataset:")
        lines.append(f"  Total samples: {len(self.y)}")
        lines.append(f"  Features: {len(self.feature_names)}")

        unique_labels, counts = np.unique(self.y, return_counts=True)
        if len(unique_labels) == 3:
            class_names = {0: 'low', 1: 'medium', 2: 'high'}
        else:
            class_names = {i: f'class_{i}' for i in unique_labels}

        for cls, count in zip(unique_labels, counts):
            lines.append(f"  Class {cls} ({class_names[cls]}): {count} ({count/len(self.y)*100:.1f}%)")
        lines.append("")

        # CV Results
        lines.append(f"Cross-Validation Results ({self.cv_folds}-fold {self.cv_strategy}):")
        lines.append("")
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            test_scores = self.cv_results[f'test_{metric}']
            train_scores = self.cv_results[f'train_{metric}']
            lines.append(f"  {metric.upper()}:")
            lines.append(f"    Test:  {test_scores.mean():.4f} ± {test_scores.std():.4f}")
            lines.append(f"    Train: {train_scores.mean():.4f} ± {train_scores.std():.4f}")
        lines.append("")

        # Feature importance
        classifier = self.model.named_steps['classifier']
        if hasattr(classifier, 'feature_importances_'):
            importances = classifier.feature_importances_
            indices = np.argsort(importances)[::-1]
            lines.append("Feature Importance (top 15):")
            for i, idx in enumerate(indices[:min(15, len(indices))]):
                lines.append(f"  {i+1:2d}. {self.feature_names[idx]:30s}: {importances[idx]:.4f}")
            lines.append("")

        # Interpretation
        test_acc = self.cv_results['test_accuracy'].mean()
        random_baseline = 1.0 / len(unique_labels)
        lines.append("Interpretation:")
        lines.append(f"  Test accuracy: {test_acc:.3f}")
        lines.append(f"  Random baseline: {random_baseline:.3f}")
        lines.append(f"  Improvement: {(test_acc - random_baseline):.3f} ({(test_acc / random_baseline - 1)*100:.1f}%)")
        lines.append("")

        lines.append("="*60)

        # Write report
        with open(report_path, 'w') as f:
            f.write('\n'.join(lines))

        print(f"[OK] Saved report to: {report_path}")


def compare_cv_strategies(input_path, model_type='lightgbm'):
    """
    Run all CV strategies side-by-side to quantify data leakage impact.

    The gap between stratified (leaky) and video/participant (clean) scores
    reveals how much "cheating" inflates the apparent performance.
    """
    print("\n" + "="*60)
    print("COMPARING CV STRATEGIES")
    print("="*60)
    print(f"Model: {model_type.upper()}\n")

    strategies = ['stratified', 'video', 'participant']
    results = {}

    for strategy in strategies:
        print(f"\n{'─'*60}")
        print(f"Strategy: {strategy.upper()}")
        print(f"{'─'*60}")

        try:
            trainer = EngagementModelTrainer(
                input_path=input_path,
                model_type=model_type,
                cv_strategy=strategy,
                cv_folds=5,
                feature_engineering=False
            )

            trainer.load_data()
            trainer.build_model()
            trainer.cross_validate_model()

            results[strategy] = {
                'test_acc': trainer.cv_results['test_accuracy'].mean(),
                'test_std': trainer.cv_results['test_accuracy'].std(),
                'train_acc': trainer.cv_results['train_accuracy'].mean()
            }

        except Exception as e:
            print(f"[ERROR] {strategy} failed: {e}")
            results[strategy] = None

    # Summary comparison
    print("\n" + "="*60)
    print("CV STRATEGY COMPARISON SUMMARY")
    print("="*60)
    print(f"{'Strategy':<15} {'Test Acc':<12} {'Train Acc':<12} {'Gap':<10} {'Notes'}")
    print("─"*60)

    for strategy in strategies:
        if results[strategy]:
            r = results[strategy]
            gap = r['train_acc'] - r['test_acc']
            test_str = f"{r['test_acc']:.3f}±{r['test_std']:.3f}"
            train_str = f"{r['train_acc']:.3f}"
            gap_str = f"{gap:.3f}"

            if strategy == 'stratified':
                note = "⚠️ LEAKAGE"
            elif strategy == 'video':
                note = "✓ No leakage"
            else:
                note = "✓ Hardest test"

            print(f"{strategy:<15} {test_str:<12} {train_str:<12} {gap_str:<10} {note}")
        else:
            print(f"{strategy:<15} {'FAILED':<12}")

    print("="*60)
    print("\nInterpretation:")
    print("  - Stratified: May show inflated performance (same video in train/test)")
    print("  - Video: Realistic (StratifiedGroupKFold - generalizes to new videos)")
    print("  - Participant: Hardest (generalizes to completely new people)")
    print("\n  Recommended: Use 'video' for model selection, 'participant' for final eval")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(
        description="Train engagement detection model with proper CV",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train LightGBM with video-based CV (recommended)
  python src/train_model.py --model lightgbm --cv-strategy video

  # Train RandomForest with participant-based CV
  python src/train_model.py --model randomforest --cv-strategy participant

  # Compare all CV strategies
  python src/train_model.py --compare-cv

  # With feature engineering
  python src/train_model.py --model lightgbm --cv-strategy video --feature-engineering

CV Strategies:
  stratified   - Standard k-fold (WARNING: may have data leakage)
  video        - StratifiedGroupKFold by video_id (no leakage + balanced, recommended)
  participant  - GroupKFold by participant_id (hardest, person-independent)
        """
    )

    parser.add_argument(
        '--input',
        type=str,
        default='features/combined_all_visual.csv',
        help='Input labeled features CSV'
    )

    parser.add_argument(
        '--model',
        type=str,
        choices=['randomforest', 'lightgbm'],
        default='lightgbm',
        help='Model type (default: lightgbm)'
    )

    parser.add_argument(
        '--cv-strategy',
        type=str,
        choices=['stratified', 'video', 'participant'],
        default='video',
        help='Cross-validation strategy (default: video)'
    )

    parser.add_argument(
        '--cv-folds',
        type=int,
        default=5,
        help='Number of CV folds (default: 5)'
    )

    parser.add_argument(
        '--feature-engineering',
        action='store_true',
        help='Add engineered features (rolling avg, velocity, etc.)'
    )

    parser.add_argument(
        '--regularized',
        action='store_true',
        help='Use strong regularization for LightGBM (reduce overfitting)'
    )

    parser.add_argument(
        '--binary-labels',
        action='store_true',
        help='Convert to binary classification (low vs medium+high)'
    )

    parser.add_argument(
        '--label-source',
        type=str,
        choices=['original', 'segment'],
        default='original',
        help='Label source: original (use engagement_label) or segment (use segment_label column)'
    )

    parser.add_argument(
        '--drop-ambiguous',
        action='store_true',
        help='Drop ambiguous labels (label == -1) when using segment labels'
    )

    parser.add_argument(
        '--compare-cv',
        action='store_true',
        help='Compare all CV strategies (ignores other options)'
    )

    parser.add_argument(
        '--model-output',
        type=str,
        default='models/engagement_model.pkl',
        help='Output model file'
    )

    parser.add_argument(
        '--report-output',
        type=str,
        default='reports/model_metrics.txt',
        help='Output report file'
    )

    args = parser.parse_args()

    try:
        if args.compare_cv:
            # Compare all CV strategies
            compare_cv_strategies(args.input, args.model)
        else:
            # Train single model
            trainer = EngagementModelTrainer(
                input_path=args.input,
                model_type=args.model,
                cv_strategy=args.cv_strategy,
                cv_folds=args.cv_folds,
                feature_engineering=args.feature_engineering,
                regularized=args.regularized,
                binary_labels=args.binary_labels,
                label_source=args.label_source,
                drop_ambiguous=args.drop_ambiguous
            )

            trainer.load_data()
            trainer.build_model()
            trainer.cross_validate_model()
            trainer.train_final_model()
            trainer.save_model(args.model_output)
            trainer.save_report(args.report_output)

            print("\n[SUCCESS] Training complete!")

    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
