"""
Generate Poster Figures for RF Binary Final Model

Based on: reports/rf_binary_final_report.txt
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

# Create output directory
output_dir = Path('reports/poster_figures/rf_binary_final')
output_dir.mkdir(parents=True, exist_ok=True)

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 12

# =============================================================================
# FIGURE 1: MODEL PERFORMANCE METRICS (Bar Chart)
# =============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
test_scores = [70.55, 66.11, 65.14, 64.95]
train_scores = [87.78, 88.21, 83.84, 85.46]
std_devs = [3.31, 6.19, 6.66, 6.44]

x = np.arange(len(metrics))
width = 0.35

bars1 = ax.bar(x - width/2, test_scores, width, label='Test', color='#2ecc71', yerr=std_devs, capsize=5)
bars2 = ax.bar(x + width/2, train_scores, width, label='Train', color='#3498db')

ax.set_ylabel('Score (%)', fontsize=14)
ax.set_title('Model Performance Metrics\n(5-Fold Cross-Validation, Random Forest - Binary)', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=12)
ax.legend(fontsize=12)
ax.set_ylim(0, 105)

# Add value labels on bars
for bar, val in zip(bars1, test_scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 6, f'{val:.1f}%',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

for bar, val in zip(bars2, train_scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}%',
            ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig(output_dir / 'fig1_performance_metrics.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"[OK] Saved: {output_dir / 'fig1_performance_metrics.png'}")

# =============================================================================
# FIGURE 2: FEATURE IMPORTANCE (Horizontal Bar Chart)
# =============================================================================

fig, ax = plt.subplots(figsize=(10, 7))

features = ['Average EAR', 'Gaze Deviation', 'Right EAR', 'Left EAR', 'MAR',
            'Head Yaw', 'Head Roll', 'Head Pitch', 'Face Detected']
importance = [21.82, 17.49, 17.21, 13.76, 8.75, 8.59, 5.97, 4.43, 1.99]
colors = ['#3498db', '#e74c3c', '#3498db', '#3498db', '#9b59b6',
          '#f39c12', '#f39c12', '#f39c12', '#95a5a6']

# Reverse for horizontal bar chart (top to bottom)
features = features[::-1]
importance = importance[::-1]
colors = colors[::-1]

bars = ax.barh(features, importance, color=colors)

ax.set_xlabel('Importance (%)', fontsize=14)
ax.set_title('Feature Importance Ranking\n(Random Forest - Binary Classification)', fontsize=16, fontweight='bold')

# Add value labels
for bar, val in zip(bars, importance):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, f'{val:.2f}%',
            ha='left', va='center', fontsize=11)

# Legend
legend_patches = [
    mpatches.Patch(color='#3498db', label='Eye State (EAR)'),
    mpatches.Patch(color='#e74c3c', label='Eye Tracking (Gaze)'),
    mpatches.Patch(color='#9b59b6', label='Mouth State (MAR)'),
    mpatches.Patch(color='#f39c12', label='Head Pose'),
    mpatches.Patch(color='#95a5a6', label='Detection')
]
ax.legend(handles=legend_patches, loc='lower right', fontsize=10)

ax.set_xlim(0, 28)
plt.tight_layout()
plt.savefig(output_dir / 'fig2_feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"[OK] Saved: {output_dir / 'fig2_feature_importance.png'}")

# =============================================================================
# FIGURE 3: DATASET & MODEL INFO TABLE
# =============================================================================

fig, ax = plt.subplots(figsize=(10, 6))
ax.axis('off')

table_data = [
    ['Dataset', '2,892 samples'],
    ['Features', '9 visual features'],
    ['Classes', 'Engaged (66.7%) / Disengaged (33.3%)'],
    ['Model', 'Random Forest Classifier'],
    ['Trees', '100 estimators'],
    ['Max Depth', '8'],
    ['CV Strategy', '5-Fold Stratified Group K-Fold'],
    ['Test Accuracy', '70.55% +/- 3.31%'],
    ['Test F1-Score', '64.95% +/- 6.44%'],
    ['Improvement', '+41.1% over random baseline']
]

table = ax.table(cellText=table_data,
                 colLabels=['Parameter', 'Value'],
                 cellLoc='left',
                 loc='center',
                 colWidths=[0.4, 0.5])

table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 1.8)

# Style header
for i in range(2):
    table[(0, i)].set_facecolor('#3498db')
    table[(0, i)].set_text_props(color='white', fontweight='bold')

# Alternate row colors
for i in range(1, len(table_data) + 1):
    color = '#ecf0f1' if i % 2 == 0 else 'white'
    for j in range(2):
        table[(i, j)].set_facecolor(color)

ax.set_title('RF Binary Final - Model Summary', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(output_dir / 'fig3_model_summary.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"[OK] Saved: {output_dir / 'fig3_model_summary.png'}")

# =============================================================================
# FIGURE 4: FEATURE CATEGORIES PIE CHART
# =============================================================================

fig, ax = plt.subplots(figsize=(8, 8))

# Sum of feature importances by category
categories = ['Eye State\n(EAR)', 'Eye Tracking\n(Gaze)', 'Head Pose', 'Mouth State\n(MAR)', 'Detection']
values = [52.79, 17.49, 18.99, 8.75, 1.99]  # avg_ear + right_ear + left_ear, gaze, head_*, mar, face_detected
colors = ['#3498db', '#e74c3c', '#f39c12', '#9b59b6', '#95a5a6']
explode = (0.08, 0.05, 0, 0, 0)

wedges, texts, autotexts = ax.pie(values, labels=categories, colors=colors, explode=explode,
                                   autopct='%1.1f%%', startangle=90,
                                   textprops={'fontsize': 11})

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')

ax.set_title('Feature Importance by Category\n(RF Binary Final)', fontsize=16, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / 'fig4_feature_categories.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"[OK] Saved: {output_dir / 'fig4_feature_categories.png'}")

# =============================================================================
# FIGURE 5: TRAIN VS TEST COMPARISON (Gap Analysis)
# =============================================================================

fig, ax = plt.subplots(figsize=(10, 6))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
test_scores = [70.55, 66.11, 65.14, 64.95]
train_scores = [87.78, 88.21, 83.84, 85.46]
gaps = [t - te for t, te in zip(train_scores, test_scores)]

x = np.arange(len(metrics))
width = 0.6

bars = ax.bar(x, gaps, width, color=['#e74c3c' if g > 15 else '#f39c12' for g in gaps])

ax.set_ylabel('Train - Test Gap (%)', fontsize=14)
ax.set_title('Overfitting Analysis\n(Train-Test Performance Gap)', fontsize=16, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=12)
ax.axhline(y=15, color='#e74c3c', linestyle='--', linewidth=2, label='Warning threshold (15%)')
ax.legend(fontsize=10)

# Add value labels
for bar, val in zip(bars, gaps):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}%',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylim(0, 25)
plt.tight_layout()
plt.savefig(output_dir / 'fig5_overfitting_analysis.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"[OK] Saved: {output_dir / 'fig5_overfitting_analysis.png'}")

# =============================================================================
# DONE
# =============================================================================

print("\n" + "=" * 60)
print(f"All figures saved to: {output_dir.absolute()}")
print("=" * 60)
