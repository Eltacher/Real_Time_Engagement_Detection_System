import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
import numpy as np

# Set high DPI for publication quality
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300

# Data from experiments
data = [
    # 3-class models
    ["LightGBM", "No", "No", "No", "36.4 ± 3.0%", "62.2%", "+3.1%", "33.3%"],
    ["RandomForest", "No", "No", "No", "47.1 ± 2.9%", "34.2%", "+13.8%", "33.3%"],
    ["LightGBM", "No", "Yes", "No", "43.9 ± 3.2%", "34.0%", "+10.6%", "33.3%"],
    ["LightGBM", "No", "No", "Yes", "43.2 ± 3.4%", "56.8%", "+9.9%", "33.3%"],
    # Binary models
    ["LightGBM", "Yes", "No", "No", "65.0 ± 7.6%", "33.3%", "+15.0%", "50.0%"],
    ["LightGBM", "Yes", "Yes", "No", "69.2 ± 3.9%", "15.8%", "+19.2%", "50.0%"],
    ["RandomForest", "Yes", "No", "No", "70.6 ± 3.3%", "17.2%", "+20.6%", "50.0%"],
]

# Column headers
columns = ["Model", "Binary", "Regularized", "Feature\nEng", "Video Test Acc\n(mean ± std)",
           "Train-Test\nGap", "Above\nBaseline", "Random\nBaseline"]

# Create figure
fig, ax = plt.subplots(figsize=(16, 8))
ax.axis('tight')
ax.axis('off')

# Color coding for cells
cell_colors = []
for i, row in enumerate(data):
    row_colors = []
    for j, cell in enumerate(row):
        if j == 0:  # Model column
            row_colors.append('#E8F4F8')  # Light blue
        elif j in [1, 2, 3]:  # Binary, Regularized, Feature Eng
            row_colors.append('#F0F0F0')  # Light gray
        elif j == 4:  # Accuracy
            # Highlight best performers
            acc = float(cell.split('±')[0].strip().replace('%', ''))
            if acc >= 70:
                row_colors.append('#C8E6C9')  # Light green for best
            elif acc >= 60:
                row_colors.append('#FFF9C4')  # Light yellow for good
            else:
                row_colors.append('white')
        elif j == 5:  # Gap
            # Color by gap size
            gap = float(cell.replace('%', ''))
            if gap <= 20:
                row_colors.append('#C8E6C9')  # Green for small gap
            elif gap <= 35:
                row_colors.append('#FFF9C4')  # Yellow for medium gap
            else:
                row_colors.append('#FFCDD2')  # Red for large gap
        else:
            row_colors.append('white')
    cell_colors.append(row_colors)

# Create table
table = ax.table(cellText=data, colLabels=columns,
                cellLoc='center', loc='center',
                cellColours=cell_colors,
                colWidths=[0.13, 0.08, 0.11, 0.09, 0.17, 0.11, 0.10, 0.10])

# Style the table
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2.5)

# Header styling
for i, col in enumerate(columns):
    cell = table[(0, i)]
    cell.set_facecolor('#2C3E50')
    cell.set_text_props(weight='bold', color='white', fontsize=12)
    cell.set_height(0.12)

# Row styling - add separator between 3-class and binary
for i in range(len(data)):
    for j in range(len(columns)):
        cell = table[(i+1, j)]
        cell.set_height(0.08)

        # Bold the best model (last row)
        if i == len(data) - 1:
            cell.set_text_props(weight='bold')

        # Add thicker border after 3-class models
        if i == 3:  # After last 3-class model
            cell.set_linewidth(2.5)
            cell.set_edgecolor('#2C3E50')

# Add title
plt.title('Model Comparison: Video-Based Cross-Validation Results',
         fontsize=16, weight='bold', pad=20)

# Add subtitle
fig.text(0.5, 0.92, '(StratifiedGroupKFold by video_id, no data leakage)',
        ha='center', fontsize=11, style='italic', color='#555555')

# Add legend for sections
legend_elements = [
    mpatches.Patch(facecolor='white', edgecolor='black', label='3-Class Models (low/medium/high)'),
    mpatches.Patch(facecolor='white', edgecolor='#2C3E50', linewidth=2, label='Binary Models (disengaged/engaged)'),
]
ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 0.02),
         frameon=True, fontsize=10)

# Add footnote
fig.text(0.5, 0.02,
        'Note: Above Baseline = Test Accuracy - Random Baseline | Best model (bold): RandomForest Binary (70.6%)',
        ha='center', fontsize=9, style='italic', color='#666666')

# Adjust layout
plt.tight_layout(rect=[0, 0.04, 1, 0.95])

# Save high-resolution image
output_path = Path('reports/model_comparison_table.png')
output_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(output_path, bbox_inches='tight', dpi=300, facecolor='white')
print(f"[OK] Saved comparison table to: {output_path}")
print(f"  Image resolution: 300 DPI")
print(f"  Size: ~{output_path.stat().st_size // 1024} KB")
