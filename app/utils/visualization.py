import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from typing import Dict

def render_category_probabilities_chart(probabilities: list):
    """
    Renders a clean horizontal bar chart of top category match probabilities.
    """
    # Sort and take top 5
    top_probs = probabilities[:5]
    categories = [x[0] for x in top_probs]
    values = [x[1] * 100 for x in top_probs]

    # Create figure with custom styling
    fig, ax = plt.subplots(figsize=(6, 3), dpi=150)
    sns.set_theme(style="whitegrid")
    
    # Custom color palette (cool modern blue/teal gradient)
    colors = sns.color_palette("GnBu_r", len(values))
    
    bars = ax.barh(categories, values, color=colors, height=0.6)
    
    # Remove borders
    sns.despine(left=True, bottom=True)
    
    # Custom formatting
    ax.invert_yaxis()  # top-down ranking
    ax.xaxis.grid(True, linestyle='--', alpha=0.6)
    ax.yaxis.grid(False)
    
    # Add values on the bars
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 1.5,
            bar.get_y() + bar.get_height()/2,
            f'{width:.1f}%',
            ha='left',
            va='center',
            fontsize=8,
            color='#2c3e50',
            weight='bold'
        )

    plt.title("Profile Category Matching Alignment", fontsize=10, weight='bold', color='#2c3e50', pad=12)
    plt.xlabel("Probability %", fontsize=8, color='#7f8c8d')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', transparent=True)
    plt.close(fig)
    return buf.getvalue()

def render_shap_explanation_chart(shap_values: Dict[str, float]):
    """
    Renders a vertical/horizontal bar chart of SHAP feature impact forces.
    Green indicates positive match impact, red indicates negative match impact.
    """
    features = list(shap_values.keys())
    values = list(shap_values.values())

    # Map colors based on direction of impact
    colors = ['#2ecc71' if v >= 0 else '#e74c3c' for v in values]

    fig, ax = plt.subplots(figsize=(7, 3), dpi=150)
    sns.set_theme(style="whitegrid")
    
    bars = ax.barh(features, values, color=colors, height=0.55)
    
    # Add vertical line at 0
    ax.axvline(0, color='#7f8c8d', linestyle='-', linewidth=1, alpha=0.7)
    
    sns.despine(left=True, bottom=True)
    ax.xaxis.grid(True, linestyle='--', alpha=0.6)
    ax.yaxis.grid(False)

    # Annotate values
    for bar in bars:
        width = bar.get_width()
        ha = 'left' if width >= 0 else 'right'
        offset = 0.02 if width >= 0 else -0.02
        ax.text(
            width + offset,
            bar.get_y() + bar.get_height()/2,
            f'{width:+.2f}',
            ha=ha,
            va='center',
            fontsize=8,
            weight='bold',
            color='#2c3e50'
        )

    plt.title("Feature Impact Drivers (SHAP Explanation)", fontsize=10, weight='bold', color='#2c3e50', pad=12)
    plt.xlabel("SHAP Impact Weight", fontsize=8, color='#7f8c8d')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', transparent=True)
    plt.close(fig)
    return buf.getvalue()
