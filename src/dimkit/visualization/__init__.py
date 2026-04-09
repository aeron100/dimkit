"""Visualization subpackage."""

from dimkit.visualization.diagnostics import plot_cumulative_variance, plot_scree
from dimkit.visualization.scatter import (
    plot_comparison,
    plot_embedding,
    plot_embedding_3d,
)

# Optional interactive plots — available only when plotly is installed
try:
    from dimkit.visualization.interactive import (
        plot_comparison_plotly,
        plot_embedding_3d_plotly,
        plot_embedding_plotly,
    )

    _PLOTLY_AVAILABLE = True
except Exception:
    _PLOTLY_AVAILABLE = False

__all__ = [
    # matplotlib
    "plot_embedding",
    "plot_embedding_3d",
    "plot_comparison",
    "plot_scree",
    "plot_cumulative_variance",
    # plotly (optional)
    "plot_embedding_plotly",
    "plot_embedding_3d_plotly",
    "plot_comparison_plotly",
]
