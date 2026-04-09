"""
Interactive Plotly visualizations for reduced embeddings.

Requires optional dependency: ``pip install dimkit[plot]``
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from dimkit.utils.validation import check_optional_dependency


def plot_embedding_plotly(
    X_reduced: np.ndarray,
    labels: Optional[Union[np.ndarray, List]] = None,
    hover_text: Optional[Union[np.ndarray, List[str]]] = None,
    title: str = "Embedding",
    color_scale: str = "Viridis",
    marker_size: int = 6,
    opacity: float = 0.8,
    width: int = 700,
    height: int = 500,
    save_html: Optional[str] = None,
) -> object:
    """Interactive 2D scatter plot of a reduced embedding using Plotly.

    Parameters
    ----------
    X_reduced:
        Embedding array of shape ``(n_samples, 2)``.
    labels:
        Per-sample class labels for colour-coding. Can be strings or ints.
    hover_text:
        Per-sample hover annotation text. Defaults to sample index.
    title:
        Plot title.
    color_scale:
        Plotly colour scale name (used when labels are continuous).
        Ignored when labels are categorical strings.
    marker_size:
        Marker size in pixels.
    opacity:
        Marker opacity (0–1).
    width:
        Figure width in pixels.
    height:
        Figure height in pixels.
    save_html:
        If given, save an interactive HTML file to this path.

    Returns
    -------
    ``plotly.graph_objects.Figure``

    Raises
    ------
    MissingDependencyError
        If ``plotly`` is not installed.
    ValueError
        If ``X_reduced`` has fewer than 2 columns.

    Examples
    --------
    >>> from dimkit.visualization import plot_embedding_plotly
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((100, 2))
    >>> fig = plot_embedding_plotly(X, title="Demo")
    >>> fig.show()
    """
    check_optional_dependency("plotly", "plot")
    import plotly.graph_objects as go  # noqa: PLC0415
    import plotly.express as px  # noqa: PLC0415

    X_reduced = np.asarray(X_reduced)
    if X_reduced.ndim != 2 or X_reduced.shape[1] < 2:
        raise ValueError(
            f"X_reduced must have shape (n_samples, ≥2), got {X_reduced.shape}."
        )

    n = X_reduced.shape[0]
    hover = list(hover_text) if hover_text is not None else [str(i) for i in range(n)]

    if labels is not None:
        labels = np.asarray(labels)
        label_list = [str(lb) for lb in labels]
    else:
        label_list = None

    fig = px.scatter(
        x=X_reduced[:, 0],
        y=X_reduced[:, 1],
        color=label_list,
        hover_name=hover,
        labels={"x": "Component 1", "y": "Component 2", "color": "Class"},
        title=title,
        opacity=opacity,
        color_continuous_scale=color_scale if label_list is None else None,
    )
    fig.update_traces(marker=dict(size=marker_size))
    fig.update_layout(width=width, height=height, template="plotly_white")

    if save_html:
        fig.write_html(save_html)

    return fig


def plot_embedding_3d_plotly(
    X_reduced: np.ndarray,
    labels: Optional[Union[np.ndarray, List]] = None,
    hover_text: Optional[Union[np.ndarray, List[str]]] = None,
    title: str = "3D Embedding",
    marker_size: int = 4,
    opacity: float = 0.8,
    width: int = 800,
    height: int = 600,
    save_html: Optional[str] = None,
) -> object:
    """Interactive 3D scatter plot using Plotly.

    Parameters
    ----------
    X_reduced:
        Embedding array of shape ``(n_samples, 3)``.
    labels:
        Per-sample class labels.
    hover_text:
        Per-sample hover annotation text.
    title:
        Plot title.
    marker_size:
        Marker size.
    opacity:
        Marker opacity.
    width:
        Figure width.
    height:
        Figure height.
    save_html:
        If given, save an interactive HTML file.

    Returns
    -------
    ``plotly.graph_objects.Figure``
    """
    check_optional_dependency("plotly", "plot")
    import plotly.express as px  # noqa: PLC0415

    X_reduced = np.asarray(X_reduced)
    if X_reduced.ndim != 2 or X_reduced.shape[1] < 3:
        raise ValueError(
            f"X_reduced must have shape (n_samples, ≥3) for 3D plotting, "
            f"got {X_reduced.shape}."
        )

    n = X_reduced.shape[0]
    hover = list(hover_text) if hover_text is not None else [str(i) for i in range(n)]
    label_list = [str(lb) for lb in labels] if labels is not None else None

    fig = px.scatter_3d(
        x=X_reduced[:, 0],
        y=X_reduced[:, 1],
        z=X_reduced[:, 2],
        color=label_list,
        hover_name=hover,
        labels={
            "x": "Component 1",
            "y": "Component 2",
            "z": "Component 3",
            "color": "Class",
        },
        title=title,
        opacity=opacity,
    )
    fig.update_traces(marker=dict(size=marker_size))
    fig.update_layout(width=width, height=height, template="plotly_white")

    if save_html:
        fig.write_html(save_html)

    return fig


def plot_comparison_plotly(
    results: "List[object]",  # List[ReducerResult]
    labels: Optional[Union[np.ndarray, List]] = None,
    cols: int = 3,
    marker_size: int = 5,
    opacity: float = 0.8,
    width: int = 1200,
    height: int = 400,
    save_html: Optional[str] = None,
) -> object:
    """Interactive side-by-side comparison of multiple embeddings using Plotly.

    Parameters
    ----------
    results:
        List of :class:`~dimkit.compare.compare.ReducerResult` objects.
        Results with ``embedding=None`` are skipped.
    labels:
        Per-sample class labels applied to all subplots.
    cols:
        Number of subplot columns.
    marker_size:
        Marker size.
    opacity:
        Marker opacity.
    width:
        Figure width.
    height:
        Height per subplot row in pixels.
    save_html:
        If given, save an interactive HTML file.

    Returns
    -------
    ``plotly.graph_objects.Figure``
    """
    check_optional_dependency("plotly", "plot")
    import plotly.graph_objects as go  # noqa: PLC0415
    from plotly.subplots import make_subplots  # noqa: PLC0415

    valid = [r for r in results if r.embedding is not None]
    if not valid:
        raise ValueError("No successful reducer results to plot.")

    n = len(valid)
    ncols = min(n, cols)
    nrows = (n + ncols - 1) // ncols

    subplot_titles = []
    for r in valid:
        t_str = (
            f" (Trust={r.trustworthiness_score:.3f})"
            if r.trustworthiness_score is not None
            else ""
        )
        subplot_titles.append(r.reducer_name + t_str)

    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        subplot_titles=subplot_titles,
    )

    label_arr = np.asarray(labels) if labels is not None else None
    unique_labels = np.unique(label_arr) if label_arr is not None else None
    color_map = _build_color_map(unique_labels)

    for idx, result in enumerate(valid):
        row = idx // ncols + 1
        col = idx % ncols + 1
        emb = result.embedding

        if label_arr is not None:
            for lbl in unique_labels:
                mask = label_arr == lbl
                fig.add_trace(
                    go.Scatter(
                        x=emb[mask, 0],
                        y=emb[mask, 1],
                        mode="markers",
                        marker=dict(
                            size=marker_size,
                            color=color_map[lbl],
                            opacity=opacity,
                        ),
                        name=str(lbl),
                        showlegend=(idx == 0),
                        legendgroup=str(lbl),
                    ),
                    row=row,
                    col=col,
                )
        else:
            fig.add_trace(
                go.Scatter(
                    x=emb[:, 0],
                    y=emb[:, 1],
                    mode="markers",
                    marker=dict(size=marker_size, opacity=opacity),
                    showlegend=False,
                ),
                row=row,
                col=col,
            )

    fig.update_layout(
        title_text="Dimensionality Reduction Comparison",
        width=width,
        height=height * nrows,
        template="plotly_white",
    )

    if save_html:
        fig.write_html(save_html)

    return fig


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_PLOTLY_COLORS = [
    "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
    "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52",
]


def _build_color_map(unique_labels: Optional[np.ndarray]) -> Dict[Any, str]:
    if unique_labels is None:
        return {}
    return {
        lbl: _PLOTLY_COLORS[i % len(_PLOTLY_COLORS)]
        for i, lbl in enumerate(unique_labels)
    }
