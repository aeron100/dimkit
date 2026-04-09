"""
Scatter plot utilities for reduced embeddings.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np


def plot_embedding(
    X_reduced: np.ndarray,
    labels: Optional[Union[np.ndarray, List]] = None,
    title: str = "Embedding",
    ax: Optional[object] = None,
    figsize: tuple = (7, 5),
    cmap: str = "tab10",
    alpha: float = 0.7,
    s: float = 25,
    save_path: Optional[str] = None,
    **scatter_kwargs: Any,
) -> object:
    """Plot a 2D scatter of a reduced embedding.

    Parameters
    ----------
    X_reduced:
        Embedding array of shape ``(n_samples, 2)``. Only the first two
        columns are used; pass a 3-D array and it will be trimmed silently.
    labels:
        Optional per-sample class labels for colour-coding.
    title:
        Plot title.
    ax:
        Existing matplotlib ``Axes`` to draw on. If ``None``, a new figure
        is created.
    figsize:
        Figure size when a new figure is created.
    cmap:
        Matplotlib colormap for label colours.
    alpha:
        Point transparency.
    s:
        Marker size.
    save_path:
        If given, save the figure to this path before returning.
    **scatter_kwargs:
        Additional kwargs forwarded to ``ax.scatter``.

    Returns
    -------
    matplotlib ``Axes``.

    Raises
    ------
    ValueError
        If ``X_reduced`` has fewer than 2 columns.

    Examples
    --------
    >>> from dimkit.visualization import plot_embedding
    >>> import numpy as np
    >>> X = np.random.default_rng(0).random((100, 2))
    >>> ax = plot_embedding(X, labels=np.arange(100) % 3, title="Demo")
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import matplotlib.cm as cm  # noqa: PLC0415

    X_reduced = np.asarray(X_reduced)
    if X_reduced.ndim != 2 or X_reduced.shape[1] < 2:
        raise ValueError(
            f"X_reduced must have shape (n_samples, ≥2), got {X_reduced.shape}."
        )

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)

    if labels is not None:
        labels = np.asarray(labels)
        unique_labels = np.unique(labels)
        colormap = cm.get_cmap(cmap, len(unique_labels))
        for i, lbl in enumerate(unique_labels):
            mask = labels == lbl
            ax.scatter(
                X_reduced[mask, 0],
                X_reduced[mask, 1],
                label=str(lbl),
                color=colormap(i),
                alpha=alpha,
                s=s,
                **scatter_kwargs,
            )
        ax.legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    else:
        ax.scatter(
            X_reduced[:, 0],
            X_reduced[:, 1],
            alpha=alpha,
            s=s,
            **scatter_kwargs,
        )

    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)

    if save_path:
        ax.get_figure().savefig(save_path, bbox_inches="tight", dpi=150)

    return ax


def plot_embedding_3d(
    X_reduced: np.ndarray,
    labels: Optional[Union[np.ndarray, List]] = None,
    title: str = "3D Embedding",
    figsize: tuple = (8, 6),
    cmap: str = "tab10",
    alpha: float = 0.7,
    s: float = 20,
    save_path: Optional[str] = None,
) -> object:
    """Plot a 3D scatter of a reduced embedding.

    Parameters
    ----------
    X_reduced:
        Embedding array of shape ``(n_samples, 3)``.
    labels:
        Optional per-sample class labels.
    title:
        Plot title.
    figsize:
        Figure size.
    cmap:
        Matplotlib colormap.
    alpha:
        Point transparency.
    s:
        Marker size.
    save_path:
        If given, save the figure here.

    Returns
    -------
    matplotlib ``Axes3D``.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import matplotlib.cm as cm  # noqa: PLC0415
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401, PLC0415

    X_reduced = np.asarray(X_reduced)
    if X_reduced.ndim != 2 or X_reduced.shape[1] < 3:
        raise ValueError(
            f"X_reduced must have shape (n_samples, ≥3) for 3D plotting, "
            f"got {X_reduced.shape}."
        )

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    if labels is not None:
        labels = np.asarray(labels)
        unique_labels = np.unique(labels)
        colormap = cm.get_cmap(cmap, len(unique_labels))
        for i, lbl in enumerate(unique_labels):
            mask = labels == lbl
            ax.scatter(
                X_reduced[mask, 0],
                X_reduced[mask, 1],
                X_reduced[mask, 2],
                label=str(lbl),
                color=colormap(i),
                alpha=alpha,
                s=s,
            )
        ax.legend(title="Class")
    else:
        ax.scatter(
            X_reduced[:, 0],
            X_reduced[:, 1],
            X_reduced[:, 2],
            alpha=alpha,
            s=s,
        )

    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_zlabel("Component 3")
    ax.set_title(title)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return ax


def plot_comparison(
    results: "List[object]",  # List[ReducerResult]
    labels: Optional[Union[np.ndarray, List]] = None,
    figsize_per: tuple = (4, 3),
    cmap: str = "tab10",
    alpha: float = 0.7,
    s: float = 20,
    save_path: Optional[str] = None,
) -> object:
    """Plot side-by-side 2D embeddings for a list of ``ReducerResult`` objects.

    Parameters
    ----------
    results:
        List of :class:`~dimkit.compare.compare.ReducerResult` objects (from
        ``compare_reducers``). Results with ``embedding=None`` are skipped.
    labels:
        Optional per-sample class labels applied to all subplots.
    figsize_per:
        Width and height per subplot panel.
    cmap:
        Colormap for label colours.
    alpha:
        Point transparency.
    s:
        Marker size.
    save_path:
        If given, save the figure here.

    Returns
    -------
    matplotlib ``Figure``.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    valid = [r for r in results if r.embedding is not None]
    n = len(valid)
    if n == 0:
        raise ValueError("No successful reducer results to plot.")

    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per[0] * ncols, figsize_per[1] * nrows),
        squeeze=False,
    )

    for idx, result in enumerate(valid):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        t_score = (
            f"\nTrust={result.trustworthiness_score:.3f}"
            if result.trustworthiness_score is not None
            else ""
        )
        plot_embedding(
            result.embedding,
            labels=labels,
            title=f"{result.reducer_name}{t_score}",
            ax=ax,
            cmap=cmap,
            alpha=alpha,
            s=s,
        )

    # Hide unused subplots
    for idx in range(n, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle("Dimensionality Reduction Comparison", fontsize=13, y=1.01)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)

    return fig
