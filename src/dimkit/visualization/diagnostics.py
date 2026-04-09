"""
Diagnostic plots for linear methods (scree plot, explained variance).
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def plot_scree(
    reducer: object,
    ax: Optional[object] = None,
    figsize: tuple = (7, 4),
    save_path: Optional[str] = None,
) -> object:
    """Plot the scree plot (explained variance per component).

    Works with any reducer that exposes ``explained_variance_ratio_``
    (i.e. PCA, TruncatedSVD).

    Parameters
    ----------
    reducer:
        A fitted :class:`~dimkit.reducers.pca.PCAReducer` or
        :class:`~dimkit.reducers.truncated_svd.TruncatedSVDReducer`.
    ax:
        Existing matplotlib ``Axes``. A new figure is created if ``None``.
    figsize:
        Figure size when a new figure is created.
    save_path:
        If given, save the figure here.

    Returns
    -------
    matplotlib ``Axes``.

    Raises
    ------
    AttributeError
        If the reducer does not have ``explained_variance_ratio_``.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    evr = getattr(reducer, "explained_variance_ratio_", None)
    if evr is None:
        raise AttributeError(
            f"{reducer.method_name} does not expose explained_variance_ratio_. "
            "Scree plots are only meaningful for PCA and TruncatedSVD."
        )

    evr = np.asarray(evr)
    components = np.arange(1, len(evr) + 1)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    ax.bar(components, evr * 100, color="steelblue", alpha=0.8, label="Individual")
    ax.plot(
        components,
        np.cumsum(evr) * 100,
        "o-",
        color="darkorange",
        label="Cumulative",
        linewidth=2,
    )
    ax.axhline(90, linestyle="--", color="gray", alpha=0.6, label="90% threshold")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_title(f"Scree Plot — {reducer.method_name}")
    ax.set_xticks(components)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    if save_path:
        ax.get_figure().savefig(save_path, bbox_inches="tight", dpi=150)

    return ax


def plot_cumulative_variance(
    reducer: object,
    ax: Optional[object] = None,
    figsize: tuple = (7, 4),
    threshold: float = 0.95,
    save_path: Optional[str] = None,
) -> object:
    """Plot cumulative explained variance and mark a target threshold.

    Parameters
    ----------
    reducer:
        A fitted reducer with ``explained_variance_ratio_``.
    ax:
        Existing matplotlib ``Axes``.
    figsize:
        Figure size when ``ax`` is ``None``.
    threshold:
        Draw a horizontal reference line at this cumulative variance level
        (default 0.95 = 95%).
    save_path:
        If given, save the figure here.

    Returns
    -------
    matplotlib ``Axes``.
    """
    import matplotlib.pyplot as plt  # noqa: PLC0415

    evr = getattr(reducer, "explained_variance_ratio_", None)
    if evr is None:
        raise AttributeError(
            f"{reducer.method_name} does not expose explained_variance_ratio_."
        )

    evr = np.asarray(evr)
    cum_var = np.cumsum(evr)
    components = np.arange(1, len(evr) + 1)

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    ax.plot(components, cum_var * 100, "o-", color="steelblue", linewidth=2)
    ax.axhline(
        threshold * 100,
        linestyle="--",
        color="darkorange",
        label=f"{threshold:.0%} threshold",
    )
    # Mark the first component that crosses the threshold
    crossing_idx = np.searchsorted(cum_var, threshold)
    if crossing_idx < len(components):
        ax.axvline(
            components[crossing_idx],
            linestyle=":",
            color="gray",
            alpha=0.7,
            label=f"{components[crossing_idx]} components needed",
        )

    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title(f"Cumulative Explained Variance — {reducer.method_name}")
    ax.set_xticks(components)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_ylim(0, 105)

    if save_path:
        ax.get_figure().savefig(save_path, bbox_inches="tight", dpi=150)

    return ax
