"""Quick plots on native Matplotlib Axes or Plotly Figures.

Use configure() for notebook defaults or pass the same style keys to one plot.
Figure dimensions are in cm; font sizes, widths and marker diameters are in pt.
Backends are imported only when drawing. No function calls show() or saves files.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from operator import index

import numpy as np

__all__ = ["configure", "set_backend", "reset", "lines", "matrix", "pathways"]


@dataclass(frozen=True)
class _Style:
    """Shared settings in physical units. None font sizes inherit font_size."""

    backend: str = "matplotlib"
    figsize: tuple = (12, 8)
    font_size: float = 10
    title_size: float | None = None
    label_size: float | None = None
    tick_size: float | None = None
    legend_size: float | None = None
    line_width: float = 1.5
    marker_size: float = 4
    marker: str | None = None
    colors: object = (
        "#0072b2",
        "#d55e00",
        "#009e73",
        "#cc79a7",
        "#e69f00",
        "#56b4e9",
        "#000000",
    )
    cmap: str = "viridis"

    def __post_init__(self):
        """Validate before replacing existing settings."""
        if self.backend not in ("matplotlib", "plotly"):
            raise ValueError("Choose matplotlib or plotly")
        if len(self.figsize) != 2 or not all(
            np.isfinite(v) and v > 0 for v in self.figsize
        ):
            raise ValueError("figsize must contain positive width and height in cm")
        for size in (
            self.font_size,
            self.title_size,
            self.label_size,
            self.tick_size,
            self.legend_size,
            self.marker_size,
            self.line_width,
        ):
            if size is not None and not (np.isfinite(size) and size > 0):
                raise ValueError("Sizes must be positive and finite")
        if isinstance(self.colors, str) or not len(self.colors):
            raise ValueError("colors must be a nonempty sequence or mapping")

    def color(self, key, position):
        """Integer state keys retain their color when the selected states change."""
        if isinstance(self.colors, Mapping):
            if key in self.colors:
                return self.colors[key]
            palette = _Style.colors
        else:
            palette = self.colors
        i = key if isinstance(key, (int, np.integer)) else position
        return palette[i % len(palette)]


_settings = _Style()
_PX_PER_PT = 96 / 72
_MARKERS = {
    "circle": "o",
    "square": "s",
    "diamond": "D",
    "triangle-up": "^",
    "cross": "+",
    "x": "x",
}


def configure(**settings):
    """Set default styles for subsequent SpinForge plots.

    Parameters
    ----------
    **settings : keyword arguments
        Set one or more plotting options listed below. A keyword passed
        directly to a plot overrides its default.

    Returns
    -------
    None

    Other Parameters
    ----------------
    backend : {'matplotlib', 'plotly'}
        Draw on Matplotlib axes by default or create interactive Plotly figures.
    figsize : pair of float
        Width and height in cm for new figures. Default is (12, 8).
    font_size : float
        Base font size in points. Default is 10.
    title_size, label_size, tick_size, legend_size : float, optional
        Override individual font sizes in points.
    line_width : float
        Stroke width in points. Default is 1.5.
    marker : str, optional
        Marker shape, e.g. 'circle' or 'square'. Omit for lines alone.
    marker_size : float
        Marker diameter in points. Default is 4.
    colors : sequence or mapping
        Color cycle or mapping from curve keys to colors.
    cmap : str
        Color map for matrix plots. Default is 'viridis'.
    """
    global _settings
    _settings = replace(_settings, **settings)


def set_backend(backend):
    """Select the plotting backend for subsequent figures.

    Parameters
    ----------
    backend : {'matplotlib', 'plotly'}
        Choose static Matplotlib axes or interactive Plotly figures.

    Returns
    -------
    None
    """
    configure(backend=backend)


def reset():
    """Restore the default plotting styles and Matplotlib backend.

    Returns
    -------
    None
    """
    global _settings
    _settings = _Style()


def _canvas(ax, fig, xlabel, ylabel, title, options):
    """Prepare a destination and resolve per-call style without resizing existing figures."""
    if ax is not None and fig is not None:
        raise ValueError("Pass ax or fig, not both")
    target = "matplotlib" if ax is not None else "plotly" if fig is not None else None
    if target is not None and options.setdefault("backend", target) != target:
        raise ValueError("Destination and backend disagree")
    s = replace(_settings, **options)
    label = s.label_size or s.font_size
    tick = s.tick_size or s.font_size
    heading = s.title_size or s.font_size
    if s.backend == "matplotlib":
        from matplotlib import pyplot as plt

        if ax is None:
            _, ax = plt.subplots(
                figsize=np.array(s.figsize) / 2.54, layout="constrained"
            )
        if xlabel is not None:
            ax.set_xlabel(xlabel, fontsize=label)
        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize=label)
        if title is not None:
            ax.set_title(title, fontsize=heading)
        ax.tick_params(labelsize=tick)
        return ax, s

    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Install SpinForge[plotly] to use the Plotly backend"
        ) from exc
    if fig is None:
        fig = go.Figure()
        w, h = np.array(s.figsize) * 96 / 2.54
        fig.update_layout(width=round(w), height=round(h), template="plotly_white")
    fig.update_layout(
        font_size=s.font_size * _PX_PER_PT,
        legend_font_size=(s.legend_size or s.font_size) * _PX_PER_PT,
    )
    if title is not None:
        fig.update_layout(title_text=title, title_font_size=heading * _PX_PER_PT)
    for update, name in ((fig.update_xaxes, xlabel), (fig.update_yaxes, ylabel)):
        update(tickfont_size=tick * _PX_PER_PT, title_font_size=label * _PX_PER_PT)
        if name is not None:
            update(title_text=name)
    return fig, s


def _states(states, count):
    """Return a validated ordered selection of eigenstates."""
    ids = (
        list(range(count))
        if states is None
        else [index(i) for i in np.atleast_1d(states)]
    )
    if not ids or any(i < 0 or i >= count for i in ids):
        raise ValueError("Select at least one valid state index")
    return ids


def lines(
    x,
    y,
    *,
    labels=None,
    keys=None,
    color=None,
    xlabel=None,
    ylabel=None,
    title=None,
    ax=None,
    fig=None,
    **style,
):
    """Plot one or more curves against a common or individual coordinate.

    Parameters
    ----------
    x : array_like
        Common coordinate [point] or coordinates [point, curve] matching y.
    y : array_like
        Real measurements [point] or [point, curve].
    labels : str or sequence of str, optional
        Legend label for each curve.
    keys : sequence, optional
        Stable color identifiers for the curves. Defaults to their labels.
    color : str, optional
        Single color for all curves.
    xlabel : str, optional
        Horizontal axis label, including units where applicable.
    ylabel : str, optional
        Vertical axis label, including units where applicable.
    title : str, optional
        Title above the axes.
    ax : matplotlib.axes.Axes, optional
        Draw on existing Matplotlib axes. Supply either ax or fig.
    fig : plotly.graph_objects.Figure, optional
        Add traces to an existing Plotly figure.
    **style : keyword arguments
        Override the settings in ``plotting.configure`` for this figure
        only.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure
        Plot with the requested data. Call the backend’s display or export
        method to show or save it.
    """
    x, y = np.asarray(x), np.asarray(y)
    if y.ndim == 1:
        y = y[:, None]
    if y.ndim != 2 or x.shape not in ((len(y),), y.shape) or np.iscomplexobj(y):
        raise ValueError("Expected real y[point,curve] matching x[point]")
    count = y.shape[1]
    labels = (
        [labels]
        if isinstance(labels, str)
        else list(labels) if labels is not None else [None] * count
    )
    keys = labels if keys is None else list(keys)
    if len(labels) != count or len(keys) != count:
        raise ValueError("Supply one label and key per curve")
    canvas, s = _canvas(ax, fig, xlabel, ylabel, title, style)
    for j, (label, key) in enumerate(zip(labels, keys)):
        coordinate = x if x.ndim == 1 else x[:, j]
        ink = s.color(key, j) if color is None else color
        if s.backend == "matplotlib":
            canvas.plot(
                coordinate,
                y[:, j],
                label=label,
                color=ink,
                linewidth=s.line_width,
                marker=_MARKERS.get(s.marker, s.marker),
                markersize=s.marker_size,
            )
        else:
            canvas.add_scatter(
                x=coordinate,
                y=y[:, j],
                name=label,
                showlegend=label is not None,
                mode="lines+markers" if s.marker else "lines",
                marker=dict(
                    symbol=s.marker or "circle", size=s.marker_size * _PX_PER_PT
                ),
                line=dict(color=ink, width=s.line_width * _PX_PER_PT),
                hovertemplate=f"{xlabel or 'x'}: %{{x}}<br>{ylabel or 'y'}: %{{y}}<extra>{label or ''}</extra>",
            )
    if s.backend == "matplotlib" and any(v is not None for v in labels):
        canvas.legend(fontsize=s.legend_size or s.font_size)
    return canvas


def matrix(
    values,
    *,
    x=None,
    y=None,
    xlabel=None,
    ylabel=None,
    colorbar_label="",
    vmin=None,
    vmax=None,
    title=None,
    ax=None,
    fig=None,
    **style,
):
    """Map a real matrix to color at the specified coordinate centres.

    Parameters
    ----------
    values : array_like
        Real data [row, column].
    x : array_like, optional
        One coordinate or label per column. Defaults to column indices.
    y : array_like, optional
        One coordinate or label per row. Defaults to row indices.
    xlabel : str, optional
        Horizontal axis label, including units where applicable.
    ylabel : str, optional
        Vertical axis label, including units where applicable.
    colorbar_label : str, optional
        Quantity and unit for the color scale.
    vmin : float, optional
        Lower limit of the color scale.
    vmax : float, optional
        Upper limit of the color scale.
    title : str, optional
        Title above the axes.
    ax : matplotlib.axes.Axes, optional
        Draw on existing Matplotlib axes. Supply either ax or fig.
    fig : plotly.graph_objects.Figure, optional
        Add traces to an existing Plotly figure.
    **style : keyword arguments
        Override the settings in ``plotting.configure`` for this figure
        only.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure
        Plot with the requested data. Call the backend’s display or export
        method to show or save it.
    """
    z = np.asarray(values)
    if z.ndim != 2 or not z.size or np.iscomplexobj(z):
        raise ValueError("Expected a nonempty real 2D matrix")
    coords, ticks = [], []
    for axis, size in ((x, z.shape[1]), (y, z.shape[0])):
        axis = np.arange(size) if axis is None else np.asarray(axis)
        if axis.shape != (size,):
            raise ValueError("Coordinate count must match matrix shape")
        categorical = axis.dtype.kind in "USO"
        if not categorical and (
            not np.isfinite(axis).all()
            or not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0))
        ):
            raise ValueError(
                "Numeric cell centers must be finite and strictly monotonic"
            )
        coords.append(np.arange(size) if categorical else axis)
        ticks.append(axis if categorical else None)
    canvas, s = _canvas(ax, fig, xlabel, ylabel, title, style)
    if s.backend == "matplotlib":
        # Infer cell boundaries from physical centers, including one-state selections.
        edges = []
        for centers in coords:
            if len(centers) == 1:
                edges.append(centers[0] + np.array([-0.5, 0.5]))
            else:
                half = np.diff(centers.astype(float)) / 2
                edges.append(
                    np.r_[
                        centers[0] - half[0],
                        centers[:-1] + half,
                        centers[-1] + half[-1],
                    ]
                )
        mesh = canvas.pcolormesh(
            *edges, z, shading="flat", cmap=s.cmap, vmin=vmin, vmax=vmax
        )
        bar = canvas.figure.colorbar(mesh, ax=canvas)
        bar.set_label(colorbar_label, fontsize=s.label_size or s.font_size)
        bar.ax.tick_params(labelsize=s.tick_size or s.font_size)
        for setter, pos, names in zip(
            (canvas.set_xticks, canvas.set_yticks), coords, ticks
        ):
            if names is not None:
                setter(pos, labels=names)
    else:
        canvas.add_heatmap(
            x=x if x is not None else coords[0],
            y=y if y is not None else coords[1],
            z=z,
            colorscale=s.cmap,
            zmin=vmin,
            zmax=vmax,
            colorbar=dict(
                title=dict(
                    text=colorbar_label,
                    font_size=(s.label_size or s.font_size) * _PX_PER_PT,
                ),
                tickfont_size=(s.tick_size or s.font_size) * _PX_PER_PT,
            ),
            hovertemplate=f"{xlabel or 'Column'}: %{{x}}<br>{ylabel or 'Row'}: %{{y}}<br>{colorbar_label or 'Value'}: %{{z}}<extra></extra>",
        )
        for update, names in zip((canvas.update_xaxes, canvas.update_yaxes), ticks):
            if names is not None:
                update(type="category", categoryorder="array", categoryarray=names)
    return canvas


def pathways(
    magnetization,
    energies,
    paths=(),
    *,
    xlabel="Magnetization",
    ylabel="Energy",
    title=None,
    ax=None,
    fig=None,
    **style,
):
    """Draw directed transition paths on an energy diagram.

    Parameters
    ----------
    magnetization : array_like
        One horizontal coordinate per state, e.g. the moment along z in μB.
    energies : array_like
        Eigenenergies in the same state order and a common unit.
    paths : iterable of Path, optional
        Sequences from dynamics.paths. Omit to display only the states.
    xlabel : str, optional
        Horizontal axis label, including units where applicable.
    ylabel : str, optional
        Vertical axis label, including units where applicable.
    title : str, optional
        Title above the axes.
    ax : matplotlib.axes.Axes, optional
        Draw on existing Matplotlib axes. Supply either ax or fig.
    fig : plotly.graph_objects.Figure, optional
        Add traces to an existing Plotly figure.
    **style : keyword arguments
        Override the settings in ``plotting.configure`` for this figure
        only.

    Returns
    -------
    matplotlib.axes.Axes or plotly.graph_objects.Figure
        Plot with the requested data. Call the backend’s display or export
        method to show or save it.

    Notes
    -----
    Each arrow width scales with the probability of the entire path relative
    to the most probable displayed path.
    """
    m, e = np.asarray(magnetization), np.asarray(energies)
    if m.ndim != 1 or e.shape != m.shape or not len(e):
        raise ValueError("Supply one magnetization and energy per state")
    paths = list(paths)
    canvas, s = _canvas(ax, fig, xlabel, ylabel, title, style)
    if s.backend == "matplotlib":
        canvas.scatter(m, e, s=s.marker_size**2, color="black", zorder=3)
        for i in range(len(e)):
            canvas.annotate(
                str(i),
                (m[i], e[i]),
                xytext=(3, 3),
                textcoords="offset points",
                fontsize=s.tick_size or s.font_size,
            )
    else:
        canvas.add_scatter(
            x=m,
            y=e,
            mode="markers",
            marker=dict(color="black", size=s.marker_size * _PX_PER_PT),
            customdata=np.arange(len(e)),
            showlegend=False,
            hovertemplate=f"State %{{customdata}}<br>{xlabel}: %{{x}}<br>{ylabel}: %{{y}}<extra></extra>",
        )
    peak = max((path.probability for path in paths), default=1)
    for rank, path in enumerate(paths):
        ids = _states(path.states, len(e))
        ink = s.color(rank, rank)
        width = s.line_width * path.probability / peak
        label = " → ".join(map(str, ids)) + f" ({path.probability:.2%})"
        if s.backend == "matplotlib":
            canvas.plot([], [], color=ink, linewidth=width, label=label)
        else:
            canvas.add_scatter(
                x=m[ids],
                y=e[ids],
                mode="lines",
                name=label,
                line=dict(color=ink, width=width * _PX_PER_PT),
            )
        for i, f in zip(ids, ids[1:]):
            if s.backend == "matplotlib":
                canvas.annotate(
                    "",
                    xy=(m[f], e[f]),
                    xytext=(m[i], e[i]),
                    arrowprops=dict(arrowstyle="-|>", color=ink, lw=width),
                )
            else:
                canvas.add_annotation(
                    x=m[f],
                    y=e[f],
                    ax=m[i],
                    ay=e[i],
                    xref="x",
                    yref="y",
                    axref="x",
                    ayref="y",
                    text="",
                    showarrow=True,
                    arrowhead=3,
                    arrowwidth=max(0.1, width * _PX_PER_PT),
                    arrowcolor=ink,
                )
    if paths and s.backend == "matplotlib":
        canvas.legend(fontsize=s.legend_size or s.font_size)
    return canvas
