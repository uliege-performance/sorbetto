# Copyright (c) 2025-2026, Sebastien Pierard et al.
# SPDX-License-Identifier: Apache-2.0

import logging
import math
from collections.abc import Container

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import hsv_to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable


def _filter_properties(
    properties: dict | None, supported_properties: Container
) -> dict | None:
    assert isinstance(supported_properties, Container)

    if properties is None:
        return None

    assert isinstance(properties, dict)
    filtered_kwargs = {k: v for k, v in properties.items() if k in supported_properties}
    return filtered_kwargs


def supported_properties_fot_text() -> Container:
    # print("Determining the supported properties for text ...")
    # Properties supported by any matplotlib.text.Text object.
    return Text().properties().keys()


def filter_properties_for_text(
    properties: dict | None,
    _supported_properties: Container = supported_properties_fot_text(),
) -> dict | None:
    return _filter_properties(properties, _supported_properties)


def supported_properties_for_plot() -> Container:
    # print("Determining the supported properties for plot ...")
    # Properties supported by any matplotlib.lines.Line2D object.
    return Line2D([], []).properties().keys()


def filter_properties_for_plot(
    properties: dict | None,
    _supported_properties: Container = supported_properties_for_plot(),
) -> dict | None:
    return _filter_properties(properties, _supported_properties)


def supported_properties_for_arrow() -> Container:
    # print("Determining the supported properties for arrow ...")
    # Properties supported by any matplotlib.patches.Patch object.
    return Rectangle((0, 0), 1, 1).properties().keys()


def filter_properties_for_arrow(
    properties: dict | None,
    _supported_properties: Container = supported_properties_for_arrow(),
) -> dict | None:
    return _filter_properties(properties, _supported_properties)


def _setupROC(
    fig: Figure,
    ax: Axes,
    priorPos: float | None = None,
    show_no_skills: bool = True,
    show_priors: bool = True,
    show_unbiased: bool = True,
    show_opposite_unbiased: bool = True,
):
    assert isinstance(fig, Figure)
    assert isinstance(ax, Axes)
    if priorPos is not None:
        assert isinstance(priorPos, float)
        assert priorPos >= 0.0
        assert priorPos <= 1.0
        priorNeg = 1.0 - priorPos
        if priorNeg < 1e-8:
            message = "The prior of the negative class is {:g}".format(priorNeg)
            message += "ROC coordinates are unreliable with such a low value."
            logging.warning(message)
        if priorPos < 1e-8:
            message = "The prior of the positive class is {:g}".format(priorPos)
            message += "ROC coordinates are unreliable with such a low value."
            logging.warning(message)
    else:
        show_priors = False
        show_unbiased = False
        show_opposite_unbiased = False
        priorNeg = None

    assert isinstance(show_no_skills, bool)
    assert isinstance(show_priors, bool)
    assert isinstance(show_unbiased, bool)
    assert isinstance(show_opposite_unbiased, bool)

    if show_no_skills:
        ax.plot([0, 1], [0, 1], "--", c="palevioletred")
        ax.text(
            0.5,
            0.5,
            r"non-informative: $P(Y,\hat{Y}) = P(Y) P(\hat{Y})$",
            ha="center",
            va="baseline",
            rotation=45,
            c="palevioletred",
            rotation_mode="anchor",
        )

    if show_priors:
        ax.plot(
            [0, priorPos, priorPos], [priorPos, priorPos, 0], ":", c="palevioletred"
        )
        ax.plot(priorPos, priorPos, "o", c="palevioletred")

    if show_unbiased:
        if priorPos <= 0.5:
            ax.plot([0, priorPos / priorNeg], [1, 0], "--", c="palevioletred")
        else:
            ax.plot([0, 1], [1, 1 - priorNeg / priorPos], "--", c="palevioletred")
        x = 0.5 * priorPos
        y = 0.5 + 0.5 * priorPos
        a = math.atan2(-priorNeg, priorPos) * 180.0 / math.pi
        ax.text(
            x,
            y,
            "unbiased\n" r"$P(\{fp\}) = P(\{fn\})$",
            ha="center",
            va="top" if priorPos >= 0.5 else "baseline",
            rotation=a,
            c="palevioletred",
            rotation_mode="anchor",
        )

    if show_opposite_unbiased:
        if priorPos <= 0.5:
            ax.plot([1, 1 - priorPos / priorNeg], [0, 1], "--", c="palevioletred")
        else:
            ax.plot([1, 0], [0, priorNeg / priorPos], "--", c="palevioletred")
        x = 1.0 - 0.5 * priorPos
        y = 0.5 - 0.5 * priorPos
        a = math.atan2(-priorNeg, priorPos) * 180.0 / math.pi
        ax.text(
            x,
            y,
            "opposite unbiased\n" r"$P(\{tn\}) = P(\{tp\})$",
            ha="center",
            va="top" if priorPos < 0.5 else "baseline",
            rotation=a,
            c="palevioletred",
            rotation_mode="anchor",
        )

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_aspect("equal")
    if priorPos is None:
        ax.set_title("ROC space")
    else:
        ax.set_title(r"ROC space for $\pi_+={:g}$".format(priorPos))


def _drawValuesInROC(
    fig: Figure,
    ax: Axes,
    mat_values: np.ndarray,
    vmin: float,
    vmax: float,
    label: str,
    colormap: str,
    color_iso_value_lines: str,
    show_values_map: bool = True,
    show_iso_value_lines: bool = True,
    show_colorbar: bool = True,
) -> None:
    """
    Draws the values of a score in ROC.

    Args:
        fig (Figure): The Figure to use for drawing.
        ax (Axes): The Axes to use for drawing.
        mat_values (np.ndarray): The values, on a regular grid that includes the borders of
            ROC. The rows are for TPR, and the columns for FPR, both in increasing order. NaN
            is for the undefined values.
        vmin (float): The value for the first color. The color is the same below.
        vmax (float): The value for the last color. The color is the same above.
        label (str): The label of the colorbar.
        colormap (str): The name of the colormap.
        color_iso_value_lines (str): The color of the iso value lines.
        show_values_map (bool, optional): show values map. Defaults to True.
        show_iso_value_lines (bool, optional): show iso value lines. Defaults to True.
        show_colorbar (bool, optional): show the colorbar. Defaults to True.
    """
    assert isinstance(show_values_map, bool)
    assert isinstance(show_iso_value_lines, bool)
    assert isinstance(show_colorbar, bool)

    if np.all(np.isnan(mat_values)):
        return
    lowest, highest = np.nanmin(mat_values), np.nanmax(mat_values)

    if show_values_map:
        im = ax.imshow(
            np.clip(mat_values, vmin, vmax),  # there can be infinite values
            extent=(0, 1, 0, 1),
            origin="lower",
            interpolation="bilinear",
            cmap=plt.get_cmap(colormap),
            vmin=vmin,
            vmax=vmax,
        )

        if show_colorbar:
            tol = 1e-9 * (vmax - vmin)
            is_below, is_above = lowest < vmin - tol, highest > vmax + tol
            extend = {
                (False, False): "neither",
                (True, False): "min",
                (False, True): "max",
                (True, True): "both",
            }[bool(is_below), bool(is_above)]
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="5%", pad="5%")
            fig.colorbar(im, cax, label=label, extend=extend)

    if show_iso_value_lines:
        # We keep only the levels for which there is something to draw, because matplotlib
        # complains when there is nothing.
        levels = MaxNLocator(20).tick_values(vmin, vmax)
        levels = levels[(levels > max(vmin, lowest)) & (levels < min(vmax, highest))]
        if len(levels) > 0:
            vec_fpr = np.linspace(0, 1, num=mat_values.shape[1])
            vec_tpr = np.linspace(0, 1, num=mat_values.shape[0])
            cs = ax.contour(
                vec_fpr,
                vec_tpr,
                np.ma.masked_invalid(mat_values),
                levels=levels,
                colors=color_iso_value_lines,
                linestyles="solid",
                linewidths=0.8,
            )
            ax.clabel(cs, inline=True, fontsize=8)


# TODO rename for clarity
def get_colors(num_colors):
    x = np.linspace(0.0, 1.0, num_colors)
    a = np.floor(x * x * np.sqrt(num_colors))
    v = 1.0 - a / (np.max(a) + 1)
    h = x * x * (np.max(a) + 1)
    h = h - np.floor(h)
    hsv = np.ones([num_colors, 3])
    hsv[:, 0] = h
    hsv[:, 1] = v
    hsv[:, 2] = 1.0
    rgb = hsv_to_rgb(hsv)
    rgba = np.ones([num_colors, 4])
    rgba[:, 0:3] = rgb
    return rgba
