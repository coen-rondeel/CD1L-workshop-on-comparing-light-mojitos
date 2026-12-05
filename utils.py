"""Helpers of the CD1L workshop notebooks: reading, plots and row selectors.

The notebook imports this module, so it must stay next to the notebook. Every
function takes what it reads as arguments, and the module holds no state.
"""

import math
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import ipywidgets as widgets
import jax.numpy as jnp
import matplotlib.pyplot as plt
import mixed_signals as ms
import numpy as np
import polars as pl
from IPython.display import Markdown
from matplotlib.figure import Figure
from matplotlib.text import Text
from mixed_signals.core.samples import SampleSet, unwrap_about, weighted_covariance
from mixed_signals.core.space import Parameter, ParamSpace
from mixed_signals.core.topology import Topology
from mixed_signals.gw.lisa import LisaSources, SkyFrame
from mixed_signals.gw.lisa.conventions import rename_to_frame
from mixed_signals.prng import derive_key
from mixed_signals.report.corner import OVERVIEW_LIMIT, corner_plot, overview_factor
from mixed_signals.report.figures import null_histograms
from mixed_signals.report.tables import with_effects
from tqdm.auto import tqdm

# --------------------------------------------------------------------------------------
# Reading the submissions
# --------------------------------------------------------------------------------------

# Columns that hold the posterior file of a source; the first is the level-2 name.
POSTERIOR_PATH_COLUMNS = ("posterior_file", "posterior_id")
# Log fields of a posterior table; they belong to every source type.
LOG_FIELDS = ("loglikelihood", "logprior")


@dataclass(frozen=True)
class Submission:
    """The detection table and the posterior draws of one submission.

    Attributes:
        name: The name of the submission, which is the name of its folder.
        index_path: The path of the index file.
        detections: The detection table, with text columns decoded.
        posteriors: The structured array of draws of every source, by source id.
    """

    name: str
    index_path: Path
    detections: pl.DataFrame
    posteriors: dict[str, np.ndarray]


def decode_text(value: Any) -> str:
    """Return bytes and strings alike as text.

    Args:
        value: A bytes object, a string or anything that `str` accepts.

    Returns:
        The text of the value, with bytes decoded as UTF-8.
    """
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def find_index_file(folder: Path) -> Path:
    """Return the one top-level HDF5 file of a folder that holds `sources/detection`.

    Args:
        folder: The folder of one submission.

    Returns:
        The path of the index file.

    Raises:
        FileNotFoundError: If the folder holds no index file or more than one.
    """
    candidates = []
    for path in sorted(folder.glob("*.h5")):
        with h5py.File(path, "r") as file:
            if "sources/detection" in file:
                candidates.append(path)
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"submission {folder.name!r}: expected one index file with"
            f" 'sources/detection' in {folder}, found {len(candidates)}"
        )
    return candidates[0]


def read_detection_table(index_path: Path) -> pl.DataFrame:
    """Return the detection table with bytes and variable-length strings as text.

    Args:
        index_path: The path of the index file.

    Returns:
        One row per source, with the columns of the dataset `sources/detection`.
    """
    with h5py.File(index_path, "r") as file:
        detections = file["sources/detection"][()]
    columns = {}
    for column in detections.dtype.names:
        values = detections[column]
        # Fixed-length bytes have dtype kind S and variable-length strings kind O.
        if values.dtype.kind in "SO":
            columns[column] = [decode_text(value) for value in values.tolist()]
        else:
            columns[column] = values.tolist()
    return pl.DataFrame(columns)


def read_submission(folder: Path) -> Submission:
    """Read the detection table and the posteriors of the sources it lists.

    The detection column `posterior_file` holds the path of each posterior file,
    relative to the index file. Some submissions name that column `posterior_id`,
    which is read when `posterior_file` is absent.

    Args:
        folder: The folder of one submission.

    Returns:
        The submission, with the posteriors in the order of the detection table.

    Raises:
        FileNotFoundError: If the folder has no index file, or a posterior file
            that the table names does not exist.
        KeyError: If the detection table has neither column of the posterior
            files, or a posterior file has no dataset for a listed source.
    """
    index_path = find_index_file(folder)
    detections = read_detection_table(index_path)
    column = next(
        (name for name in POSTERIOR_PATH_COLUMNS if name in detections.columns), None
    )
    if column is None:
        wanted = " or ".join(repr(name) for name in POSTERIOR_PATH_COLUMNS)
        raise KeyError(
            f"submission {folder.name!r}: the detection table needs the column"
            f" {wanted}, and has {detections.columns}"
        )
    # The posterior files are named relative to the index file.
    paths = {
        source: index_path.parent / posterior_file
        for source, posterior_file in zip(
            detections["source_id"], detections[column], strict=True
        )
    }
    posteriors = {}
    # Open each posterior file once, even when it holds several sources.
    for path in sorted(set(paths.values())):
        if not path.is_file():
            raise FileNotFoundError(
                f"submission {folder.name!r}: posterior file {path} does not exist"
            )
        with h5py.File(path, "r") as file:
            for source, source_path in paths.items():
                if source_path != path:
                    continue
                if source not in file:
                    raise KeyError(
                        f"submission {folder.name!r}: no dataset {source!r} in {path}"
                    )
                posteriors[source] = file[source][()]
    return Submission(
        folder.name,
        index_path,
        detections,
        {source: posteriors[source] for source in paths},
    )


def split_extra_fields(
    holder_class: type[LisaSources], posteriors: Mapping[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Remove the fields that are not parameters of a source type from the tables.

    The holders of `mixed_signals.gw.lisa` refuse unknown fields, and refuse a
    non-numeric field before their `ignore` list applies. A field belongs to the
    source type when it is a log field, the name of a parameter in either sky
    frame, or an alias of the type. A field of the other sky frame stays, so that
    the holder itself raises its `ConventionError` about the frame.

    Args:
        holder_class: The holder class of the source type, such as
            `StellarOriginBinaryBlackHoles`.
        posteriors: The structured array of draws of every source, by source id.

    Returns:
        The posteriors without their extra fields, with the same source ids in
        the same order, and the sorted names of the extra fields over all
        sources, each once. A table with extra fields becomes a packed copy that
        keeps the order, dtype and values of its other fields; a table without
        them is returned as it is. The input arrays are never modified.
    """
    type_fields = {*LOG_FIELDS, *holder_class.alias_table}
    for spec in holder_class.parameter_specs:
        type_fields.update(rename_to_frame(spec.name, frame) for frame in SkyFrame)
    reduced = {}
    extra_names: set[str] = set()
    for source, table in posteriors.items():
        names = table.dtype.names or ()
        extra = {name for name in names if name not in type_fields}
        extra_names |= extra
        if not extra:
            reduced[source] = table
            continue
        # Copy field by field: a list of names would keep the padding of the full
        # table, and an empty list would select no rows.
        kept = [name for name in names if name not in extra]
        packed = np.empty(
            table.shape, dtype=[(name, table.dtype[name]) for name in kept]
        )
        for name in kept:
            packed[name] = table[name]
        reduced[source] = packed
    return reduced, sorted(extra_names)


# --------------------------------------------------------------------------------------
# Small helpers shared by the plots
# --------------------------------------------------------------------------------------


def axis_label(parameter: Parameter) -> str:
    """Return the mathtext label of a parameter with its unit.

    Args:
        parameter: A parameter of a space.

    Returns:
        The label, in dollar signs unless it equals the name, and the unit in
        square brackets when there is one.
    """
    label = (
        parameter.label if parameter.label == parameter.name else f"${parameter.label}$"
    )
    return label if parameter.unit is None else f"{label} [{parameter.unit}]"


def find_root(parent: dict, node: tuple) -> tuple:
    """Return the representative of a node of a union-find forest.

    Args:
        parent: The parent of every node. The function shortens the paths in it.
        node: A node of the forest.

    Returns:
        The root of the tree that holds the node.
    """
    while parent[node] != node:
        # Path compression: link the node to its grandparent while walking up.
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def show_in(output: widgets.Output, *items: Any) -> None:
    """Replace the content of an output widget by display objects.

    Args:
        output: The output widget to fill.
        *items: Figures, tables or other objects that IPython can display. A
            figure is closed after it is shown.
    """
    # Appending to the widget keeps large images out of the cell's captured output.
    output.outputs = ()
    for item in items:
        output.append_display_data(item)
        if isinstance(item, Figure):
            plt.close(item)


def positive_draws(sample_set: SampleSet, source: int) -> SampleSet:
    """Return one source with its positive-weight draws only.

    Args:
        sample_set: A set of several sources, shaped (B, 1, N, D).
        source: The position of the source in the set.

    Returns:
        The draws of that source with a log weight above minus infinity, shaped
        (1, 1, N', D).
    """
    one_source = sample_set.select(problems=[source])
    positive = np.flatnonzero(np.asarray(one_source.log_weights[0, 0]) > -np.inf)
    return one_source.take_samples(positive)


def with_log_likelihood(
    sample_set: SampleSet, space: ParamSpace, label: str, subtract_maximum: bool
) -> tuple[SampleSet, ParamSpace]:
    """Return the set and the space with the log-likelihood as one more parameter.

    Args:
        sample_set: One source, shaped (1, 1, N, D), with a log-likelihood.
        space: The space of the set.
        label: The mathtext label of the new axis, without dollar signs.
        subtract_maximum: Whether to subtract the largest log-likelihood of the
            posterior, so that its best draw sits at 0.

    Returns:
        The set with D + 1 columns and the space with the parameter `log_like`.
    """
    if sample_set.log_like is None:
        raise ValueError("the posterior holds no log-likelihood")
    log_like = sample_set.log_like[0, 0]
    shown = log_like - jnp.max(log_like) if subtract_maximum else log_like
    samples = jnp.concatenate([sample_set.samples, shown[None, None, :, None]], axis=-1)
    parameter = Parameter(name="log_like", label=label)
    return (
        SampleSet(samples, log_weights=sample_set.log_weights),
        ParamSpace(parameters=(*space.parameters, parameter), spheres=space.spheres),
    )


# --------------------------------------------------------------------------------------
# Section 2: corner plot and traces of a source group
# --------------------------------------------------------------------------------------


def group_injection(
    group: Mapping[str, Any],
    injection_values: Mapping[str, Mapping[str, float]],
    source_table: pl.DataFrame,
    match_parameter: str,
    match_tolerance: float,
) -> tuple[str, Mapping[str, float]] | None:
    """Return the injected values nearest to a group, or None when none lies close.

    Args:
        group: A group with the keys `members` (pairs of submission and source
            index) and `median` (the median of the matching parameter).
        injection_values: The injected values in the analysis parameters, by
            injection ID.
        source_table: The medians and widths per source, with the columns
            `submission`, `index` and `std`.
        match_parameter: The name of the parameter that matches the sources.
        match_tolerance: The largest offset, in widths of the widest member.

    Returns:
        The injection ID and its values, or None when the catalogue is absent or
        the nearest injection lies beyond the tolerance.
    """
    if not injection_values:
        return None
    widest = max(
        source_table.filter(
            (pl.col("submission") == submission) & (pl.col("index") == index)
        )["std"][0]
        for submission, index in group["members"]
    )
    nearest = min(
        injection_values,
        key=lambda key: abs(injection_values[key][match_parameter] - group["median"]),
    )
    offset = abs(injection_values[nearest][match_parameter] - group["median"]) / widest
    return (nearest, injection_values[nearest]) if offset <= match_tolerance else None


def mark_injection(
    figure: Figure, space: ParamSpace, values: Mapping[str, float]
) -> None:
    """Draw the injected value of every parameter as thin lines on the corner panels.

    Args:
        figure: A corner plot of the space.
        space: The space of the corner plot, whose first parameters are its axes.
        values: The injected value of each parameter, by name. A parameter without
            a value gets no line.
    """
    for axis in figure.axes:
        grid = axis.get_subplotspec()
        if grid is None:
            continue
        row, column = grid.rowspan.start, grid.colspan.start
        # Panels beyond the parameters, such as a legend, carry no injection.
        if row >= len(space) or column >= len(space):
            continue
        name_x, name_y = space.names[column], space.names[row]
        if name_x in values:
            axis.axvline(values[name_x], color="black", linewidth=0.8, linestyle=":")
        if row != column and name_y in values:
            axis.axhline(values[name_y], color="black", linewidth=0.8, linestyle=":")


def draw_traces(
    parameter_traces: Mapping[str, np.ndarray],
    space: ParamSpace,
    colours: Mapping[str, str],
    columns: int = 3,
) -> Figure:
    """Draw the trace of every parameter, one line per submission on shared axes.

    Args:
        parameter_traces: The draws of each submission in file order, shaped (N, D).
        space: The space whose parameters are the columns of the draws.
        colours: The colour of every submission.
        columns: The number of panel columns.

    Returns:
        The figure with one panel per parameter.
    """
    names = space.names
    rows = math.ceil(len(names) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(4.4 * columns, 2.2 * rows), sharex=True, squeeze=False
    )
    for position, name in enumerate(names):
        axis = axes[position // columns, position % columns]
        for submission, samples in parameter_traces.items():
            axis.plot(
                samples[:, position],
                color=colours[submission],
                linewidth=0.4,
                label=submission,
            )
        axis.set_ylabel(axis_label(space[name]))
    # Hide the panels that no parameter fills.
    for position in range(len(names), rows * columns):
        axes[position // columns, position % columns].set_visible(False)
    for axis in axes[-1]:
        axis.set_xlabel("draw index")
    axes[0, 0].legend(loc="upper right", fontsize="small")
    figure.tight_layout()
    return figure


def plot_traces(
    output: widgets.Output,
    group_name: str,
    *,
    groups: Mapping[str, Mapping[str, Any]],
    analysis_sets: Mapping[str, SampleSet],
    analysis_space: ParamSpace,
    colours: Mapping[str, str],
) -> None:
    """Show the parameter traces and the log-likelihood traces of a source group.

    Args:
        output: The output widget to fill.
        group_name: The name of the group to draw.
        groups: The groups, each with the key `members`.
        analysis_sets: The analysis posteriors of every submission.
        analysis_space: The analysis space of the posteriors.
        colours: The colour of every submission.
    """
    parameter_traces, log_like_traces = {}, {}
    # Positive-weight draws in file order, so that a trace shows drifts and stuck draws.
    for submission, index in groups[group_name]["members"]:
        draws = positive_draws(analysis_sets[submission], index)
        if draws.log_like is None:
            raise ValueError(f"{submission!r} holds no log-likelihood")
        parameter_traces[submission] = np.asarray(draws.samples[0, 0])
        log_like_traces[submission] = np.asarray(draws.log_like[0, 0])
    parameter_figure = draw_traces(parameter_traces, analysis_space, colours)
    # Each log-likelihood has its own y axis, because the absolute values differ.
    log_like_figure, log_like_axes = plt.subplots(
        1,
        len(log_like_traces),
        figsize=(4.4 * len(log_like_traces), 2.4),
        squeeze=False,
    )
    for axis, (submission, log_like) in zip(
        log_like_axes[0], log_like_traces.items(), strict=True
    ):
        axis.plot(log_like, color=colours[submission], linewidth=0.4)
        axis.set_title(submission)
        axis.set_xlabel("draw index")
        axis.set_ylabel(r"$\log L$")
    log_like_figure.tight_layout()
    show_in(output, parameter_figure, log_like_figure)


def plot_corner_group(
    output: widgets.Output,
    group_name: str,
    log_like_choice: str,
    *,
    groups: Mapping[str, Mapping[str, Any]],
    analysis_sets: Mapping[str, SampleSet],
    analysis_space: ParamSpace,
    colours: Mapping[str, str],
    injections: Mapping[str, tuple[str, Mapping[str, float]] | None],
    log_like_choices: Mapping[str, tuple[str, bool]],
) -> None:
    """Show the corner plot of a source group, with the log-likelihood as an axis.

    Args:
        output: The output widget to fill.
        group_name: The name of the group to draw.
        log_like_choice: A key of `log_like_choices`, or any other text for no
            log-likelihood axis.
        groups: The groups, each with the key `members`.
        analysis_sets: The analysis posteriors of every submission.
        analysis_space: The analysis space of the posteriors.
        colours: The colour of every submission.
        injections: The nearest injection of every group, as returned by
            `group_injection`.
        log_like_choices: For each choice, the axis label and whether to subtract
            the largest log-likelihood of each posterior.
    """
    members = groups[group_name]["members"]
    # The package corner plot overlays at most OVERVIEW_LIMIT posteriors.
    shown = members[:OVERVIEW_LIMIT]
    named_sets = [
        (submission, positive_draws(analysis_sets[submission], index))
        for submission, index in shown
    ]
    # The bandwidth factor comes from the sets before the log L axis is added.
    factor = overview_factor([sample_set for _name, sample_set in named_sets])
    space = analysis_space
    if log_like_choice in log_like_choices:
        label, subtract_maximum = log_like_choices[log_like_choice]
        extended = [
            with_log_likelihood(sample_set, analysis_space, label, subtract_maximum)
            for _name, sample_set in named_sets
        ]
        space = extended[0][1]
        named_sets = [
            (name, extended_set)
            for (name, _original), (extended_set, _space) in zip(
                named_sets, extended, strict=True
            )
        ]
    injection = injections[group_name]
    # The title says what the figure leaves out and what the dotted lines mark.
    title = f"{group_name}"
    if len(members) > OVERVIEW_LIMIT:
        title += f": first {OVERVIEW_LIMIT} of {len(members)} posteriors"
    if injection is not None:
        title += f", dotted: injection {injection[0]}"
    figure = corner_plot(
        named_sets,
        space,
        factor=factor,
        colours=[colours[submission] for submission, _index in shown],
        title=title,
        gaussians=False,
        bounds=True,
    )
    if injection is not None:
        mark_injection(figure, space, injection[1])
    show_in(output, figure)


# --------------------------------------------------------------------------------------
# Section 3: tidy result tables and the marginals of a group
# --------------------------------------------------------------------------------------


def tidy_rows(
    result_table: pl.DataFrame, submission: str, source_id: str, group: str
) -> pl.DataFrame:
    """Return the rows of a diagnose result with the columns that the notebook reads.

    Args:
        result_table: The `table` of a result of `ms.diagnose`.
        submission: The name of the submission of the posterior.
        source_id: The source id of the posterior in its submission.
        group: The name of the source group of the posterior.

    Returns:
        The rows with the identifying columns first, the parameters joined as one
        text and the warnings as `category: message` texts. The draws of every null
        and the columns that `mixed_signals.report` needs to draw them are kept.
    """
    return result_table.select(
        pl.lit(submission).alias("submission"),
        pl.lit(source_id).alias("source"),
        pl.lit(group).alias("group"),
        "metric",
        "estimator",
        pl.col("parameters").list.join(", ").alias("parameters"),
        "value",
        "null_mean",
        "sigma_sig",
        "sigma_eff",
        "r_eff",
        "threshold",
        "flag",
        "estimator_settings",
        pl.col("warnings")
        .list.eval(
            pl.element().struct.field("category")
            + ": "
            + pl.element().struct.field("message")
        )
        .alias("warnings"),
        # The columns below feed the null histograms of the package report.
        pl.col("pair").alias("posteriors"),
        pl.col("parameters").alias("parameter names"),
        "space",
        pl.col("warnings").alias("package warnings"),
        "null_draws",
    )


def show_rows(
    rows: pl.DataFrame, analysis_names: Sequence[str], all_text: str = "all"
) -> pl.DataFrame:
    """Return rows for display, with warnings as category names.

    Args:
        rows: Rows with the columns `parameters` and `warnings` of `tidy_rows`.
        analysis_names: The names of all analysis parameters, in space order.
        all_text: The text that replaces a row over all parameters.

    Returns:
        The rows, with the full parameter list written as `all_text`, the
        warnings reduced to their sorted unique categories and no column
        `estimator_settings`.
    """
    return rows.with_columns(
        pl.when(pl.col("parameters") == ", ".join(analysis_names))
        .then(pl.lit(all_text))
        .otherwise(pl.col("parameters"))
        .alias("parameters"),
        pl.col("warnings")
        .list.eval(pl.element().str.split(":").list.first())
        .list.unique()
        .list.sort()
        .list.join(", ")
        .alias("warnings"),
    ).drop("estimator_settings", strict=False)


def warning_table(rows: pl.DataFrame) -> pl.DataFrame:
    """Return the package warnings of the rows and how many rows raised each.

    Args:
        rows: Rows with a column `warnings` of `category: message` texts.

    Returns:
        One row per distinct warning, with its category, message and number of
        rows, the most frequent first.
    """
    return (
        rows.select("warnings")
        .with_row_index("row")
        .explode("warnings")
        .drop_nulls("warnings")
        .with_columns(
            pl.col("warnings")
            .str.splitn(": ", 2)
            .struct.rename_fields(["category", "message"])
        )
        .unnest("warnings")
        .group_by("category", "message")
        .agg(pl.col("row").n_unique().alias("rows"))
        .sort("rows", descending=True)
    )


def draw_marginals(
    output: widgets.Output,
    group_name: str,
    *,
    groups: Mapping[str, Mapping[str, Any]],
    subsampled_sets: Mapping[str, SampleSet],
    posterior_spaces: Mapping[tuple[str, int], ParamSpace],
    analysis_space: ParamSpace,
    colours: Mapping[str, str],
    railing_scores: Mapping[tuple[str, str, str], Mapping[str, float]],
    source_ids: Mapping[str, Sequence[str]],
) -> None:
    """Show the marginal of every parameter for the members of a group.

    Args:
        output: The output widget to fill.
        group_name: The name of the group to draw.
        groups: The groups, each with the key `members`.
        subsampled_sets: The subsampled posteriors of every submission.
        posterior_spaces: The space with the prior bounds of every posterior, by
            submission and source index.
        analysis_space: The analysis space of the posteriors.
        colours: The colour of every submission.
        railing_scores: The railing score of each side `lower` and `upper`, by
            submission, source id and parameter.
        source_ids: The source ids of every submission, in index order.
    """
    members = groups[group_name]["members"]
    names = analysis_space.names
    columns = 3
    rows = math.ceil(len(names) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(4.4 * columns, 2.6 * rows), squeeze=False
    )
    draws = {
        member: np.asarray(
            positive_draws(subsampled_sets[member[0]], member[1]).samples[0, 0]
        )
        for member in members
    }
    for position, name in enumerate(names):
        axis = axes[position // columns, position % columns]
        # Shared bin edges make the histograms of the members comparable.
        edges = np.histogram_bin_edges(
            np.concatenate([samples[:, position] for samples in draws.values()]),
            bins=40,
        )
        for (submission, index), samples in draws.items():
            colour = colours[submission]
            source_id = source_ids[submission][index]
            score = railing_scores.get((submission, source_id, name))
            label = submission
            if score is not None:
                label += (
                    f": railing lower {score['lower']:.3f}, upper {score['upper']:.3f}"
                )
            # A filled and an outlined histogram give a legible overlap.
            axis.hist(
                samples[:, position],
                bins=edges,
                density=True,
                histtype="stepfilled",
                alpha=0.3,
                color=colour,
            )
            axis.hist(
                samples[:, position],
                bins=edges,
                density=True,
                histtype="step",
                color=colour,
                label=label,
            )
            # Dashed lines mark the prior bounds of this posterior.
            parameter = posterior_spaces[(submission, index)][name]
            if parameter.topology is Topology.INTERVAL:
                for bound in parameter.bounds:
                    if math.isfinite(bound):
                        axis.axvline(bound, color=colour, linestyle="--", linewidth=1.0)
        axis.set_xlabel(axis_label(analysis_space[name]))
        axis.set_ylabel("density")
        if any(label.count("railing") for label in axis.get_legend_handles_labels()[1]):
            axis.legend(fontsize="x-small", loc="best")
    for position in range(len(names), rows * columns):
        axes[position // columns, position % columns].set_visible(False)
    figure.suptitle(f"{group_name} (dashed: prior bounds)")
    figure.tight_layout()
    show_in(output, figure)


# --------------------------------------------------------------------------------------
# Sections 4 and 5: pairs, whitening and comparison
# --------------------------------------------------------------------------------------


def pair_space(
    posterior_spaces: Mapping[tuple[str, int], ParamSpace],
    first_key: tuple[str, int],
    second_key: tuple[str, int],
) -> ParamSpace:
    """Return the space of a pair, with the wider prior bound of the two posteriors.

    Args:
        posterior_spaces: The space with the prior bounds of every posterior, by
            submission and source index.
        first_key: The submission and source index of the first posterior.
        second_key: The submission and source index of the second posterior.

    Returns:
        The space of the first posterior, in which every parameter with an
        interval topology has the union of the two bounds.
    """
    first, second = posterior_spaces[first_key], posterior_spaces[second_key]
    parameters = []
    for parameter in first.parameters:
        if parameter.topology is Topology.INTERVAL:
            other = second[parameter.name]
            bounds = (
                min(parameter.bounds[0], other.bounds[0]),
                max(parameter.bounds[1], other.bounds[1]),
            )
            parameter = Parameter.model_validate(
                {**parameter.model_dump(), "bounds": bounds}
            )
        parameters.append(parameter)
    return ParamSpace(parameters=tuple(parameters), spheres=first.spheres)


def pair_label_list(pairs: Sequence[tuple]) -> list[str]:
    """Return a unique label such as `group: first vs second` per pair.

    Args:
        pairs: Tuples of submission, index, submission, index and group name.

    Returns:
        One label per pair, with the position appended where two labels agree.
    """
    labels = [
        f"{group}: {first} vs {second}"
        for first, _first_index, second, _second_index, group in pairs
    ]
    return [
        label if labels.count(label) == 1 else f"{label} ({position})"
        for position, label in enumerate(labels)
    ]


def stacked_pair(
    first_set: SampleSet, second_set: SampleSet
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return samples (2, N, D) and log weights (2, N), the shorter set padded.

    Args:
        first_set: One source, shaped (1, 1, N1, D).
        second_set: One source, shaped (1, 1, N2, D).

    Returns:
        The two posteriors stacked along a new first axis, with N the larger of
        N1 and N2. The shorter set repeats its first draw at a log weight of
        minus infinity.
    """
    size = max(first_set.shape.sample, second_set.shape.sample)
    samples, log_weights = [], []
    for sample_set in (first_set, second_set):
        missing = size - sample_set.shape.sample
        samples.append(
            jnp.concatenate(
                [
                    sample_set.samples[0, 0],
                    jnp.repeat(sample_set.samples[0, 0, :1], missing, axis=0),
                ]
            )
        )
        # Padding repeats the first draw with a log weight of -inf, as compare does.
        log_weights.append(
            jnp.concatenate([sample_set.log_weights[0, 0], jnp.full(missing, -jnp.inf)])
        )
    return jnp.stack(samples), jnp.stack(log_weights)


def pooled_condition_number(
    samples: jnp.ndarray, log_weights: jnp.ndarray, space: ParamSpace
) -> float:
    """Return the condition number of the pooled correlation matrix.

    Args:
        samples: The two posteriors, shaped (2, N, D).
        log_weights: Their log weights, shaped (2, N).
        space: The space of the samples. Only its Euclidean axes enter.

    Returns:
        The ratio of the largest to the smallest eigenvalue of the pooled
        covariance scaled to unit diagonal.
    """
    euclidean = list(space.axis_blocks.euclidean)
    _means, covariances = weighted_covariance(samples[..., euclidean], log_weights)
    # The pooled covariance is the mean of the two covariances.
    pooled = jnp.mean(covariances, axis=0)
    widths = jnp.sqrt(jnp.diag(pooled))
    eigenvalues = jnp.linalg.eigvalsh(pooled / jnp.outer(widths, widths))
    return float(eigenvalues[-1] / eigenvalues[0])


def mark_mixture_means(
    figure: Figure, space: ParamSpace, mixture_means: Sequence[tuple[str, np.ndarray]]
) -> None:
    """Mark the component means of each posterior in its colour on a corner plot.

    Args:
        figure: A corner plot of the space.
        space: The space of the corner plot.
        mixture_means: For each posterior, its colour and the component means
            shaped (components, D).
    """
    for axis in figure.axes:
        grid = axis.get_subplotspec()
        if grid is None:
            continue
        row, column = grid.rowspan.start, grid.colspan.start
        if row >= len(space) or column >= len(space) or column > row:
            continue
        for colour, means in mixture_means:
            values = {}
            for position in (row, column):
                parameter = space.parameters[position]
                axis_limits = axis.get_xlim() if position == column else axis.get_ylim()
                column_values = means[:, position]
                if parameter.topology is Topology.CIRCLE and parameter.period:
                    # Means live on the circle, unwrapped about the centre of the panel.
                    column_values = unwrap_about(
                        jnp.asarray(column_values),
                        0.5 * (axis_limits[0] + axis_limits[1]),
                        parameter.period,
                    )
                values[position] = np.asarray(column_values)
            if row == column:
                # On the diagonal a mean is a vertical line of the marginal.
                for value in values[column]:
                    axis.axvline(value, color=colour, linestyle=":", linewidth=1.2)
            else:
                axis.scatter(
                    values[column],
                    values[row],
                    marker="x",
                    color=colour,
                    s=30,
                    linewidths=1.5,
                    zorder=5,
                )


def draw_pair(
    output: widgets.Output,
    label: str,
    *,
    pair_whitenings: Mapping[str, Any],
    mixtures: Mapping[tuple[str, str], Any],
    colours: Mapping[str, str],
) -> None:
    """Show the whitened corner plot of a pair, with the mixture in the legend.

    Args:
        output: The output widget to fill.
        label: The label of the pair.
        pair_whitenings: The pooled whitening of every pair, by label. Each
            holds `names`, `space`, `first` and `second`, the names of the
            submissions, the whitened space and the whitened posteriors.
        mixtures: The Gaussian-mixture fit of every posterior, by pair label and
            submission name.
        colours: The colour of every submission.
    """
    pair = pair_whitenings[label]
    named_sets, mixture_means = [], []
    for name, whitened in zip(pair.names, (pair.first, pair.second), strict=True):
        fit = mixtures[(label, name)]
        weights = ", ".join(
            f"{weight:.2f}" for weight in np.exp(np.asarray(fit.mixture.log_weights))
        )
        # The legend entry carries the number of components and their weights.
        named_sets.append(
            (f"{name}: {fit.components} GMM component(s), weights {weights}", whitened)
        )
        mixture_means.append((colours[name], np.asarray(fit.mixture.means)))
    figure = corner_plot(
        named_sets,
        pair.space,
        factor=overview_factor([whitened for _name, whitened in named_sets]),
        colours=[colour for colour, _means in mixture_means],
        title=f"{label} (whitened; marks: GMM component means)",
        gaussians=False,
        bounds=False,
    )
    mark_mixture_means(figure, pair.space, mixture_means)
    show_in(output, figure)


def compare_pairs(
    pair_labels: Sequence[str],
    matched_pairs: Sequence[tuple],
    subsampled_sets: Mapping[str, SampleSet],
    posterior_spaces: Mapping[tuple[str, int], ParamSpace],
    seed_key: Any,
    metrics: Sequence[str],
    null_draws: int,
    description: str,
    scope: str,
) -> pl.DataFrame:
    """Run compare once per matched pair and return the rows of all pairs.

    Args:
        pair_labels: One label per matched pair.
        matched_pairs: Tuples of submission, index, submission, index and group
            name, in the order of `pair_labels`.
        subsampled_sets: The subsampled posteriors of every submission.
        posterior_spaces: The space with the prior bounds of every posterior, by
            submission and source index.
        seed_key: The root PRNG key; each pair derives its own key from it.
        metrics: The recipes of `ms.compare`, such as `w1:empirical`.
        null_draws: The number of replicates of every null distribution.
        description: The text of the progress bar.
        scope: A name that separates the keys of different runs on one pair.

    Returns:
        One table with the rows of every pair. Besides the columns that the
        notebook reads, it keeps the draws of every null (`null_draws`) and the
        columns that `mixed_signals.report` needs to draw them: `posteriors`,
        `parameter names`, `space` and `package warnings`.
    """
    tables = []
    for label, (name_first, index_first, name_second, index_second, group) in zip(
        tqdm(pair_labels, desc=description), matched_pairs, strict=True
    ):
        # A key per pair keeps the permutations of different pairs independent.
        result = ms.compare(
            [
                positive_draws(subsampled_sets[name_first], index_first),
                positive_draws(subsampled_sets[name_second], index_second),
            ],
            [name_first, name_second],
            pair_space(
                posterior_spaces, (name_first, index_first), (name_second, index_second)
            ),
            key=derive_key(seed_key, "compare", scope, label),
            whitening="pooled",
            metrics=metrics,
            draws=null_draws,
        )
        # Kuiper's distance is the circular KS: one metric name in the table.
        metric_name = pl.col("metric").replace("kuiper_ks", "ks")
        # The reverse KL row carries the pair in the opposite order.
        direction = (
            pl.when(pl.col("pair").list.first() == name_first)
            .then(pl.lit(""))
            .otherwise(pl.lit(" (reverse)"))
        )
        tables.append(
            result.table.select(
                pl.lit(label).alias("pair"),
                pl.lit(group).alias("group"),
                metric_name.alias("metric"),
                "estimator",
                direction.alias("direction"),
                (metric_name + ":" + pl.col("estimator") + direction).alias("recipe"),
                pl.col("parameters").list.join(", ").alias("parameters"),
                "value",
                "null_mean",
                "sigma_sig",
                "sigma_eff",
                "r_eff",
                "threshold",
                "flag",
                pl.col("warnings")
                .list.eval(
                    pl.element().struct.field("category")
                    + ": "
                    + pl.element().struct.field("message")
                )
                .alias("warnings"),
                # The columns below feed the null histograms of the package report.
                pl.col("pair").alias("posteriors"),
                pl.col("parameters").alias("parameter names"),
                "space",
                pl.col("warnings").alias("package warnings"),
                "null_draws",
            )
        )
    return pl.concat(tables)


# --------------------------------------------------------------------------------------
# Selecting rows of a result table and looking at their nulls
# --------------------------------------------------------------------------------------


def label_null_panels(
    figure: Figure,
    labels: Sequence[str],
    first_lines: Sequence[str],
    width: int = 30,
) -> None:
    """Number the panels of a null figure and name the row that each one shows.

    The title of a panel gets its number and the label of its row as the first
    lines, and its own lines are wrapped so that they stay within the panel. The
    package draws the panels in the order of the rows it receives, which this
    function checks against the first line of each title.

    Args:
        figure: The figure of `mixed_signals.report.figures.null_histograms`.
        labels: The label of each row, such as its pair or posterior, in the order of
            the panels.
        first_lines: The start that the first line of each package title must have,
            such as `w1:empirical`, in the order of the panels.
        width: The number of characters per line of the title.

    Raises:
        ValueError: If the figure does not draw the rows in the expected order.
    """
    axes = [axis for axis in figure.axes if axis.get_visible()]
    if len(axes) != len(labels):
        raise ValueError(f"{len(axes)} panels for {len(labels)} rows")
    longest = 0
    for number, (axis, label, first_line) in enumerate(
        zip(axes, labels, first_lines, strict=True), start=1
    ):
        title = axis.get_title(loc="left")
        # Stop if the package changes the order of the panels.
        if not title.startswith(first_line):
            raise ValueError(f"panel {number} shows {title!r}, not {first_line!r}")
        lines = textwrap.wrap(f"{number}. {label}", width, subsequent_indent="   ")
        for line in title.split("\n"):
            lines += textwrap.wrap(line, width, subsequent_indent="  ")
        longest = max(longest, len(lines))
        # The title is a text artist of the axes; changing its text keeps its font.
        text = next(
            child
            for child in axis.get_children()
            if isinstance(child, Text) and child.get_text() == title
        )
        text.set_text("\n".join(lines))
    # Make room for the added lines in every row of panels; the package title has two.
    extra_lines = longest - 2
    panel_width, panel_height = figure.get_size_inches()
    grids = [axis.get_subplotspec() for axis in axes]
    panel_rows = len({grid.rowspan.start for grid in grids if grid is not None})
    figure.set_size_inches(panel_width, panel_height + 0.13 * extra_lines * panel_rows)


def show_selected_rows(
    output: widgets.Output,
    choices: Mapping[str, str],
    *,
    rows: pl.DataFrame,
    dropdowns: Mapping[str, tuple[str, Sequence[str]]],
    table_columns: Sequence[str],
    analysis_names: Sequence[str],
    label_column: str,
    all_entry: str = "all",
    maximum_panels: int = 12,
) -> None:
    """Show the selected rows of a result table, and the nulls of the first rows.

    The table must hold the columns of the result of `mixed_signals`: `metric`,
    `estimator`, `value`, `null_mean`, `sigma_sig`, `sigma_eff`, `r_eff`,
    `threshold`, `flag`, `parameters` (text) and `warnings` (texts), and the
    columns that `mixed_signals.report` reads to draw a null: `posteriors`,
    `parameter names`, `space`, `package warnings` and `null_draws`. The functions
    `compare_pairs` and `tidy_rows` keep them.

    The table gets a first column `panel`: the number of the null panel of a row, and
    null for a row without a panel. The same number heads the title of the panel.

    Args:
        output: The output widget to fill.
        choices: The choice of every dropdown, by the description of the dropdown.
        rows: The table to select from.
        dropdowns: For each dropdown, the column that it filters and its options in
            display order. A column of parameter lists keeps the rows over that
            parameter alone or with others, and leaves out the rows over all
            parameters, which only `all_entry` selects.
        table_columns: The columns of the table to show.
        analysis_names: The analysis parameters in space order.
        label_column: The column that names the pair or posterior of a row. Its text
            heads the title of the panel of the row.
        all_entry: The text of the entry that selects everything.
        maximum_panels: The largest number of null histograms to draw.
    """
    selected = rows
    for description, (column, _options) in dropdowns.items():
        choice = choices[description]
        if choice == all_entry:
            continue
        if isinstance(rows.schema[column], pl.List):
            over_parameter = pl.col(column).list.contains(choice)
            not_over_all = pl.col(column).list.len() < len(analysis_names)
            selected = selected.filter(over_parameter & not_over_all)
        else:
            selected = selected.filter(pl.col(column) == choice)
    # Order the rows by the dropdowns, in the order of their options, flagged first.
    order_columns = []
    for number, (column, options) in enumerate(dropdowns.values()):
        key = (
            pl.col(column).list.first()
            if isinstance(rows.schema[column], pl.List)
            else pl.col(column)
        )
        order_columns.append(
            key.replace_strict(
                {name: position for position, name in enumerate(options)},
                default=len(options),
                return_dtype=pl.Int64,
            ).alias(f"order {number}")
        )
    names = [f"order {number}" for number in range(len(order_columns))]
    ordered = (
        selected.with_columns(*order_columns)
        .sort(*names, maintain_order=True)
        .drop(*names)
        .sort(pl.col("flag").fill_null(False), descending=True, maintain_order=True)
    )
    # The package plot skips rows without a finite null draw, so it draws the first
    # rows of the table that have one, in the same order.
    plottable = ordered.with_row_index("row position").filter(
        pl.col("null_draws")
        .list.eval(pl.element().is_finite())
        .list.any()
        .fill_null(False)
    )
    first_rows = plottable.head(maximum_panels)
    # The panel number of every table row; rows without a panel get null.
    panel_of_row = {
        position: number
        for number, position in enumerate(first_rows["row position"], start=1)
    }
    panel_numbers = pl.Series(
        "panel", [panel_of_row.get(row) for row in range(ordered.height)], pl.Int64
    )
    table = (
        show_rows(ordered, analysis_names, all_entry)
        .select(*table_columns)
        .insert_column(0, panel_numbers)
    )
    left_out = ordered.height - first_rows.height
    text = f"{ordered.height} rows selected, flagged rows first."
    if left_out > 0:
        text += (
            f" The plot draws the first {first_rows.height} rows with a null and"
            f" leaves out {left_out}"
        )
        without_null = ordered.height - plottable.height
        text += f", {without_null} of them without a null." if without_null else "."
    items = [table, Markdown(text)]
    if first_rows.height > 0:
        # with_effects adds the columns that the package null plot reads.
        package_rows = with_effects(
            first_rows.select(
                pl.col("posteriors").alias("pair"),
                pl.col("parameter names").alias("parameters"),
                pl.col("package warnings").alias("warnings"),
                "space",
                "metric",
                "estimator",
                "value",
                "null_mean",
                "sigma_sig",
                "sigma_eff",
                "r_eff",
                "threshold",
                "flag",
                "null_draws",
            ),
            {},
        )
        figure = null_histograms(
            package_rows,
            title="Null distributions; the column panel of the table numbers them",
        )
        if figure is not None:
            label_null_panels(
                figure,
                first_rows[label_column].to_list(),
                [
                    f"{metric}:{estimator}"
                    for metric, estimator in first_rows.select(
                        "metric", "estimator"
                    ).iter_rows()
                ],
            )
            items.append(figure)
    show_in(output, *items)


def row_selector(
    rows: pl.DataFrame,
    *,
    dropdowns: Mapping[str, tuple[str, Sequence[str]]],
    table_columns: Sequence[str],
    analysis_names: Sequence[str],
    label_column: str,
    all_entry: str = "all",
    maximum_panels: int = 12,
) -> widgets.VBox:
    """Build the dropdowns that select rows of a result table and show them.

    The selection fills a table and the null histograms below the dropdowns. The
    dropdowns and the columns that they filter are arguments, so the same selector
    serves the comparison rows and the diagnostic rows.

    Args:
        rows: The table to select from, see `show_selected_rows` for its columns.
        dropdowns: For each dropdown, in display order, the column that it filters
            and its options. The key is the description of the dropdown.
        table_columns: The columns of the table to show.
        analysis_names: The analysis parameters in space order.
        label_column: The column that names the pair or posterior of a row, shown
            in the title of its null panel.
        all_entry: The text of the entry that selects everything.
        maximum_panels: The largest number of null histograms to draw.

    Returns:
        The widget to display: the dropdowns, the output and the message area.
    """
    controls = {}
    for description, (_column, options) in dropdowns.items():
        # The width fits the longest option, the description and the arrow.
        width = max(len(option) for option in options) + len(description) + 8
        controls[description] = widgets.Dropdown(
            options=[all_entry, *options],
            description=description,
            layout=widgets.Layout(width=f"{width}ch"),
        )
    output = widgets.Output()

    def redraw(**choices: str) -> None:
        """Show the rows of the current choices."""
        show_selected_rows(
            output,
            choices,
            rows=rows,
            dropdowns=dropdowns,
            table_columns=table_columns,
            analysis_names=analysis_names,
            label_column=label_column,
            all_entry=all_entry,
            maximum_panels=maximum_panels,
        )

    messages = widgets.interactive_output(redraw, controls)
    dropdown_row = widgets.HBox(
        list(controls.values()), layout=widgets.Layout(flex_flow="row wrap")
    )
    return widgets.VBox([dropdown_row, output, messages])
