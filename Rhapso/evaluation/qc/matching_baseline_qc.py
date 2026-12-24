"""Independent pair-fit baselines compared with the saved solver placement."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from Rhapso.evaluation.detection_qc import _join_uri


class MatchingBaselineQCMixin:
    """Independent pair-fit baselines compared with the saved solver placement."""

    @staticmethod
    def _baseline_pair_fit_distances(source, target, model):
        """QC-only fit of the existing saved correspondences."""
        source = np.asarray(source, dtype=float)
        target = np.asarray(target, dtype=float)

        if (
            source.shape != target.shape
            or source.ndim != 2
            or source.shape[1] != 3
        ):
            raise ValueError("Expected matching N x 3 coordinate arrays")

        if model not in {"rigid", "affine"}:
            raise ValueError("Pair-fit model must be rigid or affine")

        minimum = 3 if model == "rigid" else 4

        if len(source) < minimum:
            return None, "insufficient_matches"

        if not (
            np.isfinite(source).all()
            and np.isfinite(target).all()
        ):
            return None, "nonfinite_coordinates"

        # Center coordinates before fitting.
        x = source - source.mean(axis=0)
        y = target - target.mean(axis=0)

        scale = max(np.linalg.norm(x), np.linalg.norm(y))

        if not np.isfinite(scale) or scale <= 0:
            return None, "degenerate_geometry"

        x, y = x / scale, y / scale
        required_rank = 2 if model == "rigid" else 3

        try:
            if min(
                np.linalg.matrix_rank(x),
                np.linalg.matrix_rank(y),
            ) < required_rank:
                return None, "degenerate_geometry"

            if model == "rigid":
                u, _, vt = np.linalg.svd(x.T @ y)

                sign = np.eye(3)
                sign[-1, -1] = np.linalg.det(u @ vt)

                fitted = x @ (u @ sign @ vt)

            else:
                linear, _, rank, _ = np.linalg.lstsq(
                    x, y, rcond=None
                )

                if rank < 3:
                    return None, "degenerate_geometry"

                fitted = x @ linear

            residuals = np.linalg.norm(
                (fitted - y) * scale,
                axis=1,
            )

        except np.linalg.LinAlgError:
            return None, "fit_failed"

        if not np.isfinite(residuals).all():
            return None, "nonfinite_residuals"

        return residuals, "ok"

    def _plot_fitting_baseline(
        self,
        pair_rows,
        pair_indices,
        valid_keys,
        global_points,
        *,
        overlaps_per_page=None,
        reference_error=None,
        distance_label="XML coordinate units",
    ):
        """Save one baseline overview containing every saved overlap.

        Use grouped bars for <=30 overlaps and ranked point plots above that.
        Dense plots share an order: descending final mean error, followed by
        unavailable final means. No overlaps are sampled or paginated.

        overlaps_per_page is retained for compatibility and does not limit
        the output. Independent pair fits are QC-only.
        """
        from matplotlib.ticker import MaxNLocator, PercentFormatter

        if overlaps_per_page is not None and (
            not isinstance(overlaps_per_page, (int, np.integer))
            or overlaps_per_page < 1
        ):
            raise ValueError("overlaps_per_page must be positive")

        if reference_error is not None and (
            not np.isfinite(reference_error)
            or reference_error <= 0
        ):
            raise ValueError("reference_error must be positive or None")

        model = "rigid" if self.match_type == "rigid" else "affine"
        rows = []

        for entry in sorted(
            pair_rows,
            key=lambda row: (row["setup_a"], row["setup_b"]),
        ):
            a = int(entry["setup_a"])
            b = int(entry["setup_b"])

            indices = np.asarray(
                pair_indices.get((a, b), []),
                dtype=int,
            )

            # Fit B onto A in the shared PRE XML coordinate frame.
            source = np.asarray(
                [
                    global_points["pre"][b][valid_keys[i][3]]
                    for i in indices
                ],
                dtype=float,
            ).reshape(-1, 3)

            target = np.asarray(
                [
                    global_points["pre"][a][valid_keys[i][1]]
                    for i in indices
                ],
                dtype=float,
            ).reshape(-1, 3)

            errors, status = self._baseline_pair_fit_distances(
                source,
                target,
                model,
            )

            row = {
                "setup_a": a,
                "setup_b": b,
                "valid_match_count": len(indices),
                "pair_fit_model": model,
                "pair_fit_status": status,
            }

            for stat in ("mean", "p90"):
                row[f"pre_{stat}"] = entry.get(
                    f"pre_{stat}_xml_units"
                )
                row[f"post_{stat}"] = entry.get(
                    f"post_{stat}_xml_units"
                )

                if errors is None:
                    row[f"pair_{stat}"] = None
                elif stat == "mean":
                    row[f"pair_{stat}"] = float(errors.mean())
                else:
                    row[f"pair_{stat}"] = float(
                        np.percentile(errors, 90)
                    )

            rows.append(row)

        def values(key):
            return np.asarray(
                [
                    np.nan if row.get(key) is None else row[key]
                    for row in rows
                ],
                dtype=float,
            )

        series = (
            ("pre", "Before correction", "0.45"),
            ("pair", f"Independent {model} pair fit", "tab:blue"),
            ("post", "Final global fit", "tab:orange"),
        )

        def error_axis(axis, keys, dimension):
            data = np.concatenate([values(key) for key in keys])
            finite = data[np.isfinite(data)]

            maximum = 1.08 * max(
                float(finite.max()) if finite.size else 0.0,
                reference_error or 0.0,
                1e-6,
            )

            # Fit-only panels use their own range. Preserve large outliers
            # without flattening the smaller errors.
            positive = finite[finite > 0]
            scale_note = ""

            if len(rows) > 30 and positive.size:
                threshold = float(np.percentile(positive, 10))

                if maximum > 100 * threshold:
                    getattr(axis, f"set_{dimension}scale")(
                        "symlog",
                        linthresh=threshold,
                    )
                    scale_note = "; symlog"

            getattr(axis, f"set_{dimension}lim")(0, maximum)

            return maximum, scale_note

        def draw_cdf(axis, stat, stages):
            error_max, scale_note = error_axis(
                axis,
                [f"{stage}_{stat}" for stage, _, _ in stages],
                "x",
            )

            common = np.ones(len(rows), dtype=bool)

            for stage, _, _ in stages:
                common &= np.isfinite(values(f"{stage}_{stat}"))

            count = int(common.sum())

            for stage, label, color in stages:
                if not count:
                    continue

                errors = np.sort(
                    values(f"{stage}_{stat}")[common]
                )

                axis.step(
                    np.r_[0, errors, error_max],
                    np.r_[
                        0,
                        np.arange(1, count + 1) / count,
                        1,
                    ],
                    where="post",
                    color=color,
                    label=label,
                    linewidth=2,
                )

            if count:
                axis.legend(
                    loc="lower right",
                    fontsize=8,
                )
            else:
                axis.text(
                    0.5,
                    0.5,
                    "No overlaps comparable across these stages",
                    transform=axis.transAxes,
                    ha="center",
                    fontsize=9,
                )

            axis.set(
                title=(
                    f"{stat.upper()} 3D error | "
                    f"{count}/{len(rows)} comparable overlaps"
                ),
                xlabel=f"3D error ({distance_label}{scale_note})",
                ylabel="Overlaps at or below this error",
                xlim=(0, error_max),
                ylim=(0, 1.025),
            )

            axis.yaxis.set_major_formatter(
                PercentFormatter(1)
            )

            if reference_error is not None:
                axis.axvline(
                    reference_error,
                    color="0.35",
                    linestyle="--",
                    linewidth=1,
                )

        # This threshold changes rendering style, never data coverage.
        dense = False
        order = np.arange(len(rows))

        if dense:
            final_mean = values("post_mean")

            order = np.asarray(
                sorted(
                    order,
                    key=lambda i: (
                        not np.isfinite(final_mean[i]),
                        (
                            -final_mean[i]
                            if np.isfinite(final_mean[i])
                            else 0.0
                        ),
                        rows[i]["setup_a"],
                        rows[i]["setup_b"],
                    ),
                ),
                dtype=int,
            )

        plot_rows = [rows[i] for i in order]
        x = np.arange(len(rows))

        figure = Figure(
            figsize=(18, 15) if dense else (16, 12),
            dpi=160,
        )
        FigureCanvasAgg(figure)

        path = _join_uri(
            self.output_path,
            "matching_fitting_baseline.png",
        )

        try:
            grid = figure.add_gridspec(
                4 if dense else 3,
                2,
                height_ratios=(
                    (1, 1.1, 1, 0.85)
                    if dense
                    else (1, 1, 1)
                ),
                left=0.075,
                right=0.97,
                bottom=0.12,
                top=0.89,
                hspace=0.65,
                wspace=0.25,
            )

            mean_cdf = figure.add_subplot(grid[0, 0])
            p90_cdf = figure.add_subplot(grid[0, 1])
            mean_detail = figure.add_subplot(grid[1, 0])
            p90_detail = figure.add_subplot(grid[1, 1])
            scatter = figure.add_subplot(grid[2, :])

            draw_cdf(mean_cdf, "mean", series)
            draw_cdf(p90_cdf, "p90", series[1:])

            for axis, stat, stages in (
                (mean_detail, "mean", series),
                (p90_detail, "p90", series[1:]),
            ):
                width = 0.75 / len(stages)

                for index, (stage, label, color) in enumerate(stages):
                    heights = values(f"{stage}_{stat}")[order]

                    if dense:
                        # One point per finite overlap; no binning or sampling.
                        mask = np.isfinite(heights)

                        axis.plot(
                            x[mask],
                            heights[mask],
                            linestyle="none",
                            marker=".",
                            markersize=3,
                            alpha=0.8,
                            color=color,
                            label=label,
                        )
                    else:
                        offset = (
                            index - (len(stages) - 1) / 2
                        ) * width

                        axis.bar(
                            x + offset,
                            heights,
                            width=width * 0.92,
                            color=color,
                            label=label,
                        )

                if not rows:
                    axis.text(
                        0.5,
                        0.5,
                        "No saved overlap pairs",
                        transform=axis.transAxes,
                        ha="center",
                    )

                no_matches = np.asarray(
                    [
                        row["valid_match_count"] == 0
                        for row in plot_rows
                    ],
                    dtype=bool,
                )

                no_fit = np.asarray(
                    [
                        row["valid_match_count"] > 0
                        and row["pair_fit_status"] != "ok"
                        for row in plot_rows
                    ],
                    dtype=bool,
                )

                if dense:
                    # Missing fits get status markers, not zero errors.
                    for mask, marker, color, label in (
                        (
                            no_matches,
                            "|",
                            "0.4",
                            "No valid matches",
                        ),
                        (
                            no_fit,
                            "x",
                            "tab:red",
                            "Pair fit unavailable",
                        ),
                    ):
                        if mask.any():
                            axis.plot(
                                x[mask],
                                np.full(mask.sum(), 0.025),
                                transform=axis.get_xaxis_transform(),
                                linestyle="none",
                                marker=marker,
                                markersize=4,
                                color=color,
                                label=f"{label} ({mask.sum()})",
                            )

                    ticks = np.unique(
                        np.linspace(
                            0,
                            len(rows) - 1,
                            min(8, len(rows)),
                            dtype=int,
                        )
                    )

                    axis.set_xticks(
                        ticks,
                        [
                            f"{i + 1}\n"
                            f"{plot_rows[i]['setup_a']}–"
                            f"{plot_rows[i]['setup_b']}"
                            for i in ticks
                        ],
                    )

                    axis.set_xlim(-0.5, len(rows) - 0.5)

                    axis.set_xlabel(
                        "Overlap rank: final mean error, highest first\n"
                        "Same order in both panels; "
                        "unavailable final means at right"
                    )

                else:
                    for index, row in enumerate(plot_rows):
                        if no_matches[index]:
                            axis.axvspan(
                                index - 0.45,
                                index + 0.45,
                                color="0.93",
                            )
                            text = "No valid matches"

                        elif no_fit[index]:
                            text = "Pair fit unavailable"

                        else:
                            continue

                        axis.text(
                            index,
                            0.03,
                            text,
                            rotation=90,
                            ha="center",
                            va="bottom",
                            fontsize=7,
                            color="0.4",
                            transform=axis.get_xaxis_transform(),
                        )

                    axis.set_xticks(
                        x,
                        [
                            f"{row['setup_a']}–{row['setup_b']}"
                            for row in plot_rows
                        ],
                    )

                    axis.set_xlabel("Overlap (setup IDs)")

                _, scale_note = error_axis(
                    axis,
                    [f"{stage}_{stat}" for stage, _, _ in stages],
                    "y",
                )

                axis.set(
                    title=(
                        f"{stat.upper()} 3D error | "
                        f"all {len(rows):,} overlaps"
                    ),
                    ylabel=f"3D error ({distance_label}{scale_note})",
                )

                axis.tick_params(
                    axis="x",
                    labelrotation=0 if dense else 60,
                    labelsize=8,
                )

                axis.legend(
                    fontsize=7,
                    loc="upper right",
                )

                if reference_error is not None:
                    axis.axhline(
                        reference_error,
                        color="0.35",
                        linestyle="--",
                        linewidth=1,
                    )

            counts = values("valid_match_count")
            before = values("pre_mean")
            after = values("post_mean")

            paired = (
                np.isfinite(before)
                & np.isfinite(after)
                & (counts > 0)
            )

            scatter.vlines(
                counts[paired],
                np.minimum(before[paired], after[paired]),
                np.maximum(before[paired], after[paired]),
                color="0.7",
                alpha=0.3 if dense else 0.5,
            )

            for data, label, color in (
                (before, "Before correction", "0.45"),
                (after, "Final global fit", "tab:orange"),
            ):
                mask = np.isfinite(data) & (counts > 0)

                scatter.scatter(
                    counts[mask],
                    data[mask],
                    s=8 if dense else 22,
                    color=color,
                    alpha=0.5 if dense else 0.7,
                    label=label,
                )

            _, scale_note = error_axis(
                scatter,
                ["pre_mean", "post_mean"],
                "y",
            )

            scatter.set(
                title=(
                    "Mean 3D error vs. retained match count "
                    "| all overlaps"
                ),
                xlabel="Saved valid match pairs per overlap",
                ylabel=f"Mean 3D error ({distance_label}{scale_note})",
                xlim=(
                    0,
                    max(
                        1.0,
                        float(counts.max()) * 1.05
                        if len(counts)
                        else 1.0,
                    ),
                ),
            )

            scatter.xaxis.set_major_locator(
                MaxNLocator(nbins=8, integer=True)
            )

            scatter.legend(fontsize=8)

            if reference_error is not None:
                scatter.axhline(
                    reference_error,
                    color="0.35",
                    linestyle="--",
                    linewidth=1,
                )

            for axis in (
                mean_cdf,
                p90_cdf,
                mean_detail,
                p90_detail,
                scatter,
            ):
                axis.grid(alpha=0.2)
                axis.set_axisbelow(True)
                axis.spines[["top", "right"]].set_visible(False)

            if dense:
                table_axis = figure.add_subplot(grid[3, :])
                table_axis.set_axis_off()

                table_axis.set_title(
                    "Highest final mean errors | setup IDs for follow-up "
                    "(all overlaps are plotted above)",
                    fontsize=10,
                    loc="left",
                )

                def format_error(value):
                    if value is None or not np.isfinite(value):
                        return "—"
                    return f"{value:.3g}"

                worst = [
                    row
                    for row in plot_rows
                    if row["post_mean"] is not None
                    and np.isfinite(row["post_mean"])
                ][:8]

                if worst:
                    table = table_axis.table(
                        cellText=[
                            [
                                f"{row['setup_a']}–{row['setup_b']}",
                                str(row["valid_match_count"]),
                                format_error(row["pre_mean"]),
                                format_error(row["pair_mean"]),
                                format_error(row["post_mean"]),
                                format_error(row["pair_p90"]),
                                format_error(row["post_p90"]),
                            ]
                            for row in worst
                        ],
                        colLabels=[
                            "Overlap",
                            "Matches",
                            "Before mean",
                            "Pair mean",
                            "Final mean",
                            "Pair P90",
                            "Final P90",
                        ],
                        cellLoc="center",
                        loc="upper center",
                        bbox=(0, 0, 1, 0.98),
                    )

                    table.auto_set_font_size(False)
                    table.set_fontsize(8)

                else:
                    table_axis.text(
                        0,
                        0.5,
                        "No overlaps with a finite final mean error",
                    )

            scored = sum(
                row["valid_match_count"] > 0
                for row in rows
            )

            unavailable = sum(
                row["pair_fit_status"] != "ok"
                for row in rows
            )

            tile_count = len(
                {
                    row[key]
                    for row in rows
                    for key in ("setup_a", "setup_b")
                }
            )

            figure.suptitle(
                f"{self.match_type.upper()} fitting baseline "
                "| all saved overlaps\n"
                f"{len(rows):,} overlap pairs across "
                f"{tile_count:,} participating setups | "
                f"{scored:,} with valid matches | "
                f"{unavailable:,} pair fits unavailable",
                fontsize=13,
            )

            figure.text(
                0.075,
                0.035,
                "Every saved overlap is included; no pagination or sampling. "
                "CDFs exclude overlaps missing any compared stage.\n"
                "Blue = QC-only unregularized least-squares pair fit; "
                "production transforms are unchanged.\n"
                "Distances use global XML coordinate units; "
                "symlog axes are linear near zero. "
                "Residuals measure saved-correspondence agreement.",
                fontsize=8,
                color="0.4",
            )

            with self._open(path, "wb") as stream:
                figure.savefig(stream, format="png")

            print(
                f"Saved fitting baseline: {path}",
                flush=True,
            )

        finally:
            figure.clear()

        return [path], rows
