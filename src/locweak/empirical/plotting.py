"""Publication figures built from the same statistics as the machine-readable reports."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .studies import SIGNALS


def figures(directory, models, reports):
    directory.mkdir(parents=True, exist_ok=True)
    one, _, three = reports
    colors = ("#176587", "#b44c34")
    editors = ("rome", "alphaedit")
    labels = {
        "rome": "ROME",
        "alphaedit": "AlphaEdit",
        "ct": "CT",
        "wilke": "WilKE",
        "fidal": "FiDAL",
        "h_score": r"$H_{\mathrm{emp}}$",
        "loc": "Loc",
        "kr": "KR",
        "gpt-j-6b": "GPT-J 6B",
        "llama3.1": "Llama 3.1 8B",
        "qwen3-8B": "Qwen3 8B",
    }

    def publish(fig, name):
        for extension in ("pdf", "png"):
            fig.savefig(directory / f"{name}.{extension}", dpi=220, bbox_inches="tight")
        plt.close(fig)

    with plt.rc_context(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 7,
        }
    ):
        fig, ax = plt.subplots(2, len(models), figsize=(11, 5.3), squeeze=False, layout="constrained")
        for j, tag in enumerate(models):
            ax[0, j].set(title=labels[tag], ylabel="Mean endpoint score", ylim=(-0.025, 1.025))
            for ed, color in zip(editors, colors):
                r = one["panels"][f"{tag}/{ed}"]
                for k, style in (("h_score", "-"), ("loc", "--"), ("kr", ":")):
                    ax[0, j].plot(
                        [v["mean"] for v in r["layer_profiles"][k]],
                        style,
                        c=color,
                        label=f"{labels[ed]} {labels[k]}",
                    )
                layer = r["policies"]["strong_fixed"]["selection"]["mode"]
                if layer is not None:
                    ax[1, j].axvline(layer, color=color, linestyle="--", label=f"Fixed {labels[ed]}")
            for offset, method, c in zip(
                (-0.26, 0, 0.26), ("ct", "wilke", "fidal"), ("#458590", "#d99a44", "#8173a5")
            ):
                counts = r["policies"][method]["selection"]["counts"]
                ax[1, j].bar(
                    np.arange(len(counts)) + offset, counts, width=0.25, color=c, label=labels[method]
                )
            ax[1, j].axvline(r["policies"]["lga"]["selection"]["mode"], c="black", linestyle=":", label="LGA")
            ax[1, j].set(xlabel="Transformer layer", ylabel="Selections")
        for row in (0, 1):
            ax[row, -1].legend(loc="upper left", bbox_to_anchor=(1, 1))
        publish(fig, "fig_layer_profiles_and_picks")

        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad(color="#e5e7eb")
        fig, axes = plt.subplots(len(models), 4, figsize=(10, 7), layout="constrained", squeeze=False)
        for i, tag in enumerate(models):
            for j, (ed, mode) in enumerate((e, m) for e in editors for m in ("raw", "residualized")):
                r = three["panels"][f"{tag}/{ed}"][mode]
                matrix = np.asarray(
                    [[r[s][k]["mean"] for k in ("eff", "loc", "kr", "h_score")] for s in SIGNALS], float
                )
                im = axes[i, j].imshow(matrix, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
                for row_idx in range(matrix.shape[0]):
                    for col_idx in range(matrix.shape[1]):
                        if np.isnan(matrix[row_idx, col_idx]):
                            axes[i, j].add_patch(
                                plt.Rectangle(
                                    (col_idx - 0.5, row_idx - 0.5),
                                    1.0,
                                    1.0,
                                    facecolor="#e5e7eb",
                                    edgecolor="#9ca3af",
                                    hatch="///",
                                    linewidth=0.4,
                                )
                            )
                            axes[i, j].text(
                                col_idx,
                                row_idx,
                                "N/A",
                                ha="center",
                                va="center",
                                fontsize=6.5,
                                fontweight="bold",
                                color="#374151",
                            )
                axes[i, j].set(
                    xticks=range(4),
                    xticklabels=["Eff", "Loc", "KR", r"$H_{\mathrm{emp}}$"],
                    yticks=range(6),
                    yticklabels=["CT", "WilKE", "FiDAL", "Gain", "Update norm", "Global KL"]
                    if j == 0
                    else [],
                )
                if j == 0:
                    axes[i, j].set_ylabel(labels[tag])
                if i == 0:
                    axes[i, j].set_title(f"{labels[ed]} · {mode}")
        fig.colorbar(im, ax=axes, label="Mean within-request Spearman ρ", shrink=0.7)
        publish(fig, "fig_signal_correlations")

        fig, ax = plt.subplots(2, len(models), figsize=(10, 5.7), squeeze=False, layout="constrained")
        for i, tag in enumerate(models):
            means = [
                [v["mean"] for v in one["panels"][f"{tag}/{ed}"]["layer_profiles"]["h_score"]]
                for ed in editors
            ]
            scatter = ax[0, i].scatter(*means, c=np.linspace(0, 1, len(means[0])), cmap="viridis", s=17)
            ax[0, i].set(
                title=labels[tag],
                xlabel=r"ROME mean $H_{\mathrm{emp}}$",
                ylabel=r"AlphaEdit mean $H_{\mathrm{emp}}$",
            )
            for j, (direction, rows) in enumerate(three["editor_dependence"][tag]["transfer"].items()):
                x = np.arange(3) + (j - 0.5) * 0.36
                heights = np.array([rows[k]["mean"] for k in ("request", "model", "strong_fixed")], float)
                ax[1, i].bar(
                    x,
                    heights,
                    width=0.36,
                    color=colors[j],
                    label=" → ".join(labels[e] for e in direction.split("_to_")),
                )
                for pos, k in zip(x, ("request", "model", "strong_fixed")):
                    if rows[k]["ci95"]:
                        ax[1, i].vlines(pos, *rows[k]["ci95"], color="black", linewidth=0.8)
            ax[1, i].set(
                xticks=range(3),
                xticklabels=["Request", "Model", "Fixed"],
                ylabel=r"Transfer loss in $H_{\mathrm{emp}}$",
            )
        fig.colorbar(scatter, ax=ax[0, :], label="Relative layer depth", shrink=0.8)
        ax[1, -1].legend()
        publish(fig, "fig_editor_dependence")
