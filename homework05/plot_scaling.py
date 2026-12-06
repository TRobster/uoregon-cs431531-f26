"""Tables and graphs from the spmv_scaling.batch runs.

    python plot_scaling.py [spmv_scaling_*.out ...]

With no arguments it reads every spmv_scaling_*.out in this folder. Each job runs every configuration once, so
several jobs give several runs per configuration; the table and graphs use the median and show the range.
Writes into scaling_plots/:
    scaling_summary.csv, scaling_summary.md   the table
    scaling_table.png                         the table as a picture
    comm_overhead.png                         where the parallel time goes, communication against SpMV
    spmv_thread_scaling.png                   COO SpMV time and efficiency against the cores used

All times are rank 0's, as main.cc prints them. Needs matplotlib.
"""
import csv
import glob
import os
import re
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "scaling_plots"
MODULES = ["Load", "Vec Bcast", "Mat Scatter", "Lock Init", "COO SpMV", "Res Reduce", "Store"]
COMM = ["Vec Bcast", "Mat Scatter", "Res Reduce"]   # MPI communication inside spmv_coo_naive

SPMV = "#257de0"        # categorical slots 1 to 4 of the reference chart palette, in fixed order
BCAST = "#f47230"
SCATTER = "#00b894"
REDUCE = "#f2a600"
INK = "#333333"
MUTED = "#777777"
plt.rcParams.update({
    "font.size": 10, "axes.labelcolor": INK, "axes.edgecolor": "#999999", "xtick.color": INK,
    "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
})


def parse(paths):
    """Returns {(nodes, tasks per node, threads): [run, ...]}, a run being the module times in ms."""
    runs, nnz, failed = {}, None, []
    for path in paths:
        text = open(path).read()
        found = re.search(r"Total # of non-zeros is (\d+)", text)
        if found:
            nnz = int(found.group(1))
        for block in text.split("===== ")[1:]:
            nodes, per_node, threads = map(int, re.findall(r"\d+", block.splitlines()[0])[:3])
            times = {}
            for m in MODULES:
                found = re.search(r"^" + re.escape(m) + r"\t+([0-9.]+)", block, re.M)
                if found:
                    times[m] = 1e3 * float(found.group(1))
            if len(times) != len(MODULES):
                continue    # a run that did not finish
            check = re.search(r"max difference from cant/ans.mtx: (\S+)", block)
            if check and float(check.group(1)) > 1e-6:
                failed.append(f"{os.path.basename(path)}, {nodes} node(s) {per_node}x{threads}")
            runs.setdefault((nodes, per_node, threads), []).append(times)
    return runs, nnz, failed


def summarize(runs, nnz):
    """One row per configuration, medians over runs. Efficiency compares each thread's SpMV rate on rank 0
    with the rate of one thread in the 1 thread per task configuration."""
    rows = []
    for (nodes, per_node, threads), rs in sorted(runs.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        ranks = nodes * per_node
        comm = [sum(r[m] for m in COMM) for r in rs]
        parallel = [c + r["Lock Init"] + r["COO SpMV"] for c, r in zip(comm, rs)]
        med = lambda xs: statistics.median(xs)
        rows.append({
            "config": f"{nodes} node{'s' if nodes > 1 else ''}, {per_node} rank{'s' if per_node > 1 else ''} x {threads} thread{'s' if threads > 1 else ''}",
            "label": f"{nodes} node{'s' if nodes > 1 else ''}\n{per_node} x {threads}",
            "nodes": nodes, "ranks": ranks, "threads": threads, "cores": ranks * threads, "runs": len(rs),
            "bcast": med([r["Vec Bcast"] for r in rs]), "scatter": med([r["Mat Scatter"] for r in rs]),
            "reduce": med([r["Res Reduce"] for r in rs]), "lock": med([r["Lock Init"] for r in rs]),
            "spmv": med([r["COO SpMV"] for r in rs]), "spmv_min": min(r["COO SpMV"] for r in rs),
            "spmv_max": max(r["COO SpMV"] for r in rs),
            "comm": med(comm), "parallel": med(parallel), "parallel_min": min(parallel), "parallel_max": max(parallel),
            "share": med([100 * c / p for c, p in zip(comm, parallel)]),
            "load": med([r["Load"] for r in rs]), "store": med([r["Store"] for r in rs]),
            "local_nnz": -(-nnz // ranks),    # rank 0 always holds a full nnz_per_rank
        })
    base = [r for r in rows if r["threads"] == 1]
    if not base:
        sys.exit("no 1 thread per task run to compare the threaded runs with")
    rate = base[0]["local_nnz"] / base[0]["spmv"]    # non-zeros per ms for one thread
    for r in rows:
        r["spmv_ideal"] = r["local_nnz"] / (rate * r["threads"])
        r["efficiency"] = 100 * r["spmv_ideal"] / r["spmv"]
    return rows


COLUMNS = [("config", "Configuration", "{}"), ("cores", "Cores", "{}"), ("runs", "Runs", "{}"),
           ("bcast", "Vec Bcast", "{:.1f}"), ("scatter", "Mat Scatter", "{:.1f}"), ("reduce", "Res Reduce", "{:.1f}"),
           ("comm", "Communication", "{:.1f}"), ("spmv", "COO SpMV", "{:.1f}"), ("parallel", "Parallel total", "{:.1f}"),
           ("share", "Comm share %", "{:.0f}"), ("spmv_ideal", "Ideal SpMV", "{:.2f}"),
           ("efficiency", "SpMV efficiency %", "{:.1f}")]


def write_tables(rows):
    with open(os.path.join(OUT, "scaling_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([title for _, title, _ in COLUMNS] + ["Load", "Store"])
        for r in rows:
            w.writerow([r[k] if isinstance(r[k], str) else round(r[k], 4) for k, _, _ in COLUMNS]
                       + [round(r["load"], 1), round(r["store"], 1)])
    lines = ["| " + " | ".join(title for _, title, _ in COLUMNS) + " |",
             "|" + "|".join("---" for _ in COLUMNS) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(fmt.format(r[k]) for k, _, fmt in COLUMNS) + " |")
    lines += ["", "Times in ms, medians over the runs, all measured on rank 0. Communication = Vec Bcast + Mat Scatter "
              "+ Res Reduce. Parallel total = communication + lock init + COO SpMV. Ideal SpMV = rank 0's non-zeros "
              "at the one thread rate times the threads. SpMV efficiency = ideal / measured."]
    with open(os.path.join(OUT, "scaling_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def table_figure(rows):
    keys = [k for k, _, _ in COLUMNS]
    fig, ax = plt.subplots(figsize=(15, 0.36 * len(rows) + 0.9))
    ax.axis("off")
    # the short configuration name fits its column: nodes, ranks per node x threads per rank
    cells = [[r["label"].replace("\n", ", ") if k == "config" else fmt.format(r[k]) for k, _, fmt in COLUMNS]
             for r in rows]
    widths = [0.13] + [0.079] * (len(COLUMNS) - 1)
    # headers on two lines, so each fits its column
    heads = [t.replace(" ", "\n", 1) if " " in t else t for _, t, _ in COLUMNS]
    heads[keys.index("comm")] = "Commu-\nnication"
    table = ax.table(cellText=cells, colLabels=heads, colWidths=widths, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f4f4f4")
            cell.set_height(cell.get_height() * 1.9)
        if col in (keys.index("share"), keys.index("efficiency")) and row > 0:
            cell.set_text_props(weight="bold")
    ax.set_title("SpMV on cant (medians in ms, rank 0; configuration is nodes, ranks per node x threads)",
                 loc="left", fontsize=11)
    fig.savefig(os.path.join(OUT, "scaling_table.png"), dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def comm_figure(rows):
    """Stacked medians: COO SpMV at the bottom, the three MPI steps on top, share of communication above."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    xs = range(len(rows))
    bottom = [0.0] * len(rows)
    for key, label, colour in (("spmv", "COO SpMV (compute)", SPMV), ("bcast", "Vec Bcast", BCAST),
                               ("scatter", "Mat Scatter", SCATTER), ("reduce", "Res Reduce", REDUCE)):
        vals = [r[key] for r in rows]
        ax.bar(xs, vals, bottom=bottom, width=0.6, color=colour, label=label, edgecolor="white", linewidth=2)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for x, r, top in zip(xs, rows, bottom):
        text = f"{r['share']:.0f}% comm" + (" (1 rank)" if r["ranks"] == 1 else "")
        ax.text(x, top + max(bottom) * 0.02, text, ha="center", va="bottom", fontsize=9)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{r['label']}\n({r['cores']} cores)" for r in rows])
    ax.set_ylabel("time on rank 0 (ms, median)")
    ax.set_ylim(0, max(bottom) * 1.15)
    fig.suptitle("Where the parallel time goes: communication against compute", x=0.01, ha="left", fontsize=12)
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    fig.text(0.01, 0.01, "nodes / MPI ranks per node x OpenMP threads per rank. Lock init (under 0.5 ms) and the "
             "serial file load and store are left out.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(os.path.join(OUT, "comm_overhead.png"), dpi=200)
    plt.close(fig)


def spmv_figure(rows):
    """(a) measured COO SpMV time against ideal scaling, (b) the efficiency that leaves."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
    cores = [r["cores"] for r in rows]
    med = [r["spmv"] for r in rows]
    a.errorbar(cores, med, yerr=[[m - r["spmv_min"] for m, r in zip(med, rows)], [r["spmv_max"] - m for m, r in zip(med, rows)]],
               color=SPMV, marker="o", markersize=7, linewidth=2, capsize=4, label="measured (median, min to max)")
    a.plot(cores, [r["spmv_ideal"] for r in rows], color=MUTED, linestyle="--", linewidth=1.5, marker="o",
           markersize=5, label="ideal: every thread at the 1 thread rate")
    a.set_xscale("log", base=2)
    a.set_yscale("log")
    a.set_xticks(cores)
    a.set_xticklabels([str(c) for c in cores])
    a.set_xlabel("cores (MPI ranks x OpenMP threads)")
    a.set_ylabel("COO SpMV time on rank 0 (ms, log)")
    a.set_title("(a) COO SpMV time", loc="left")
    a.legend(frameon=False, fontsize=9)

    labels = [f"{r['label']}" for r in rows]
    bars = b.bar(range(len(rows)), [r["efficiency"] for r in rows], color=SPMV, width=0.6)
    for bar, r in zip(bars, rows):
        b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{r['efficiency']:.1f}%",
               ha="center", va="bottom", fontsize=9)
    b.set_xticks(range(len(rows)))
    b.set_xticklabels(labels)
    b.set_ylim(0, 115)
    b.set_ylabel("SpMV efficiency (%)")
    b.set_title("(b) efficiency against one thread", loc="left")
    fig.suptitle("COO SpMV does not scale across OpenMP threads", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.01, "Each update to the result takes an OpenMP lock in spmv_coo, so threads wait on each other. "
             "Times are rank 0's share of the non-zeros.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(os.path.join(OUT, "spmv_thread_scaling.png"), dpi=200)
    plt.close(fig)


def main():
    paths = sys.argv[1:] or sorted(glob.glob("spmv_scaling_*.out"))
    if not paths:
        sys.exit("no spmv_scaling_*.out files, run sbatch spmv_scaling.batch first")
    runs, nnz, failed = parse(paths)
    if not runs or nnz is None:
        sys.exit("found no finished runs in " + ", ".join(paths))
    os.makedirs(OUT, exist_ok=True)
    print(f"{len(paths)} job output(s), {sum(len(v) for v in runs.values())} runs, {nnz:,} non-zeros\n")
    if failed:
        print("runs whose result check failed (their timings are still used):\n  " + "\n  ".join(failed) + "\n")
    rows = summarize(runs, nnz)
    write_tables(rows)
    table_figure(rows)
    comm_figure(rows)
    spmv_figure(rows)
    print(f"\nwrote {OUT}/scaling_summary.csv, scaling_summary.md, scaling_table.png, comm_overhead.png, "
          "spmv_thread_scaling.png")


if __name__ == "__main__":
    main()
