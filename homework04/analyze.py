import glob
import os
import sys
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# HW4 version of the HW3 analyze.py: CSR and ELL SpMV on the GPU vs. CSR on the CPU
#
# usage: python analyze.py [spmv_<jobid>.out]
#   (defaults to the newest spmv_*.out; only one log is read at a time, because
#   logs from different GPUs shouldn't be averaged together)
# prints a table of the mean of every run, writes results.csv,
# times.png/.pdf (time per SpMV) and speedup.png/.pdf (speedup over the CPU)
#
# Results are grouped by thread block size. As in HW3, a "threads=<N> run=<R>" line
# before a run sets its group, where N is now the GPU threads per block. Runs without
# that line are grouped under BLOCK_SIZE.

MAX_ITER = 100      # common.h: each SpMV timer is the total for this many SpMVs
CPU_THREADS = 28    # OMP_NUM_THREADS in spmv.srun
BLOCK_SIZE = 256    # threads per block in spmv.cu (both kernels)

if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    logs = glob.glob("spmv_*.out")
    if not logs:
        sys.exit("no spmv_*.out files here")
    path = max(logs, key=os.path.getmtime)
print(f"reading {path}")

# "GPU SpMV" is the CSR kernel. All of these use the same host timer, so the
# CPU and GPU times are directly comparable.
KEYS = ["CPU SpMV", "GPU SpMV", "GPU ELL SpMV", "GPU Alloc"]

runs = OrderedDict()   # threads per block -> list of {name: value}
block = BLOCK_SIZE
cur = None

for line in open(path):
    if line.startswith("threads="):
        block = int(line.split()[0].split("=")[1])
        cur = None
    elif line.startswith("Matrix name:"):        # first thing every run prints
        cur = {}
        runs.setdefault(block, []).append(cur)
    elif cur is None:
        continue
    elif line.startswith("Matrix size:") or "Total # of non-zeros" in line:
        cur["nnz"] = int(line.split()[-1])       # the second line (after expansion) wins
    elif line.startswith("2-Norm"):
        cur["norm"] = float(line.split()[-1])
    else:
        # timer lines look like "GPU ELL SpMV\t0.006712"
        parts = [p for p in line.rstrip("\n").split("\t") if p]
        if len(parts) == 2 and parts[0] in KEYS:
            cur[parts[0]] = float(parts[1])

# only keep runs that printed everything (a crashed or cancelled run leaves a partial one)
for t in runs:
    runs[t] = [r for r in runs[t] if all(k in r for k in KEYS + ["nnz", "norm"])]

counts = sorted(t for t in runs if runs[t])
if not counts:
    sys.exit(f"no complete runs in {path}")

done = [r for t in counts for r in runs[t]]
nnz = done[0]["nnz"]

def mean(rs, key):
    return sum(x[key] for x in rs) / len(rs)

def usec(t, key):
    return mean(runs[t], key) / MAX_ITER * 1e6   # microseconds per SpMV

def gflops(us):
    return 2 * nnz / (us * 1e3)                  # 2 flops per non-zero, as in the paper

cpu = [usec(t, "CPU SpMV") for t in counts]
csr = [usec(t, "GPU SpMV") for t in counts]
ell = [usec(t, "GPU ELL SpMV") for t in counts]

# speedup of each GPU kernel over the CPU CSR version from the same runs
csr_spd = [cpu[i] / csr[i] for i in range(len(counts))]
ell_spd = [cpu[i] / ell[i] for i in range(len(counts))]


# table + csv
header = ("threads_per_block,runs,cpu_csr_us,gpu_csr_us,gpu_ell_us,csr_speedup,ell_speedup,"
          "cpu_csr_gflops,gpu_csr_gflops,gpu_ell_gflops,ell_over_csr_time")
rows = []
for i, t in enumerate(counts):
    rows.append(f"{t},{len(runs[t])},{cpu[i]:.2f},{csr[i]:.2f},{ell[i]:.2f},"
                f"{csr_spd[i]:.3f},{ell_spd[i]:.3f},{gflops(cpu[i]):.2f},"
                f"{gflops(csr[i]):.2f},{gflops(ell[i]):.2f},{ell[i]/csr[i]:.3f}")

with open("results.csv", "w") as f:
    f.write(header + "\n" + "\n".join(rows) + "\n")

print(f"{'':>13} | {'time per SpMV (us)':^26} | {'speedup':^13} | {'GFLOP/s':^23} |")
print(f"{'block':>7} {'runs':>5} | {'CPU CSR':>8} {'GPU CSR':>8} {'GPU ELL':>8} | "
      f"{'CSR':>6} {'ELL':>6} | {'CPU':>7} {'CSR':>7} {'ELL':>7} | {'ELL/CSR time':>12}")
for i, t in enumerate(counts):
    print(f"{t:7d} {len(runs[t]):5d} | {cpu[i]:8.2f} {csr[i]:8.2f} {ell[i]:8.2f} | "
          f"{csr_spd[i]:6.2f} {ell_spd[i]:6.2f} | {gflops(cpu[i]):7.1f} "
          f"{gflops(csr[i]):7.1f} {gflops(ell[i]):7.1f} | {ell[i]/csr[i]:11.2f}x")

print(f"GPU Alloc (setup and copies for both formats, not in the times above): "
      f"{mean(done, 'GPU Alloc'):.3f} s")
# main.cc only compares the ELL answer to the CPU's, so this doesn't check GPU CSR
print(f"largest 2-norm, ELL vs CPU answer: {max(r['norm'] for r in done):.2e}")


# graphs
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
ORANGE = "#eb6834"   # CSR (same as HW3)
VIOLET = "#6a4ce2"   # ELL

sizes = sorted({len(runs[t]) for t in counts})
if sizes == [1]:
    sample = "single run"
elif len(sizes) == 1:
    sample = f"mean of {sizes[0]} runs"
else:
    sample = f"mean of {sizes[0]}-{sizes[-1]} runs"

WIDTH = 0.42                           # wide enough for a 3-digit label at 5 block sizes
PAD = 0.6 if len(counts) > 1 else 1.2  # keeps the bars from filling a one-group chart
cpu_label = f"CPU CSR ({CPU_THREADS} threads)"

def style(ax, ylabel, title):
    ax.set_facecolor(SURFACE)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(counts)
    ax.set_xlim(-PAD, len(counts) - 1 + PAD)
    ax.set_xlabel("GPU threads per block", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)

def bars(ax, y, side, color, label, fmt):
    # side is -1 (left of the tick) or +1 (right); the surface edge leaves a gap between bars
    xs = [i + side * WIDTH / 2 for i in range(len(counts))]
    ax.bar(xs, y, WIDTH, color=color, edgecolor=SURFACE, linewidth=2, label=label)
    for x, v in zip(xs, y):
        ax.annotate(fmt.format(v), (x, v), xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", color=INK, fontsize=8,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.5))

def finish(fig, ax, top, name):
    ax.set_ylim(0, top * 1.12)
    # legend under the plot so it can't cover a bar, its label or the CPU line
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, labelcolor=INK, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{name}.png", dpi=200, facecolor=SURFACE)
    fig.savefig(f"{name}.pdf", facecolor=SURFACE)

# 1) time per SpMV, GPU CSR vs GPU ELL, with the CPU CSR time as a dashed baseline
cpu_mean = mean(done, "CPU SpMV") / MAX_ITER * 1e6
fig, ax = plt.subplots(figsize=(6, 4.2), facecolor=SURFACE)
style(ax, "time per SpMV (µs)", f"SpMV runtime, CSR vs ELL on the GPU ({sample})")
bars(ax, csr, -1, ORANGE, "GPU CSR (vector)", "{:.1f}")
bars(ax, ell, +1, VIOLET, "GPU ELL", "{:.1f}")
ax.axhline(cpu_mean, color=INK2, linewidth=1.5, linestyle="--",
           label=f"{cpu_label}: {cpu_mean:.1f} µs")
finish(fig, ax, max(csr + ell + [cpu_mean]), "times")

# 2) speedup of each GPU kernel over the CPU
fig, ax = plt.subplots(figsize=(6, 4.2), facecolor=SURFACE)
style(ax, "speedup vs. CPU", f"GPU speedup over {CPU_THREADS}-thread CPU CSR ({sample})")
bars(ax, csr_spd, -1, ORANGE, "GPU CSR (vector)", "{:.2f}x")
bars(ax, ell_spd, +1, VIOLET, "GPU ELL", "{:.2f}x")
ax.axhline(1, color=INK2, linewidth=1.5, linestyle="--", label=f"{cpu_label} = 1")
finish(fig, ax, max(csr_spd + ell_spd + [1]), "speedup")
