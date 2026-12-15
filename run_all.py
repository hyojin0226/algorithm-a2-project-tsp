"""
================================================================
파일   : run_all.py
목적   : 실험 1~3 을 한 번에 실행하고, 결과 표(CSV)와 그래프(PNG)를 results/ 폴더에 저장합니다.
           실험 1: Brute Force vs Held-Karp, 도시 수가 늘 때 실행 시간 (berlin52 앞 k개 도시)
           실험 2: 6개 알고리즘 x 5개 데이터, 최적해 대비 gap 비교 (같은 시작점, 같은 시간, seed 10개)
           실험 3: SA 분석 (온도 변화, 냉각 속도별 품질) (kroA100)
담당   : PM (완성되었습니다). 본 실험 실행은 팀원 B 가 합니다.
사용법 : 터미널에서 실행합니다.
           python run_all.py --quick   # 먼저 1~2분짜리로 에러가 없는지 확인 (이 숫자는 보고서에 쓰지 않습니다)
           python run_all.py           # 본 실험 (약 25분)
           python run_all.py --only 2  # 실험 2만 실행
         실행 전에 python check.py 가 "모두 통과!" 인지 먼저 확인해 주세요.
         (구현되지 않은 알고리즘은 실험에서 자동으로 빠집니다)

[중요] 본 실험은 한 사람이 한 컴퓨터에서 한 번에 실행해 주세요 (실행 시간 비교의 공정성).
       실행하는 동안 다른 무거운 프로그램은 끄고, 노트북이면 전원을 연결해 주세요.
       실험 조건(데이터, 시간, seed 수)을 바꾸려면 아래 "실험 설정" 부분만 고치면 됩니다.
================================================================
"""
import argparse
import csv
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import OPTIMA, load_instance, sub_instance, tour_length, gap_percent, Timer  # noqa: E402
from algorithms.exact import brute_force, held_karp  # noqa: E402
from algorithms.heuristics import nearest_neighbor, two_opt  # noqa: E402
from algorithms.sa import simulated_annealing  # noqa: E402
from algorithms.metaheuristics import tabu_search, genetic_algorithm  # noqa: E402
from algorithms.aco import ant_colony  # noqa: E402

# ----------------------------------------------------------------------
# 실험 설정 (조건을 바꾸려면 여기만 고치면 됩니다)
# ----------------------------------------------------------------------
INSTANCES = ["burma14", "berlin52", "kroA100", "ch150", "a280"]
TIME_BUDGET = {"burma14": 1, "berlin52": 3, "kroA100": 5, "ch150": 7, "a280": 10}  # 초
N_SEEDS = 10

EXP1_INSTANCE = "berlin52"   # 앞 k개 도시만 잘라서 사용합니다
EXP1_K_MIN = 6
EXP1_BF_MAX = 11             # Brute Force 는 n=11 까지 (12는 약 30초, 13은 수 분 걸립니다)
EXP1_HK_MAX = 20             # Held-Karp 는 n=20 까지 (메모리 수백 MB 사용)
EXP1_STOP_SEC = 120          # 한 번 실행이 이보다 오래 걸리면 그 알고리즘은 더 키우지 않습니다

EXP3_INSTANCE = "kroA100"
EXP3_COOL_FRACS = [0.1, 0.3, 1.0, 3.0]

METAHEURISTICS = {
    "SA": simulated_annealing,
    "Tabu": tabu_search,
    "GA": genetic_algorithm,
    "ACO": ant_colony,
}

# 그래프 색: 알고리즘마다 고정합니다 (그래프가 달라도 같은 알고리즘은 같은 색)
COLOR = {
    "SA": "#2a78d6", "Tabu": "#eb6834", "GA": "#1baf7a", "ACO": "#eda100",
    "NN": "#e87ba4", "2-opt": "#008300",
    "BruteForce": "#6250d6", "HeldKarp": "#e34948",
}
MARKER = {"SA": "o", "Tabu": "s", "GA": "^", "ACO": "D", "NN": "v", "2-opt": "P",
          "BruteForce": "o", "HeldKarp": "s"}

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# ----------------------------------------------------------------------
# 공통 유틸
# ----------------------------------------------------------------------
def write_csv(name, rows):
    path = os.path.join(OUT, name)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  저장: results/{name}")


def style_axes(ax):
    ax.set_facecolor("#fcfcfb")
    ax.grid(True, color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors="#52514e")
    ax.xaxis.label.set_color("#52514e")
    ax.yaxis.label.set_color("#52514e")
    ax.title.set_color("#0b0b0b")


def save_fig(fig, name):
    fig.patch.set_facecolor("#fcfcfb")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=160)
    plt.close(fig)
    print(f"  저장: results/{name}")


def available_metaheuristics():
    """구현되지 않은(NotImplementedError) 알고리즘은 자동으로 제외합니다"""
    _, d = load_instance("burma14")
    nn, _ = nearest_neighbor(d)
    ok = {}
    for name, fn in METAHEURISTICS.items():
        try:
            fn(d, nn, 0.05, 0)
            ok[name] = fn
        except NotImplementedError:
            print(f"  ({name} 가 구현되지 않아 이번 실험에서 제외합니다)")
    return ok


# ----------------------------------------------------------------------
# 실험 1: Exact 알고리즘의 한계 (n이 커질 때 실행 시간)
# ----------------------------------------------------------------------
def exp1(quick):
    print("\n=== 실험 1: Brute Force vs Held-Karp ===")
    _, full = load_instance(EXP1_INSTANCE)
    bf_max = 9 if quick else EXP1_BF_MAX
    hk_max = 14 if quick else EXP1_HK_MAX
    rows = []
    for algo, fn, k_max in (("BruteForce", brute_force, bf_max), ("HeldKarp", held_karp, hk_max)):
        for k in range(EXP1_K_MIN, k_max + 1):
            dist = sub_instance(full, k)
            try:
                with Timer() as t:
                    tour, length = fn(dist)
            except NotImplementedError:
                print(f"  ({algo} 가 구현되지 않아 건너뜁니다)")
                break
            assert tour_length(tour, dist) == length, f"{algo} 가 반환한 length 가 실제 경로 길이와 다릅니다 (k={k})"
            rows.append({"algo": algo, "n": k, "length": length, "time_sec": round(t.elapsed, 6)})
            print(f"  {algo:10s} n={k:2d}  length={length:6d}  {t.elapsed:9.4f}s")
            if t.elapsed > EXP1_STOP_SEC:
                print(f"  {algo}: {EXP1_STOP_SEC}초를 넘어서 여기서 중단합니다")
                break
    if not rows:
        return

    # 정확성 교차검증: 같은 n 에서 두 알고리즘의 길이가 같아야 합니다
    bf = {r["n"]: r["length"] for r in rows if r["algo"] == "BruteForce"}
    hk = {r["n"]: r["length"] for r in rows if r["algo"] == "HeldKarp"}
    for k in sorted(set(bf) & set(hk)):
        status = "OK" if bf[k] == hk[k] else "!!! 불일치 !!!"
        print(f"  검증 n={k}: BF={bf[k]} HK={hk[k]} {status}")
    write_csv("exp1_exact.csv", rows)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for algo in ("BruteForce", "HeldKarp"):
        pts = [(r["n"], r["time_sec"]) for r in rows if r["algo"] == algo]
        if pts:
            xs, ys = zip(*pts)
            label = "Brute Force  O(n!)" if algo == "BruteForce" else "Held-Karp DP  O(n²·2ⁿ)"
            ax.plot(xs, ys, color=COLOR[algo], marker=MARKER[algo], markersize=7,
                    linewidth=2, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("number of cities n")
    ax.set_ylabel("running time (s, log scale)")
    ax.set_title(f"Exact algorithms: running time vs n ({EXP1_INSTANCE} prefixes)")
    ax.legend(frameon=False)
    style_axes(ax)
    save_fig(fig, "exp1_exact_runtime.png")


# ----------------------------------------------------------------------
# 실험 2: 해 품질 비교 (모든 인스턴스 x 모든 알고리즘)
# ----------------------------------------------------------------------
def exp2(quick):
    print("\n=== 실험 2: 해 품질 비교 ===")
    metas = available_metaheuristics()
    n_seeds = 2 if quick else N_SEEDS
    scale = 0.2 if quick else 1.0
    raw, best_tours, histories = [], {}, {}

    for inst in INSTANCES:
        coords, dist = load_instance(inst)
        n, opt = len(dist), OPTIMA[inst]
        budget = TIME_BUDGET[inst] * scale

        def record(algo, seed, length, sec):
            raw.append({"instance": inst, "n": n, "algo": algo, "seed": seed,
                        "length": length, "gap_pct": round(gap_percent(length, opt), 4),
                        "time_sec": round(sec, 6)})

        # Exact (작은 인스턴스만 실행)
        if n <= 16:
            try:
                with Timer() as t:
                    _, length = held_karp(dist)
                record("HeldKarp", 0, length, t.elapsed)
            except NotImplementedError:
                pass

        # Greedy / Local search (매번 같은 결과라 1번만 실행)
        with Timer() as t:
            nn_tour, nn_len = nearest_neighbor(dist)
        record("NN", 0, nn_len, t.elapsed)
        best_tours[(inst, "NN")] = nn_tour
        with Timer() as t:
            to_tour, to_len = two_opt(dist, nn_tour)
        record("2-opt", 0, to_len, t.elapsed)
        best_tours[(inst, "2-opt")] = to_tour

        # Metaheuristics: 같은 NN 시작점, 같은 시간, seed 10개로 실행
        for algo, fn in metas.items():
            best = None
            for seed in range(n_seeds):
                with Timer() as t:
                    tour, length, hist = fn(dist, nn_tour, budget, seed)
                assert tour_length(tour, dist) == length, f"{algo} 가 반환한 length 가 실제 경로 길이와 다릅니다"
                record(algo, seed, length, t.elapsed)
                if best is None or length < best[1]:
                    best = (tour, length)
                if seed == 0:
                    histories[(inst, algo)] = hist
            best_tours[(inst, algo)] = best[0]

        line = "  ".join(f"{r['algo']}={r['gap_pct']:.1f}%" for r in raw
                         if r["instance"] == inst and r["seed"] == 0)
        print(f"  {inst:9s} (n={n:3d}, {budget:g}s)  {line}")

    write_csv("exp2_raw.csv", raw)

    # 요약표: 평균 ± 표준편차
    summary = []
    for inst in INSTANCES:
        for algo in ["HeldKarp", "NN", "2-opt"] + list(metas):
            rs = [r for r in raw if r["instance"] == inst and r["algo"] == algo]
            if not rs:
                continue
            gaps = [r["gap_pct"] for r in rs]
            summary.append({
                "instance": inst, "n": rs[0]["n"], "algo": algo, "runs": len(rs),
                "mean_gap_pct": round(statistics.mean(gaps), 3),
                "std_gap_pct": round(statistics.stdev(gaps), 3) if len(gaps) > 1 else 0.0,
                "best_gap_pct": round(min(gaps), 3),
                "mean_length": round(statistics.mean(r["length"] for r in rs), 1),
                "mean_time_sec": round(statistics.mean(r["time_sec"] for r in rs), 4),
            })
    write_csv("exp2_summary.csv", summary)

    # 그래프 1: n에 따른 gap (평균 ± std)
    ns = {inst: load_instance(inst)[1].__len__() for inst in INSTANCES}
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo in ["NN", "2-opt"] + list(metas):
        rs = [s for s in summary if s["algo"] == algo]
        xs = [ns[s["instance"]] for s in rs]
        ys = [s["mean_gap_pct"] for s in rs]
        es = [s["std_gap_pct"] for s in rs]
        ax.errorbar(xs, ys, yerr=es, color=COLOR[algo], marker=MARKER[algo], markersize=7,
                    linewidth=2, capsize=3, label=algo)
    ax.set_xscale("log")
    ax.set_xticks(list(ns.values()))
    ax.set_xticklabels([f"{inst}\n(n={n})" for inst, n in ns.items()], fontsize=8)
    ax.minorticks_off()
    ax.set_ylabel("gap from optimum (%)")
    ax.set_title("Solution quality vs problem size (mean ± std over seeds)")
    ax.legend(frameon=False, ncol=3)
    style_axes(ax)
    save_fig(fig, "exp2_gap_vs_n.png")

    # 그래프 2: convergence curve 비교 (EXP3_INSTANCE, seed 0)
    fig, ax = plt.subplots(figsize=(8, 5))
    opt = OPTIMA[EXP3_INSTANCE]
    for algo in metas:
        hist = histories.get((EXP3_INSTANCE, algo))
        if not hist:
            continue
        xs = [h[0] for h in hist] + [TIME_BUDGET[EXP3_INSTANCE] * scale]
        ys = [gap_percent(h[1], opt) for h in hist] + [gap_percent(hist[-1][1], opt)]
        ax.step(xs, ys, where="post", color=COLOR[algo], linewidth=2, label=algo)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("best gap so far (%)")
    ax.set_title(f"Convergence of metaheuristics on {EXP3_INSTANCE} (seed 0, same NN start)")
    ax.legend(frameon=False)
    style_axes(ax)
    save_fig(fig, "exp2_convergence.png")

    # 그래프 3: 경로 그림 (NN vs 2-opt vs SA best)
    coords, dist = load_instance(EXP3_INSTANCE)
    algos = [a for a in ("NN", "2-opt", "SA") if (EXP3_INSTANCE, a) in best_tours]
    fig, axes = plt.subplots(1, len(algos), figsize=(5 * len(algos), 5))
    for ax, algo in zip(axes, algos):
        tour = best_tours[(EXP3_INSTANCE, algo)]
        xs = [coords[c][0] for c in tour] + [coords[tour[0]][0]]
        ys = [coords[c][1] for c in tour] + [coords[tour[0]][1]]
        ax.plot(xs, ys, color=COLOR[algo], linewidth=1.5)
        ax.scatter(xs, ys, s=10, color="#0b0b0b", zorder=3)
        L = tour_length(tour, dist)
        ax.set_title(f"{algo}: length {L}  (gap {gap_percent(L, opt):.1f}%)")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")
        style_axes(ax)
        ax.grid(False)
    save_fig(fig, "exp2_routes.png")


# ----------------------------------------------------------------------
# 실험 3: SA 동작 분석 (온도/냉각 속도)
# ----------------------------------------------------------------------
def exp3(quick):
    print("\n=== 실험 3: SA 분석 ===")
    _, dist = load_instance(EXP3_INSTANCE)
    opt = OPTIMA[EXP3_INSTANCE]
    nn_tour, _ = nearest_neighbor(dist)
    budget = TIME_BUDGET[EXP3_INSTANCE] * (0.2 if quick else 1.0)
    n_seeds = 2 if quick else N_SEEDS

    # (a) 한 번의 실행에서 현재 길이 / best / 온도 변화
    trace = []
    simulated_annealing(dist, nn_tour, budget, seed=0, trace=trace)
    write_csv("exp3_sa_trace.csv",
              [{"time_sec": round(t, 4), "current_length": c, "best_length": b, "temperature": round(T, 6)}
               for t, c, b, T in trace])
    ts = [x[0] for x in trace]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(ts, [gap_percent(x[1], opt) for x in trace], color="#9fc3ee", linewidth=1.2,
             label="current route")
    ax1.plot(ts, [gap_percent(x[2], opt) for x in trace], color=COLOR["SA"], linewidth=2,
             label="best so far")
    ax1.set_ylabel("gap from optimum (%)")
    ax1.set_title(f"Simulated Annealing on {EXP3_INSTANCE}: accepting worse routes, then settling")
    ax1.legend(frameon=False)
    ax2.plot(ts, [x[3] for x in trace], color="#52514e", linewidth=2)
    ax2.set_yscale("log")
    ax2.set_ylabel("temperature T (log)")
    ax2.set_xlabel("time (s)")
    for ax in (ax1, ax2):
        style_axes(ax)
    save_fig(fig, "exp3_sa_trace.png")

    # (b) 냉각 속도 비교
    rows = []
    for cf in EXP3_COOL_FRACS:
        for seed in range(n_seeds):
            _, length, _ = simulated_annealing(dist, nn_tour, budget, seed, cool_frac=cf)
            rows.append({"cool_frac": cf, "seed": seed, "length": length,
                         "gap_pct": round(gap_percent(length, opt), 4)})
        gaps = [r["gap_pct"] for r in rows if r["cool_frac"] == cf]
        print(f"  cool_frac={cf:<4}  mean gap {statistics.mean(gaps):.2f}%")
    write_csv("exp3_cooling.csv", rows)

    labels = {0.1: "too fast\n(frozen at 10%)", 0.3: "fast\n(frozen at 30%)",
              1.0: "matched\n(frozen at end)", 3.0: "too slow\n(still hot at end)"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    means, stds = [], []
    for cf in EXP3_COOL_FRACS:
        gaps = [r["gap_pct"] for r in rows if r["cool_frac"] == cf]
        means.append(statistics.mean(gaps))
        stds.append(statistics.stdev(gaps) if len(gaps) > 1 else 0)
    xs = range(len(EXP3_COOL_FRACS))
    ax.bar(xs, means, yerr=stds, capsize=4, color=COLOR["SA"], width=0.6,
           edgecolor="#fcfcfb", linewidth=2)
    for x, m, s in zip(xs, means, stds):
        ax.text(x, m + s, f"{m:.2f}%", ha="center", va="bottom", color="#0b0b0b", fontsize=9)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([labels.get(cf, str(cf)) for cf in EXP3_COOL_FRACS], fontsize=9)
    ax.set_ylabel("gap from optimum (%)")
    ax.set_title(f"SA cooling speed vs quality ({EXP3_INSTANCE}, mean ± std)")
    style_axes(ax)
    save_fig(fig, "exp3_cooling.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="동작 확인용 짧은 실행")
    p.add_argument("--only", type=int, choices=[1, 2, 3], help="실험 하나만 실행")
    args = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.only in (None, 1):
        exp1(args.quick)
    if args.only in (None, 2):
        exp2(args.quick)
    if args.only in (None, 3):
        exp3(args.quick)
    print("\n완료되었습니다. results/ 폴더를 확인해 주세요.")
