"""
================================================================
파일   : export_demo.py
목적   : 데모 사이트가 읽을 데이터 파일(demo/data.json)을 만듭니다.
         데모 사이트(HTML/JavaScript)는 Python 을 실행할 수 없으므로,
         필요한 경로와 결과를 미리 계산해서 JSON 하나로 내보냅니다.
담당   : 정채원 (완성됨). 데모 담당자가 실행만 하면 됩니다.
사용법 : 1) 본 실험 결과 CSV 들이 results/ 폴더에 있어야 합니다.
            (exp1_exact.csv, exp2_summary.csv, exp2_raw.csv, exp3_cooling.csv)
         2) python export_demo.py            # 약 2분
         3) demo/data.json 이 생기면 데모 사이트에서 이 파일 하나만 읽으면 됩니다.
================================================================

[data.json 에 들어가는 것]
  instances : 데이터 5개의 좌표(그리기용), 공식 최적해, 알고리즘 6개의 예시 경로와 그 길이
  stats     : 본 실험 공식 수치 (results/ CSV 그대로) -> 숫자는 반드시 이것을 표시
  sa_replay : SA 재생용 프레임 (kroA100, 약 150장)
  twoopt_replay : 2-opt 가 꼬임을 하나씩 푸는 과정 (kroA100, 약 100장)
  race      : SA, Tabu, GA, ACO 가 같은 NN 출발점에서 best 를 줄여가는 기록 (kroA100, seed 0)
  (트럭 배송 계획은 메인 데모에 넣지 않으므로 여기서 만들지 않습니다. vrp_split.py 가 따로 만듭니다)

[주의]
  - 예시 경로는 이 스크립트를 실행할 때 새로 계산하므로, 공식 평균과 조금 다를 수 있습니다.
    화면에는 "예시 경로 길이"와 "공식 평균(10회)"을 구분해서 보여 주세요.
  - 좌표는 그리기용(x, y)입니다. burma14 는 위도/경도라서 (경도, 위도)로 바꿔 두었습니다.
    화면(SVG/canvas)은 y 가 아래로 커지므로, 그릴 때 y 를 뒤집어야 지도가 똑바로 보입니다.
"""
import csv
import json
import os

from common import OPTIMA, load_instance, tour_length
from algorithms.heuristics import nearest_neighbor, two_opt, two_opt_delta, apply_two_opt, valid_move
from algorithms.sa import simulated_annealing
from algorithms.metaheuristics import tabu_search, genetic_algorithm
from algorithms.aco import ant_colony

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(ROOT, "demo")

INSTANCES = ["burma14", "berlin52", "kroA100", "ch150", "a280"]
TIME_BUDGET = {"burma14": 1, "berlin52": 3, "kroA100": 5, "ch150": 7, "a280": 10}
META = {"SA": simulated_annealing, "Tabu": tabu_search, "GA": genetic_algorithm, "ACO": ant_colony}
REPLAY_INSTANCE, REPLAY_FRAMES = "kroA100", 150


def read_csv(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        raise SystemExit(f"{path} 가 없습니다. 본 실험 결과 CSV 를 results/ 에 넣어 주세요.")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:                      # 숫자는 숫자로
        for k, v in r.items():
            try:
                r[k] = int(v)
            except ValueError:
                try:
                    r[k] = float(v)
                except ValueError:
                    pass
    return rows


def display_xy(name, coords):
    if name == "burma14":               # GEO: (위도, 경도) -> 그리기용 (경도, 위도)
        return [[round(y, 4), round(x, 4)] for x, y in coords]
    return [[round(x, 2), round(y, 2)] for x, y in coords]


def main():
    data = {"instances": {}, "stats": {}, "sa_replay": {}, "twoopt_replay": {}, "race": {}}

    # 1) 공식 수치 (본 실험 CSV 그대로)
    for key, name in [("exp1", "exp1_exact.csv"), ("exp2_summary", "exp2_summary.csv"),
                      ("exp2_raw", "exp2_raw.csv"), ("exp3_cooling", "exp3_cooling.csv")]:
        data["stats"][key] = read_csv(name)
    print("공식 결과 CSV 4개를 읽었습니다.")

    # 2) 데이터별 예시 경로
    for name in INSTANCES:
        coords, dist = load_instance(name)
        nn_tour, nn_len = nearest_neighbor(dist)
        to_tour, to_len = two_opt(dist, nn_tour)
        tours = {"NN": (nn_tour, nn_len), "2-opt": (to_tour, to_len)}
        histories = {}
        for algo, fn in META.items():
            t, length, hist = fn(dist, nn_tour, TIME_BUDGET[name], 0)
            tours[algo] = (t, length)
            histories[algo] = [[round(h[0], 3), h[1]] for h in hist]
        if name == REPLAY_INSTANCE:
            data["race"] = {"instance": name, "optimum": OPTIMA[name], "time_budget_sec": TIME_BUDGET[name],
                            "start_length": nn_len, "histories": histories}
        data["instances"][name] = {
            "n": len(dist),
            "optimum": OPTIMA[name],
            "time_budget_sec": TIME_BUDGET[name],
            "xy": display_xy(name, coords),
            "tours": {a: t for a, (t, _) in tours.items()},
            "example_lengths": {a: l for a, (_, l) in tours.items()},
        }
        print(f"  {name:9s} 예시 경로 완료  " +
              "  ".join(f"{a} {l}" for a, (_, l) in tours.items()))

    # 3) SA 재생 프레임
    coords, dist = load_instance(REPLAY_INSTANCE)
    nn_tour, _ = nearest_neighbor(dist)
    snaps = []
    simulated_annealing(dist, nn_tour, TIME_BUDGET[REPLAY_INSTANCE], 0, snapshots=snaps)
    N, F = len(snaps), REPLAY_FRAMES
    idx = sorted({min(N - 1, int((i / F) ** 2 * (N - 1))) for i in range(F + 1)})  # 변화가 많은 초반을 촘촘히
    data["sa_replay"] = {
        "instance": REPLAY_INSTANCE,
        "optimum": OPTIMA[REPLAY_INSTANCE],
        "nn_length": tour_length(nn_tour, dist),
        "frames": [{"t": round(snaps[i][0], 3), "tour": snaps[i][1], "current": snaps[i][2],
                    "best": snaps[i][3], "T": round(snaps[i][4], 4)} for i in idx],
        "curve": [{"t": round(s[0], 3), "current": s[2], "best": s[3], "T": round(s[4], 4)}
                  for s in snaps[::max(1, N // 600)]],
    }
    print(f"SA 재생 프레임 {len(idx)}장 완료")

    # 4) 2-opt 재생 프레임: heuristics.two_opt 와 같은 순서로 돌면서, 짧아질 때마다 경로를 기록
    coords, dist = load_instance(REPLAY_INSTANCE)
    tour, _ = nearest_neighbor(dist)
    n = len(tour)
    steps = [list(tour)]
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                if valid_move(n, i, j) and two_opt_delta(tour, dist, i, j) < 0:
                    apply_two_opt(tour, i, j)
                    steps.append(list(tour))
                    improved = True
    k = max(1, len(steps) // 100)
    picked = steps[::k] + ([steps[-1]] if (len(steps) - 1) % k else [])
    data["twoopt_replay"] = {"instance": REPLAY_INSTANCE, "optimum": OPTIMA[REPLAY_INSTANCE],
                             "total_moves": len(steps) - 1,
                             "frames": [{"tour": t, "length": tour_length(t, dist)} for t in picked]}
    print(f"2-opt 재생 프레임 {len(picked)}장 완료 (교차 풀기 {len(steps) - 1}번)")

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "data.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"\n저장했습니다: demo/data.json ({os.path.getsize(path) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
