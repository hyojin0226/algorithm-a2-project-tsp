"""
================================================================
파일   : check.py
목적   : 각자 구현한 알고리즘이 맞게 작성됐는지 자동으로 채점합니다.
         (경로가 올바른지, 길이 계산이 맞는지, 최적해를 찾는지, 시간 제한을 지키는지 등)
담당   : PM (완성되었습니다). 모든 팀원이 실행만 하면 됩니다.
사용법 : 터미널에서 아래 중 하나를 실행합니다.
           python check.py exact   # 팀원 A: Brute Force, Held-Karp
           python check.py aco     # 팀원 A: ACO
           python check.py meta    # 팀원 B: Tabu, GA
           python check.py heur    # PM: NN, 2-opt, SA
           python check.py         # 전체
         마지막 줄에 "모두 통과!" 가 나오면 완료입니다. 이 화면을 캡처해서 공유해 주세요.
================================================================
"""
import sys

from common import OPTIMA, load_instance, sub_instance, tour_length, is_valid_tour, gap_percent, Timer
from algorithms.exact import brute_force, held_karp
from algorithms.heuristics import nearest_neighbor, two_opt
from algorithms.sa import simulated_annealing
from algorithms.metaheuristics import tabu_search, genetic_algorithm
from algorithms.aco import ant_colony

failures = 0


def report(ok, msg):
    global failures
    print(("  PASS  " if ok else "  FAIL  ") + msg)
    if not ok:
        failures += 1


def check_result(name, tour, length, dist):
    n = len(dist)
    report(is_valid_tour(tour, n), f"{name}: 모든 도시를 한 번씩 방문합니다 (n={n})")
    report(tour_length(tour, dist) == length,
           f"{name}: 반환한 length({length}) == 실제 경로 길이({tour_length(tour, dist)})")


def check_exact():
    print("\n[Exact] brute_force / held_karp")
    _, berlin = load_instance("berlin52")
    small = sub_instance(berlin, 9)
    _, burma = load_instance("burma14")

    try:
        tour, length = brute_force(small)
        check_result("brute_force", tour, length, small)
        bf_len = length
    except NotImplementedError:
        report(False, "brute_force 가 아직 구현되지 않았습니다")
        bf_len = None

    try:
        tour, length = held_karp(small)
        check_result("held_karp", tour, length, small)
        if bf_len is not None:
            report(length == bf_len, f"held_karp({length}) == brute_force({bf_len})  (berlin52 앞 9개 도시)")
        with Timer() as t:
            tour, length = held_karp(burma)
        check_result("held_karp(burma14)", tour, length, burma)
        report(length == OPTIMA["burma14"],
               f"held_karp(burma14) = {length}, 최적해 {OPTIMA['burma14']}  ({t.elapsed:.2f}s)")
    except NotImplementedError:
        report(False, "held_karp 가 아직 구현되지 않았습니다")


def check_metaheuristic(name, fn, time_limit=2.0):
    _, dist = load_instance("berlin52")
    nn_tour, nn_len = nearest_neighbor(dist)
    try:
        tour, length, history = fn(dist, nn_tour, time_limit, seed=0)
    except NotImplementedError:
        report(False, f"{name} 가 아직 구현되지 않았습니다")
        return
    check_result(name, tour, length, dist)
    report(length <= nn_len, f"{name}: 결과({length}) <= 시작점 NN({nn_len})")
    report(isinstance(history, list) and len(history) > 0 and len(history[0]) == 2,
           f"{name}: history 형식이 [(시간, best_length), ...] 입니다")
    if history:
        report(history[-1][1] == length, f"{name}: history 마지막 값 == 최종 best")
        report(history[-1][0] <= time_limit * 1.2, f"{name}: time_limit({time_limit}s) 을 지킵니다")
    print(f"        -> berlin52 gap {gap_percent(length, OPTIMA['berlin52']):.2f}%")


def check_meta():
    print("\n[Metaheuristic] Tabu / GA  (berlin52, 각 2초)")
    check_metaheuristic("tabu_search", tabu_search)
    check_metaheuristic("genetic_algorithm", genetic_algorithm)


def check_aco():
    print("\n[Metaheuristic] ACO  (berlin52, 2초)")
    check_metaheuristic("ant_colony", ant_colony)


def check_heur():
    print("\n[Heuristic] NN / 2-opt / SA  (berlin52)")
    _, dist = load_instance("berlin52")
    tour, length = nearest_neighbor(dist)
    check_result("nearest_neighbor", tour, length, dist)
    nn_tour, nn_len = tour, length
    tour, length = two_opt(dist, nn_tour)
    check_result("two_opt", tour, length, dist)
    report(length <= nn_len, f"two_opt({length}) <= NN({nn_len})")
    check_metaheuristic("simulated_annealing", simulated_annealing)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("exact", "all"):
        check_exact()
    if which in ("aco", "all"):
        check_aco()
    if which in ("meta", "all"):
        check_meta()
    if which in ("heur", "all"):
        check_heur()
    print("\n" + ("모두 통과!" if failures == 0 else f"FAIL {failures}개가 있습니다. 위 메시지를 확인해 주세요."))
    sys.exit(1 if failures else 0)
