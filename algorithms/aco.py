"""
================================================================
파일   : algorithms/aco.py
목적   : SA 와 비교하기 위한 metaheuristic, Ant Colony Optimization(ACO) 입니다.
         개미들이 pheromone 을 따라 경로를 만들고, 짧은 경로의 간선에 pheromone 이 쌓입니다.
담당   : 팀원 A  ← 함수 내부를 구현해 주세요
사용법 : 1) 아래 함수의 "raise NotImplementedError" 줄을 지우고 알고리즘을 작성합니다.
            (proposal pilot 코드가 있으면 아래 형식에 맞게 감싸기만 해도 됩니다)
         2) 터미널에서  python check.py aco  를 실행해서 "모두 통과!"가 나오면 완료입니다.
         3) 최종적으로 사용한 파라미터 값(개미 수, alpha, beta, 증발률 등)을 공유해 주세요.
================================================================

[약속] algorithms/sa.py 의 simulated_annealing 과 같은 형식을 지켜 주세요
  입력 : dist, init_tour (Nearest Neighbor 결과 = 모든 알고리즘 공통 시작점),
         time_limit (초), seed
  출력 : (best_tour, best_length, history)
         history = [(경과시간_초, best_length), ...]   best 가 갱신될 때마다 추가
         -> 시작할 때 history = [(0.0, tour_length(init_tour, dist))] 로 넣어 두시면 편합니다

[필수 규칙] proposal 3.2 공정 비교
  - 반복 횟수가 아니라 time_limit(초) 동안만 실행해 주세요.
      start = time.perf_counter()
      while time.perf_counter() - start < time_limit: ...
  - 난수는 rng = random.Random(seed) 하나만 써 주세요 (random.random() 은 직접 호출하지 마세요).
  - 최종 결과가 init_tour 보다 나쁘면 안 됩니다 (best 의 초기값을 init_tour 로 시작하세요).
"""
import math
import random
import time

from common import tour_length  # noqa: F401
from algorithms.heuristics import two_opt


def ant_colony(dist, init_tour, time_limit, seed, n_ants=20):
    """
    개미들이 (pheromone ^ alpha) * (1/거리 ^ beta) 에 비례하는 확률로 다음 도시를 고릅니다.
    한 바퀴가 끝나면 pheromone 을 일부 증발시키고, 짧은 경로의 간선에 pheromone 을 더합니다.
    - init_tour 의 길이는 초기 pheromone 값을 정할 때 쓰면 됩니다.
    - 참고: Python 에서는 경로 하나 만드는 데 시간이 걸려서, 큰 문제(a280)에서는
            반복 횟수가 적게 나올 수 있습니다. 그 자체가 해석 포인트가 됩니다.
    - 사용 파라미터: n_ants=20, alpha=1.0, beta=3.0, evaporation=0.20,
                     deposit_scale=1.0, elite reinforcement weight=1.0
    - 매 반복의 최선 개미 경로에 2-opt local search 를 적용합니다 (ACO + 2-opt).
    """
    n = len(dist)
    if n == 0:
        return [], 0, [(0.0, 0)]

    rng = random.Random(seed)
    best_tour = list(init_tour)
    best_length = tour_length(best_tour, dist)
    history = [(0.0, best_length)]
    if n <= 2 or time_limit <= 0:
        return best_tour, best_length, history

    # A modestly greedy choice gives useful tours while pheromone still lets
    # the colony explore alternatives. These values are the parameters reported
    # for the project experiment.
    alpha = 1.0
    beta = 3.0
    evaporation = 0.20
    deposit_scale = 1.0

    # Use the NN seed to set a sensible pheromone scale and mildly encourage its
    # edges at startup. Pheromone is symmetric because the input is an undirected
    # distance matrix.
    tau0 = 1.0 / (n * max(best_length, 1e-12))
    pheromone = [[tau0 for _ in range(n)] for _ in range(n)]
    for i in range(n):
        pheromone[i][i] = 0.0
    for i in range(n):
        a, b = best_tour[i - 1], best_tour[i]
        pheromone[a][b] += tau0
        pheromone[b][a] += tau0

    # Precompute inverse-distance visibility; duplicate-coordinate edges are
    # handled with a finite large preference rather than division by zero.
    visibility = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                visibility[i][j] = 1.0 / max(float(dist[i][j]), 1e-12)

    start = time.perf_counter()

    def construct_tour():
        tour = [0]
        unvisited = set(range(1, n))
        while unvisited:
            current = tour[-1]
            candidates = list(unvisited)
            weights = []
            for city in candidates:
                trail = max(pheromone[current][city], 1e-300)
                eta = max(visibility[current][city], 1e-300)
                # Compute in log-space to avoid overflow for zero-length edges.
                log_weight = alpha * math.log(trail) + beta * math.log(eta)
                weights.append(log_weight)
            max_log = max(weights)
            scaled = [math.exp(weight - max_log) for weight in weights]
            threshold = rng.random() * sum(scaled)
            cumulative = 0.0
            selected = candidates[-1]
            for city, weight in zip(candidates, scaled):
                cumulative += weight
                if cumulative >= threshold:
                    selected = city
                    break
            tour.append(selected)
            unvisited.remove(selected)
        return tour

    while time.perf_counter() - start < time_limit:
        iteration_tours = []
        iteration_best = None

        for _ in range(n_ants):
            tour = construct_tour()
            length = tour_length(tour, dist)
            iteration_tours.append((tour, length))
            if iteration_best is None or length < iteration_best[1]:
                iteration_best = (tour, length)
            if length < best_length:
                best_tour = list(tour)
                best_length = length
                history.append((time.perf_counter() - start, best_length))
            # Avoid beginning another full tour after the allotted time.
            if time.perf_counter() - start >= time_limit:
                break

        # Evaporate, then reinforce each completed tour in this iteration.
        for i in range(n):
            for j in range(i + 1, n):
                pheromone[i][j] *= (1.0 - evaporation)
                pheromone[j][i] = pheromone[i][j]

        for tour, length in iteration_tours:
            deposit = deposit_scale / max(float(length), 1e-12)
            for i in range(n):
                a, b = tour[i - 1], tour[i]
                pheromone[a][b] += deposit
                pheromone[b][a] += deposit

        # Refine this iteration's best ant tour and reward the refined route.
        if iteration_best is not None:
            local_tour, local_length = two_opt(dist, iteration_best[0])
            iteration_best = (local_tour, local_length)
            if local_length < best_length:
                best_tour = list(local_tour)
                best_length = local_length
                history.append((time.perf_counter() - start, best_length))

        # A small elite reinforcement helps preserve the best route found while
        # keeping the ordinary ant tours as the main source of exploration.
        if iteration_best is not None:
            tour, length = iteration_best
            elite_deposit = deposit_scale / max(float(length), 1e-12)
            for i in range(n):
                a, b = tour[i - 1], tour[i]
                pheromone[a][b] += elite_deposit
                pheromone[b][a] += elite_deposit

        # Bound trails to keep roulette weights numerically well behaved.
        upper_bound = max(tau0 * 1e6, 1e-12)
        for i in range(n):
            for j in range(i + 1, n):
                value = min(max(pheromone[i][j], 1e-12), upper_bound)
                pheromone[i][j] = value
                pheromone[j][i] = value

    return best_tour, best_length, history
