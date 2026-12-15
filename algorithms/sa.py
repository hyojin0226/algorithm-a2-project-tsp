"""
================================================================
파일   : algorithms/sa.py
목적   : 이 프로젝트의 핵심 알고리즘인 Simulated Annealing(SA) 입니다.
         더 나쁜 경로도 확률 e^(-Δ/T) 로 받아들여서 local optimum 을 빠져나옵니다.
담당   : PM (완성되었습니다. 파라미터 튜닝도 끝났습니다)
사용법 : from algorithms.sa import simulated_annealing
           tour, length, history = simulated_annealing(dist, nn_tour, time_limit=5, seed=0)
================================================================

[약속] 모든 metaheuristic 의 공통 형식입니다 (Tabu, GA, ACO 도 똑같이 맞춰 주세요)
  입력 : dist, init_tour (Nearest Neighbor 결과), time_limit (초), seed
  출력 : (best_tour, best_length, history)
         history = [(경과시간_초, 그 시점까지의 best_length), ...]
                   best 가 갱신될 때마다 한 줄씩 추가합니다 (수렴 곡선 그릴 때 사용)
"""
import math
import random
import time

from common import tour_length
from algorithms.heuristics import apply_two_opt


def simulated_annealing(dist, init_tour, time_limit, seed,
                        cool_frac=1.0, t_ratio=1e-3, epoch_factor=10, t0_factor=1.0,
                        trace=None, snapshots=None):
    """
    냉각 방식 (시간 기준 geometric cooling):
        T(t) = T0 * t_ratio ** min(t / (cool_frac * time_limit), 1)
      -> 반복 횟수가 아니라 '경과 시간'으로 식히기 때문에,
         컴퓨터 속도와 상관없이 time_limit 안에서 같은 모양으로 식습니다.

    cool_frac    : 냉각 속도입니다. time_limit 의 몇 배 시간 동안 T0 -> T0*t_ratio 로 식힐지 정합니다.
                   1.0 = 딱 끝날 때 다 식습니다 (기본값)
                   0.1 = 처음 10% 시간에 급랭합니다 -> 이후엔 사실상 2-opt 처럼 갇힙니다
                   3.0 = 너무 천천히 식힙니다 -> 끝날 때까지 아직 뜨겁습니다
    t_ratio      : 최종 온도 / 시작 온도
    epoch_factor : 온도 하나에서 시도하는 move 수 = epoch_factor * n
    t0_factor    : 시작 온도 T0 = t0_factor * (초기 경로의 평균 간선 길이)
                   -> 처음엔 '간선 하나만큼 길어지는' move 를 약 37%(e^-1) 확률로 받아들입니다
    trace        : list 를 넘기면 epoch 마다 (시간, 현재 길이, best 길이, T) 를 기록합니다
                   (실험 3 의 수렴/온도 그래프용)
    snapshots    : list 를 넘기면 epoch 마다 (시간, 현재 경로 복사본, 현재 길이, best 길이, T) 를 기록합니다
                   (animate_sa.py 애니메이션용입니다. 경로를 복사하느라 느려지니 실험에서는 쓰지 않습니다)
    """
    rng = random.Random(seed)
    n = len(init_tour)
    tour = list(init_tour)
    cur_len = tour_length(tour, dist)
    best_tour, best_len = list(tour), cur_len

    start = time.perf_counter()
    history = [(0.0, best_len)]

    def random_move():
        while True:
            i, j = sorted(rng.sample(range(n), 2))
            if j - i >= 2 and not (i == 0 and j == n - 1):
                return i, j

    def delta_of(i, j):
        a, b, c, e = tour[i], tour[i + 1], tour[j], tour[(j + 1) % n]
        return dist[a][c] + dist[b][e] - dist[a][b] - dist[c][e]

    T0 = t0_factor * cur_len / n         # 시작 온도 = 평균 간선 길이
    cool_time = cool_frac * time_limit
    epoch_len = epoch_factor * n

    # ---- 본 루프 ----
    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= time_limit:
            break
        T = T0 * t_ratio ** min(elapsed / cool_time, 1.0)   # 냉각
        for _ in range(epoch_len):
            i, j = random_move()
            delta = delta_of(i, j)
            # 핵심 3줄: 짧아지면 무조건, 길어져도 확률 exp(-delta/T) 로 받아들입니다
            if delta < 0 or rng.random() < math.exp(-delta / T):
                apply_two_opt(tour, i, j)
                cur_len += delta
                if cur_len < best_len:
                    best_len, best_tour = cur_len, list(tour)
                    history.append((time.perf_counter() - start, best_len))

        if trace is not None:
            trace.append((time.perf_counter() - start, cur_len, best_len, T))
        if snapshots is not None:
            snapshots.append((time.perf_counter() - start, list(tour), cur_len, best_len, T))

    return best_tour, best_len, history
