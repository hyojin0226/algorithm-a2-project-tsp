"""
================================================================
파일   : algorithms/heuristics.py
목적   : 간단한 heuristic 알고리즘 2개와, 여러 알고리즘이 같이 쓰는 2-opt move 함수입니다.
           - Nearest Neighbor (Greedy, naive heuristic, 모든 metaheuristic의 시작점)
           - 2-opt Local Search (local optimum에 갇히는 걸 보여주는 비교 대상)
           - 2-opt move 함수 (SA, Tabu 가 같이 사용, proposal 3.2)
담당   : PM (완성되었습니다)
사용법 : from algorithms.heuristics import nearest_neighbor, two_opt
           tour, length = nearest_neighbor(dist)
           tour, length = two_opt(dist, tour)
================================================================

2-opt move 란?
    tour[i+1 .. j] 구간을 뒤집는 것입니다.
    ... a -> b ... c -> e ...   ==>   ... a -> c ... b -> e ...
    (간선 a-b, c-e 를 끊고 a-c, b-e 로 다시 연결합니다. 교차한 간선이 풀립니다)
"""
from common import tour_length


# ----------------------------------------------------------------------
# 2-opt move (SA, Tabu 공용)
# ----------------------------------------------------------------------
def two_opt_delta(tour, dist, i, j):
    """tour[i+1..j] 를 뒤집었을 때 길이 변화량입니다 (음수면 짧아짐). O(1)"""
    n = len(tour)
    a, b = tour[i], tour[i + 1]
    c, e = tour[j], tour[(j + 1) % n]
    return dist[a][c] + dist[b][e] - dist[a][b] - dist[c][e]


def apply_two_opt(tour, i, j):
    """tour[i+1..j] 를 제자리에서 뒤집습니다"""
    tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])


def valid_move(n, i, j):
    """두 간선이 붙어 있으면 의미 없는 move 라서 제외합니다"""
    return 0 <= i < j < n and j - i >= 2 and not (i == 0 and j == n - 1)


# ----------------------------------------------------------------------
# Nearest Neighbor (Greedy)
# ----------------------------------------------------------------------
def nearest_neighbor(dist, start=0):
    """항상 가장 가까운 미방문 도시로 이동합니다. O(n^2)"""
    n = len(dist)
    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    while unvisited:
        cur = tour[-1]
        nxt = min(unvisited, key=lambda c: dist[cur][c])
        unvisited.remove(nxt)
        tour.append(nxt)
    return tour, tour_length(tour, dist)


# ----------------------------------------------------------------------
# 2-opt Local Search
# ----------------------------------------------------------------------
def two_opt(dist, init_tour):
    """
    짧아지는 2-opt move 가 없을 때까지 반복합니다 (first improvement).
    길어지는 move 는 절대 받지 않기 때문에 local optimum 에서 멈춥니다.
    """
    tour = list(init_tour)
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                if not valid_move(n, i, j):
                    continue
                if two_opt_delta(tour, dist, i, j) < 0:
                    apply_two_opt(tour, i, j)
                    improved = True
    return tour, tour_length(tour, dist)
