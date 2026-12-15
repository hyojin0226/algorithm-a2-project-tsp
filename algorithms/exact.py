"""
================================================================
파일   : algorithms/exact.py
목적   : 항상 최적해를 찾는 Exact 알고리즘 2개입니다.
           - Brute Force   (naive, O(n!))
           - Held-Karp DP  (sophisticated, O(n^2 * 2^n))
담당   : 팀원 A  ← 두 함수의 내부를 구현해 주세요
사용법 : 1) 아래 두 함수의 "raise NotImplementedError" 줄을 지우고 알고리즘을 작성합니다.
         2) 터미널에서  python check.py exact  를 실행해서 "모두 통과!"가 나오면 완료입니다.
================================================================

[약속] 두 함수 모두 아래 형식을 지켜 주세요 (바꾸면 실험 코드와 연결되지 않습니다)
  입력 : dist   n x n 거리 행렬 (common.load_instance 결과)
  출력 : (tour, length)
         tour   = 0번 도시에서 시작하는 길이 n 의 list   예: [0, 4, 2, 1, 3]
         length = common.tour_length(tour, dist) 와 같은 값
"""
from array import array
from itertools import permutations

from common import tour_length


def brute_force(dist):
    """
    모든 순서를 다 확인해서 최적 경로를 찾습니다.
    - 0번 도시는 고정하고 나머지 (n-1)! 개 순서만 확인하면 됩니다.
    - 힌트: itertools.permutations
    - n = 11 정도까지만 현실적으로 돌아갑니다 (이게 실험 1 의 포인트입니다).
    """
    n = len(dist)
    if n == 0:
        return [], 0
    if n == 1:
        return [0], tour_length([0], dist)

    best_tour = None
    best_length = float("inf")
    # Fix city 0 to remove equivalent rotations of the same cycle.
    for order in permutations(range(1, n)):
        tour = (0,) + order
        length = tour_length(tour, dist)
        if length < best_length:
            best_tour = list(tour)
            best_length = length

    return best_tour, best_length


def held_karp(dist):
    """
    Held-Karp 동적 계획법, O(n^2 * 2^n)
    - dp[(S, j)] = 0번에서 출발해 집합 S 의 도시를 모두 방문하고 j 에서 끝나는 최단 거리
    - 집합 S 는 비트마스크(int)로 표현하면 빠릅니다.
    - 경로를 복원하려면 parent 도 같이 저장해야 합니다 (길이만 구하면 안 됩니다).
    - 정답 체크: burma14 전체로 돌렸을 때 length == 3323
    """
    n = len(dist)
    if n == 0:
        return [], 0
    if n == 1:
        return [0], tour_length([0], dist)

    # The non-start cities use bit positions 0..n-2. Compact numeric arrays
    # keep the O(n * 2^n) state table practical around the project's n=20 cap.
    m = n - 1
    state_count = (1 << m) * m
    dp = array("d", [float("inf")]) * state_count
    parent = array("i", [-2]) * state_count

    # dp[mask, j] is the shortest path from 0 through mask, ending at city j+1.
    for j in range(m):
        bit = 1 << j
        index = bit * m + j
        dp[index] = dist[0][j + 1]
        parent[index] = -1

    full_mask = (1 << m) - 1
    for mask in range(1, full_mask + 1):
        remaining_ends = mask
        while remaining_ends:
            end_bit = remaining_ends & -remaining_ends
            remaining_ends ^= end_bit
            j = end_bit.bit_length() - 1
            previous_mask = mask ^ end_bit
            if previous_mask == 0:
                continue

            previous_cities = previous_mask
            best_cost = float("inf")
            best_previous = -1
            while previous_cities:
                previous_bit = previous_cities & -previous_cities
                previous_cities ^= previous_bit
                k = previous_bit.bit_length() - 1
                candidate = dp[previous_mask * m + k] + dist[k + 1][j + 1]
                if candidate < best_cost:
                    best_cost = candidate
                    best_previous = k

            state_index = mask * m + j
            dp[state_index] = best_cost
            parent[state_index] = best_previous

    # Close the cycle and select the best final city.
    best_length = float("inf")
    last_city = -1
    for j in range(m):
        candidate = dp[full_mask * m + j] + dist[j + 1][0]
        if candidate < best_length:
            best_length = candidate
            last_city = j

    # Follow parent pointers backwards, then reverse the path after city 0.
    reverse_path = []
    mask = full_mask
    j = last_city
    while j >= 0:
        reverse_path.append(j + 1)
        state_index = mask * m + j
        previous = parent[state_index]
        mask ^= 1 << j
        j = previous

    tour = [0] + list(reversed(reverse_path))
    return tour, tour_length(tour, dist)
