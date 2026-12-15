"""
================================================================
파일   : algorithms/metaheuristics.py
목적   : SA 와 비교하기 위한 metaheuristic 2개입니다.
           - Tabu Search        (기억 기반: 최근에 한 move 를 잠시 금지)
           - Genetic Algorithm  (개체군 기반: 경로 여러 개를 교배, 돌연변이)
         (ACO 는 팀원 A 담당이며 algorithms/aco.py 에 있습니다)
담당   : 팀원 B  ← 두 함수의 내부를 구현해 주세요
사용법 : 1) 아래 두 함수의 "raise NotImplementedError" 줄을 지우고 알고리즘을 작성합니다.
            (proposal pilot 코드가 있으면 아래 형식에 맞게 감싸기만 해도 됩니다)
         2) 터미널에서  python check.py meta  를 실행해서 "모두 통과!"가 나오면 완료입니다.
         3) 최종적으로 사용한 파라미터 값(tenure, 개체 수, 돌연변이율 등)을 공유해 주세요.
================================================================

[약속] algorithms/sa.py 의 simulated_annealing 과 같은 형식을 지켜 주세요
  입력 : dist, init_tour (Nearest Neighbor 결과 = 모든 알고리즘 공통 시작점),
         time_limit (초), seed
  출력 : (best_tour, best_length, history)
         history = [(경과시간_초, best_length), ...]   best 가 갱신될 때마다 추가

[필수 규칙] proposal 3.2 공정 비교
  - 반복 횟수가 아니라 time_limit(초) 동안만 실행해 주세요.
      start = time.perf_counter()
      while time.perf_counter() - start < time_limit: ...
  - 난수는 rng = random.Random(seed) 하나만 써 주세요 (random.random() 은 직접 호출하지 마세요).
    -> 같은 seed 면 같은 결과가 나와야 합니다.
  - Tabu 는 SA 와 같은 2-opt move 를 써 주세요 (proposal 3.2):
      from algorithms.heuristics import two_opt_delta, apply_two_opt, valid_move
"""
import random  # noqa: F401
import time  # noqa: F401

from common import tour_length  # noqa: F401
from algorithms.heuristics import two_opt_delta, apply_two_opt, valid_move  # noqa: F401


def tabu_search(dist, init_tour, time_limit, seed, tenure=None, n_candidates=None):
    """
    매 반복마다 2-opt move 후보 중 tabu 가 아닌 것 중에서 가장 좋은 move 를 고릅니다.
    (길어지는 move 라도 고릅니다 -> 그래서 local optimum 을 빠져나옵니다)
    - 방금 바꾼 간선은 tenure 반복 동안 다시 못 쓰게 tabu 목록에 등록합니다.
    - aspiration: tabu 여도 지금까지의 best 보다 좋아지면 허용합니다.
    - n 이 크면 모든 (i, j) 를 다 보는 게 느립니다 -> 랜덤 후보 몇백 개만 봐도 됩니다.
    - tenure 기본값 예: n // 10 정도

    [구현 메모 - 팀원 B]
    tabu 속성  : move 로 '끊어진' 간선 (a,b), (c,e).
                 이 간선을 tenure 반복 안에 다시 '이어 붙이는' move 는 금지 -> 방금 푼 교차로 되돌아가는 cycling 방지
    후보 move  : 전체 2-opt 이웃이 n_candidates 이하면 전부, 크면 그중 n_candidates 개를 랜덤 추출
    파라미터   : tenure = max(10, n // 10),  n_candidates = 10 * n  (berlin52/kroA100/a280 에서 비교 후 선택)
    """
    rng = random.Random(seed)
    n = len(init_tour)
    tour = list(init_tour)
    cur_len = tour_length(tour, dist)
    best_tour, best_len = list(tour), cur_len

    start = time.perf_counter()
    history = [(0.0, best_len)]
    if n < 4:                      # 2-opt move 가 존재하지 않는 크기
        return best_tour, best_len, history

    if tenure is None:
        tenure = max(10, n // 10)
    if n_candidates is None:
        n_candidates = 10 * n

    all_moves = [(i, j) for i in range(n - 1) for j in range(i + 2, n) if valid_move(n, i, j)]
    use_all = len(all_moves) <= n_candidates

    def edge(u, v):
        return (u, v) if u < v else (v, u)

    tabu = {}                      # 간선 -> 이 반복 번호까지 tabu
    it = 0
    while time.perf_counter() - start < time_limit:
        it += 1
        cands = all_moves if use_all else [all_moves[rng.randrange(len(all_moves))]
                                           for _ in range(n_candidates)]
        best_move, best_delta = None, None
        for i, j in cands:
            delta = two_opt_delta(tour, dist, i, j)
            if best_delta is not None and delta >= best_delta:
                continue
            a, b, c, e = tour[i], tour[i + 1], tour[j], tour[(j + 1) % n]
            is_tabu = (tabu.get(edge(a, c), 0) >= it) or (tabu.get(edge(b, e), 0) >= it)
            if is_tabu and cur_len + delta >= best_len:   # aspiration 미충족 -> 건너뜀
                continue
            best_move, best_delta = (i, j), delta
        if best_move is None:      # 후보가 전부 tabu
            continue

        i, j = best_move
        a, b, c, e = tour[i], tour[i + 1], tour[j], tour[(j + 1) % n]
        tabu[edge(a, b)] = it + tenure     # 끊은 간선은 tenure 동안 다시 못 붙임
        tabu[edge(c, e)] = it + tenure
        apply_two_opt(tour, i, j)
        cur_len += best_delta
        if cur_len < best_len:
            best_len, best_tour = cur_len, list(tour)
            history.append((time.perf_counter() - start, best_len))

    return best_tour, best_len, history


def genetic_algorithm(dist, init_tour, time_limit, seed, pop_size=50,
                      mutation_rate=0.2, tournament_k=3, n_elite=2):
    """
    개체군(경로 여러 개)을 crossover(OX 추천) + mutation(swap 또는 inversion) 으로 진화시킵니다.
    - init_tour 를 개체 하나로 넣고, 나머지는 랜덤 경로로 채웁니다.
    - proposal pilot 과 같이 'local search 없는 GA' 로 구현해 주세요
      (local search 가 없어서 성능이 낮은 것 자체가 해석 포인트입니다).

    [구현 메모 - 팀원 B]
    선택      : tournament selection (k = 3)
    교배      : Order Crossover (OX)
    돌연변이  : inversion (구간 뒤집기), 확률 mutation_rate = 0.2
    엘리트    : 상위 n_elite = 2 개는 그대로 다음 세대로 (best 가 절대 나빠지지 않음 -> 결과 <= NN 보장)
    파라미터  : pop_size = 50, mutation_rate = 0.2, tournament_k = 3, n_elite = 2
    """
    rng = random.Random(seed)
    n = len(init_tour)
    start = time.perf_counter()

    pop = [list(init_tour)]
    for _ in range(pop_size - 1):
        t = list(range(n))
        rng.shuffle(t)
        pop.append(t)
    fit = [tour_length(t, dist) for t in pop]

    b = min(range(pop_size), key=lambda k: fit[k])
    best_tour, best_len = list(pop[b]), fit[b]
    history = [(0.0, best_len)]
    if n < 4:
        return best_tour, best_len, history

    def tournament():
        idx = min((rng.randrange(pop_size) for _ in range(tournament_k)), key=lambda k: fit[k])
        return pop[idx]

    def order_crossover(p1, p2):
        i, j = sorted(rng.sample(range(n), 2))
        child = [-1] * n
        child[i:j + 1] = p1[i:j + 1]
        used = set(p1[i:j + 1])
        pos = (j + 1) % n
        for k in range(n):                       # p2 를 j+1 부터 순서대로 훑으며 빈칸 채우기
            city = p2[(j + 1 + k) % n]
            if city not in used:
                child[pos] = city
                pos = (pos + 1) % n
        return child

    while time.perf_counter() - start < time_limit:
        order = sorted(range(pop_size), key=lambda k: fit[k])
        new_pop = [list(pop[k]) for k in order[:n_elite]]
        new_fit = [fit[k] for k in order[:n_elite]]
        while len(new_pop) < pop_size:
            child = order_crossover(tournament(), tournament())
            if rng.random() < mutation_rate:
                i, j = sorted(rng.sample(range(n), 2))
                child[i:j + 1] = reversed(child[i:j + 1])
            new_pop.append(child)
            new_fit.append(tour_length(child, dist))
        pop, fit = new_pop, new_fit

        b = min(range(pop_size), key=lambda k: fit[k])
        if fit[b] < best_len:
            best_len, best_tour = fit[b], list(pop[b])
            history.append((time.perf_counter() - start, best_len))

    return best_tour, best_len, history
