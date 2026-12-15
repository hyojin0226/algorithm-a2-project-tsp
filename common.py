"""
================================================================
파일   : common.py
목적   : 모든 알고리즘과 실험이 같이 쓰는 공통 함수 모음입니다.
         (데이터 읽기, 거리 계산, 경로 길이, 최적해 대비 gap 계산, 시간 측정)
담당   : PM (완성되었습니다. 수정하지 말아 주세요)
사용법 : 다른 파일에서 import 해서 씁니다.
           from common import load_instance, tour_length, gap_percent

           coords, dist = load_instance("berlin52")   # 데이터 읽기
           length = tour_length(tour, dist)           # 경로 길이
           gap = gap_percent(length, OPTIMA["berlin52"])  # 최적해 대비 몇 % 긴지
================================================================

[약속] 경로(tour)를 표현하는 방법
- tour 는 도시 번호(0 ~ n-1)를 방문 순서대로 담은 list 이고, 길이는 n 입니다.
- 마지막 도시에서 첫 도시로 돌아오는 간선은 자동으로 포함됩니다.
  (tour 끝에 시작 도시를 다시 넣지 않습니다)
  예: [0, 3, 1, 2]  ==  0 -> 3 -> 1 -> 2 -> 0
"""
import math
import os
import time

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# TSPLIB 공식 최적해 (gap 계산용 정답지입니다)
OPTIMA = {
    "burma14": 3323,
    "berlin52": 7542,
    "kroA100": 21282,
    "ch150": 6528,
    "a280": 2579,
}


# ----------------------------------------------------------------------
# 데이터 읽기
# ----------------------------------------------------------------------
def load_instance(name):
    """
    data/ 폴더의 TSPLIB .tsp 파일을 읽어서 (coords, dist) 를 돌려줍니다.
      coords : [(x, y), ...]          길이 n (그림 그릴 때 사용)
      dist   : n x n 정수 거리 행렬     dist[i][j] = i -> j 거리
    거리는 TSPLIB 공식 규칙(EUC_2D는 반올림, GEO는 지구 곡면 거리)대로 계산하므로
    OPTIMA 값과 정확히 비교할 수 있습니다.
    """
    path = os.path.join(DATA_DIR, name + ".tsp")
    coords, edge_type, reading = [], None, False
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line == "EOF":
                continue
            if line.startswith("EDGE_WEIGHT_TYPE"):
                edge_type = line.split(":")[1].strip()
            elif line.startswith("NODE_COORD_SECTION"):
                reading = True
            elif reading:
                _, x, y = line.split()[:3]
                coords.append((float(x), float(y)))

    if edge_type == "EUC_2D":
        dist_fn = _euc_2d
    elif edge_type == "GEO":
        dist_fn = _geo
    else:
        raise ValueError(f"지원하지 않는 EDGE_WEIGHT_TYPE 입니다: {edge_type}")

    n = len(coords)
    dist = [[0 if i == j else dist_fn(coords[i], coords[j]) for j in range(n)]
            for i in range(n)]
    return coords, dist


def _euc_2d(a, b):
    return int(math.hypot(a[0] - b[0], a[1] - b[1]) + 0.5)


def _geo_rad(v):
    deg = int(v)
    minutes = v - deg
    return math.pi * (deg + 5.0 * minutes / 3.0) / 180.0


def _geo(a, b):
    # TSPLIB 문서의 GEO 공식 그대로입니다 (x = 위도, y = 경도)
    R = 6378.388
    lat_a, lon_a = _geo_rad(a[0]), _geo_rad(a[1])
    lat_b, lon_b = _geo_rad(b[0]), _geo_rad(b[1])
    q1 = math.cos(lon_a - lon_b)
    q2 = math.cos(lat_a - lat_b)
    q3 = math.cos(lat_a + lat_b)
    return int(R * math.acos(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)) + 1.0)


def sub_instance(dist, k):
    """앞 k개 도시만 잘라낸 거리 행렬입니다 (실험 1에서 n을 늘려가며 쓸 때 사용)"""
    return [row[:k] for row in dist[:k]]


# ----------------------------------------------------------------------
# 경로 관련
# ----------------------------------------------------------------------
def tour_length(tour, dist):
    """순환 경로의 총 길이입니다 (마지막 -> 처음 간선 포함)"""
    return sum(dist[tour[i - 1]][tour[i]] for i in range(len(tour)))


def is_valid_tour(tour, n):
    """모든 도시를 정확히 한 번씩 방문하는지 확인합니다"""
    return len(tour) == n and sorted(tour) == list(range(n))


def gap_percent(length, optimum):
    """최적해 대비 몇 % 더 긴지 계산합니다"""
    return 100.0 * (length - optimum) / optimum


class Timer:
    """with Timer() as t: ...  블록이 끝나면 t.elapsed 에 걸린 시간(초)이 들어 있습니다"""

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
