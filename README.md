# How Much Shorter Can a Delivery Route Get? Comparing Eight TSP Algorithms for Logistics

> **Algorithms (DCCS309) · Team Project · Team A2**
> Chaewon Jung · Hyojin Lim · Hyunbin Kim

[![Presentation video](https://img.youtube.com/vi/gxYwUeb-q8w/hqdefault.jpg)](https://www.youtube.com/watch?v=gxYwUeb-q8w)

**Presentation video:** https://www.youtube.com/watch?v=gxYwUeb-q8w
**Live demo:** https://tsp-route-lab.netlify.app

---

## TL;DR

- Ordering the stops on a delivery route is the **Traveling Salesman Problem (TSP)**, which is NP-hard.
- We compared eight algorithms (Brute Force, Held-Karp, Nearest Neighbor, 2-opt, Simulated Annealing, Tabu Search, Genetic Algorithm, Ant Colony Optimization) on five TSPLIB maps under the **same starting route, the same time budget, and ten random seeds**.
- The exact methods we implemented hit a wall at **about 20 stops**. Held-Karp needed 7.03 s for 20 stops, and its memory exceeds a 16 GB laptop beyond about 26 stops.
- Metaheuristics reached a mean gap of **1–2%** over the five maps. **SA had the best average (1.20%)**; on 280 stops, **Tabu was the most stable (std 0.41)**.
- Our key finding: **whether a method is combined with local search matters more than which metaheuristic it is.**

---

## 1. The Problem: Route Length Is Delivery Cost

### 1.1 Why the TSP?

The last mile accounts for about 53% of total shipping cost [1]. Fuel and driver hours scale with distance, so delivering the same parcels on a shorter route cuts cost directly.

UPS's ORION system is a real-world example: it reorders each driver's stops every morning. UPS reports savings of about 100 million miles and 10 million gallons of fuel per year from optimizing stop order alone [2].

Delivery planning (the Vehicle Routing Problem, VRP) splits into two steps:

1. Assign stops to trucks.
2. **Order each truck's stops. ← This step is the TSP.**

### 1.2 Definition and Difficulty

| | |
|---|---|
| **Input** | n stops and the distance between every pair |
| **Rule** | Visit each stop exactly once, then return to the start |
| **Goal** | Minimize the total distance of the tour |

Unlike navigation's "A to B" shortest path, which is solvable in polynomial time, the TSP must order **every** stop, and it is NP-hard. The number of distinct tours grows as (n−1)!/2:

| Stops | 10 | 20 | 52 | 280 |
|---|---|---|---|---|
| Possible tours | 181,440 | 6×10¹⁶ | 8×10⁶⁵ | 3×10⁵⁶² |

At 280 stops, checking every tour is impossible. We need either **smarter exact methods** or **good-enough answers found quickly**.

### 1.3 Our Question and Evaluation Criteria

> **"Which algorithm gives short enough routes, fast enough?"**

- **Route quality:** `gap (%) = (our length − optimal) ÷ optimal × 100`. 0% means optimal; lower is better. Every map we use has a published optimum [3].
- **Planning time:** seconds needed to produce the route. Plans are rebuilt every day and whenever orders change, so speed matters.
- **Our yardstick:** a usable plan is **within 5% of optimal in 10 seconds or less**.

---

## 2. Solutions: Eight Algorithms

We chose the algorithms to form a progression from "exact but slow" to "fast and high-quality."

| | Naive | Sophisticated |
|---|---|---|
| **Exact** (always optimal, but slow) | Brute Force | Held-Karp DP |
| **Heuristic** (fast, but approximate) | Nearest Neighbor | **Simulated Annealing (core)** · Tabu · GA · ACO |

2-opt is the shared local-search move and our baseline. Tabu, GA and ACO test **whether SA's improvement is specific to SA**.

### 2.1 Exact Methods

**Brute Force** fixes the start stop and checks all (n−1)! orders of the remaining stops. It runs in O(n!), so each additional stop multiplies the running time by roughly n.

**Held-Karp (dynamic programming)** [4] defines a state as `(set of visited stops, last stop)`, encoded as a bitmask. It fills in the shortest cost of each state from small sets to large ones, so no partial route is computed twice.
- Time O(n²·2ⁿ), memory O(n·2ⁿ).
- Adding one stop multiplies time by (n+1)²·2ⁿ⁺¹ / (n²·2ⁿ) ≈ **2.2×** (at n = 20) and memory by **2×**.

### 2.2 A Greedy Heuristic and Local Search

**Nearest Neighbor (NN, greedy)** always moves to the closest unvisited stop. It is O(n²) and nearly instant, but its early greedy choices cannot be undone, which forces long jumps near the end of the tour.

**2-opt (local search)** [5] removes two edges and reconnects the tour the other way. It keeps only improvements and stops when none is left. It removes crossings well, but **because it only goes downhill, it stops at the first local optimum.**

### 2.3 Metaheuristics

| Algorithm | Core idea | Settings |
|---|---|---|
| **Simulated Annealing** [6] | Always accept improvements; accept a worse route with probability e^(−Δ/T); lower T over time | Starts from the NN route; random 2-opt moves; start temperature = average edge length, cooled to 1/1000 |
| **Tabu Search** [7] | Take the best non-forbidden move, even if it is worse; forbid re-adding recently removed edges | 10n random 2-opt candidates per step; tenure = max(10, n/10) |
| **Genetic Algorithm** [8] | Evolve a population of routes with crossover and mutation | Population 50 (NN route + 49 random), tournament k = 3, order crossover, reversal mutation 0.2, elite 2. **Built without local search on purpose** |
| **Ant Colony (ACO)** [9] | Ants build routes guided by pheromone and distance; shorter routes deposit more pheromone | 20 ants, α = 1, β = 3, evaporation 0.2; each round's best route is polished with 2-opt |

**Why set SA's start temperature to the average edge length?** A move that worsens the route by an average edge (Δ ≈ T) is accepted with probability e⁻¹ ≈ 37%. SA therefore explores broadly at first, and the acceptance rate falls toward 0% as it cools. The *Inside SA* tab of the live demo shows this drop from 37% to almost 0%.

---

## 3. Experimental Setup

To keep the comparison fair, every heuristic ran under the same conditions:

- **Same start:** every metaheuristic starts from the NN route.
- **Same time:** algorithms run for a time limit (1 / 3 / 5 / 7 / 10 s), not a fixed number of iterations.
- **Ten seeds:** randomness is fixed with `random.Random(seed)`; we report mean ± standard deviation.
- **Same machine:** all experiments ran in one batch on one computer, so running times are comparable.

| TSPLIB map [3] | Stops | Optimum | Description |
|---|---|---|---|
| burma14 | 14 | 3,323 | Real cities in Myanmar |
| berlin52 | 52 | 7,542 | Real locations in Berlin |
| kroA100 | 100 | 21,282 | Random benchmark |
| ch150 | 150 | 6,528 | Benchmark |
| a280 | 280 | 2,579 | Real circuit-board drilling |

| Experiment | Compared | Data | Question |
|---|---|---|---|
| 1. Limits of exact methods | Brute Force vs Held-Karp | First 6–20 cities of berlin52 | How fast does running time explode? |
| 2. Route quality | NN, 2-opt, SA, Tabu, GA, ACO | All five maps | Under equal conditions, who gets closest to optimal? |
| 3. Inside SA | SA with four cooling speeds | kroA100 | Why doesn't SA get stuck, and what if it cools too fast? |
| 4. Operations view | NN vs SA with multiple trucks | kroA100, a280 | How much driving does this save in dispatch? |

---

## 4. Results and Analysis

### 4.1 Experiment 1 — Exact Methods Hit a Wall Near 20 Stops

![Running time of exact algorithms](docs/images/web/03_exact_runtime.jpg)

*Figure 1. Running time on the first n cities of berlin52 (log scale). Both methods return the same optimal length for 6–11 stops.*

| Stops | Held-Karp states | Memory | Time |
|---|---|---|---|
| 20 | 1.0×10⁷ | 120 MB | **7.03 s (measured)** |
| 25 | 4.0×10⁸ | 4.8 GB | ≈ 6 min (est.) |
| 30 | 1.6×10¹⁰ | 187 GB | ≈ 4.5 h (est.) |
| 40 | 2.1×10¹³ | 257 TB | ≈ 11 months (est.) |
| 52 | 1.1×10¹⁷ | ≈ 1.4 billion GB | thousands of years (est.) |

*States = (n−1)·2ⁿ⁻¹ at 12 bytes each. Estimated times scale the measured 20-stop run by n²·2ⁿ.*

**Analysis.**
- Brute Force took 2.52 s for 11 stops. Since its time grows about n-fold per stop, 15 stops would take about 17 hours and 20 stops about 2,700 years.
- Held-Karp goes much further by eliminating repeated work, but **memory runs out before time does**: beyond about 26 stops it exceeds 16 GB of RAM.
- A real delivery day has 100+ stops, so **the DP-based exact methods we implemented** cannot plan it.

This conclusion applies only to Brute Force and Held-Karp. Branch-and-cut solvers such as Concorde have solved TSP instances with thousands of cities to optimality [10], and the published TSPLIB optima were verified by such methods. However, when a plan must be rebuilt within seconds every day and whenever orders change, fast heuristics are the practical choice.

### 4.2 Experiment 2 — Metaheuristics Reach 1–2%; GA Lags Behind

![Mean gap by problem size in the live demo](docs/images/web/05_gap_by_map_average.jpg)

*Figure 2. Mean gap by map. Stochastic methods show mean ± standard deviation over 10 seeds.*

| Mean gap (%) | burma14 | berlin52 | kroA100 | ch150 | a280 | **Mean of 5** |
|---|---|---|---|---|---|---|
| NN | 21.82 | 19.07 | 30.66 | 25.48 | 22.41 | 23.89 |
| 2-opt | 1.44 | 6.87 | 9.20 | 1.81 | 9.03 | 5.67 |
| **SA** | 0.00 ± 0.00 | 0.00 ± 0.00 | **0.64 ± 0.33** | 1.78 ± 0.82 | **3.59 ± 1.59** | **1.20** |
| Tabu | 0.00 ± 0.00 | 1.31 ± 2.27 | 1.33 ± 0.78 | 1.77 ± 0.53 | 4.13 ± 0.41 | 1.71 |
| GA | 0.00 ± 0.00 | 6.05 ± 1.57 | 6.28 ± 2.08 | 6.61 ± 2.13 | 9.80 ± 0.48 | 5.75 |
| ACO | 0.00 ± 0.00 | 0.00 ± 0.00 | 1.02 ± 0.53 | **1.05 ± 0.38** | 5.20 ± 0.77 | 1.45 |

**Analysis.**
- Every metaheuristic found the optimum (0%) on burma14, and **the gaps widen as the map grows**.
- The differences between SA, ACO and Tabu are **smaller than their standard deviations**. We therefore cannot claim SA is statistically the best. The accurate conclusion is: "all three reach 1–2%, and SA had the lowest average."
- On the same 100 stops, the difference is visible on the map. NN leaves long jumps and 12 crossings. 2-opt removes every crossing but leaves detours. SA produces a smooth tour close to optimal.

![Six algorithm routes on kroA100](docs/images/web/01_routes_kroA100.jpg)

*Figure 3. Six example routes on kroA100. The SA map shows one example run (2.27%); the 0.64% value is the mean over 10 seeds.*

### 4.3 Experiment 2 (Deep Dive) — Local Search Is What Really Matters

![Convergence of metaheuristics](docs/images/web/04_convergence_kroA100.jpg)

*Figure 4. Best gap so far over time on kroA100 (seed 0, same NN start).*

- **GA without local search** stalled at 7.2% after about 1 s, and on the 150- and 280-stop maps it was **worse than 2-opt alone** (a280: 9.80% vs 9.03%). Crossover and mutation can create new routes, but nothing polishes them.
- **ACO** scored about 22% without 2-opt in an early test. Polishing each round's best route with 2-opt brought it down to **5.2%** on a280.
- **Exception:** on ch150, 2-opt alone reached 1.81%, close to SA and Tabu. Depending on the map's structure, plain local search can be enough.

**Deduction:** a metaheuristic's performance depends more on **whether it is paired with a good local search** than on its search strategy. SA and Tabu satisfy this naturally because they use the 2-opt move itself as their search step.

### 4.4 Experiment 3 — Cooling Too Fast Traps SA

<p>
  <img src="docs/images/web/02_inside_sa.jpg" width="58%" alt="Inside SA live replay at 5 seconds">
  <img src="docs/images/exp3_cooling_speed.png" width="38%" alt="SA cooling speed vs quality">
</p>

*Figure 5. (Left) SA replay at 5.00 s on kroA100. Red stretches in the chart mark moments when the current route got longer. (Right) Gap on kroA100 by cooling speed (10 seeds, mean ± std).*

| Cooling speed | Too fast (frozen at 10%) | Fast (frozen at 30%) | **Matched (frozen at end)** | Too slow (still hot at end) |
|---|---|---|---|---|
| Mean gap | 2.21% | 1.71% | **0.61%** | 0.69% |

**Analysis.**
- 2-opt and SA differ in exactly one thing: **whether a worse route can be accepted.** In the left figure, SA deliberately lengthens the route early on, and that is how it gets below the point where 2-opt stops (9.2%).
- Cooled too fast, SA effectively behaves like 2-opt and gets stuck in the first local optimum, giving a **3.6× larger gap** (2.21% vs 0.61%).
- Cooled too slowly, SA is still exploring when time runs out and never settles, so it ends slightly worse. **Matching the cooling schedule to the time budget** is the key.

### 4.5 Experiment 4 — Same Trucks, 8–19% Less Driving

Total driving saved when each truck's stops are ordered by SA instead of NN, with the same truck assignment:

| Map | 10 stops / truck | 20 stops / truck | 40 stops / truck |
|---|---|---|---|
| kroA100 (99 stops) | 10 trucks · **−8.3%** | 5 trucks · **−17.8%** | 3 trucks · **−18.6%** |
| a280 (279 stops) | 28 trucks · **−7.7%** | 14 trucks · **−10.3%** | 7 trucks · **−8.6%** |

With few stops per truck, the NN route is already decent and leaves little to improve, which is why savings generally grow with more stops per truck. Without adding trucks or drivers, **reordering stops alone** reduces driving, which points in the same direction as the UPS ORION case in Section 1.1.

---

## 5. Trade-offs and Recommendations

### 5.1 Strengths and Weaknesses at a Glance

| Algorithm | Strength | Weakness |
|---|---|---|
| Brute Force | Always optimal, trivial to verify | n! growth: 15 stops ≈ 17 h |
| Held-Karp | Optimal, no repeated work | Each extra stop: time ×2.2, memory ×2 |
| Nearest Neighbor | Instant | About 22% longer than optimal |
| 2-opt | Fast local fix | Stuck at a local optimum |
| **SA** | **Best average gap** | Results vary between runs |
| Tabu | Most stable on 280 stops | Some runs stall in deep local optima (berlin52 std 2.27) |
| GA | Explores many routes in parallel | Weak without local search |
| ACO | Broad search plus 2-opt refinement; best on 150 stops | Slow on large maps |

### 5.2 Best Average vs Most Reliable

A plan runs once a day, so **the worst day** matters too. Results on a280 (280 stops), 10 runs each:

| Algorithm | Average | Worst day | Std |
|---|---|---|---|
| SA | **3.59%** | 5.86% | 1.59 |
| Tabu | 4.13% | **4.81%** | **0.41** |
| ACO + 2-opt | 5.20% | 6.51% | 0.77 |
| GA | 9.80% | 10.20% | 0.48 |

- **For the lowest long-run cost, use SA:** best average, but results swing.
- **For predictable quality every day, use Tabu:** best worst day and smallest spread.

![Worst run by map in the live demo](docs/images/web/06_gap_by_map_worst.jpg)

*Live demo: worst of 10 seeds per map. NN and 2-opt are deterministic.*

### 5.3 Which Algorithm for Which Situation

| Situation | Use | Why (our results) |
|---|---|---|
| 20 stops or fewer | Held-Karp | Guaranteed optimal; 7 s at 20 stops |
| Hundreds of stops, lowest cost | SA | 3.59% on 280 stops in 10 s |
| Same quality every day | Tabu | Worst day 4.81%, std 0.41 on 280 stops |
| Almost no time to plan | 2-opt | 0.05 s, up to about 9% longer |
| Avoid | NN alone, GA without local search | About 22% and 9.8% longer |

SA does not guarantee optimality, so when the instance is small enough for an exact method, Held-Karp's guarantee makes it the better choice.

---

## 6. Limitations and Future Work

- **Benchmark maps, not road networks.** We used straight-line (Euclidean) distances. On real roads, one-way streets can make A→B differ from B→A. With asymmetric distances, reversing a segment in 2-opt also changes that segment's cost, so other moves (e.g., Or-opt) or a symmetrized distance matrix would be needed.
- **Simplified operations.** We assumed one depot and equal parcels; capacity limits and delivery time windows are not modeled.
- **Python timings on one laptop.** Relative comparisons are fair because all algorithms ran in the same language on the same machine, but absolute times would be shorter in C++. Compute-heavy methods such as ACO may have been disadvantaged in Python.
- **Unequal tuning budgets.** SA, as the core method, was analyzed down to its cooling speed, while Tabu, GA and ACO used fixed parameters. A comparison with equal tuning budgets, and a memetic GA with 2-opt, are left for future work.

---

## 7. Repository Structure and Usage

### 7.1 Getting Started

```bash
# 1. Install the only dependency
pip install matplotlib

# 2. Verify the implementations (ready when the last line says "모두 통과!" / all passed)
python check.py

# 3. Run Experiments 1–3; tables (CSV) and plots (PNG) are saved to results/ (~25 min)
python run_all.py

# 4. Generate the SA animation GIF used in the presentation
python animate_sa.py
```

### 7.2 Structure

```
algorithm-a2-project-tsp/
├── README.md                  # This document
├── common.py                  # Shared helpers: data loading, tour length, gap
├── algorithms/
│   ├── exact.py               # Brute Force, Held-Karp
│   ├── heuristics.py          # Nearest Neighbor, 2-opt
│   ├── sa.py                  # Simulated Annealing
│   ├── metaheuristics.py      # Tabu Search, Genetic Algorithm
│   └── aco.py                 # Ant Colony Optimization
├── check.py                   # Automatic correctness checks
├── run_all.py                 # Runs Experiments 1–3, writes results/
├── animate_sa.py              # SA route-improvement animation
├── data/                      # Five TSPLIB instances (see data/README.md)
├── results/                   # Generated tables and plots
└── docs/images/               # Figures used in this README
```

`run_all.py` loads algorithms by function name, so any function that keeps its name and input/output format is included in the experiments without changing other code.

---

## References

1. Cascadia, via Statista (2024). Share of last-mile delivery in total shipping cost (2023).
2. Holland, C., Levis, J., Nuggehalli, R., Santilli, B., & Winters, J. (2017). UPS Optimizes Delivery Routes. *Interfaces*, 47(1), 8–23. See also the UPS press release on ORION (2016).
3. Reinelt, G. (1991). TSPLIB — A Traveling Salesman Problem Library. *ORSA Journal on Computing*, 3(4), 376–384. http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/
4. Held, M., & Karp, R. M. (1962). A Dynamic Programming Approach to Sequencing Problems. *Journal of the SIAM*, 10(1), 196–210.
5. Croes, G. A. (1958). A Method for Solving Traveling-Salesman Problems. *Operations Research*, 6(6), 791–812.
6. Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by Simulated Annealing. *Science*, 220(4598), 671–680.
7. Glover, F. (1989). Tabu Search — Part I. *ORSA Journal on Computing*, 1(3), 190–206.
8. Goldberg, D. E. (1989). *Genetic Algorithms in Search, Optimization, and Machine Learning*. Addison-Wesley.
9. Dorigo, M., & Gambardella, L. M. (1997). Ant Colony System: A Cooperative Learning Approach to the Traveling Salesman Problem. *IEEE Transactions on Evolutionary Computation*, 1(1), 53–66.
10. Applegate, D. L., Bixby, R. E., Chvátal, V., & Cook, W. J. (2006). *The Traveling Salesman Problem: A Computational Study*. Princeton University Press.

---

## Team A2

Chaewon Jung · Hyojin Lim · Hyunbin Kim — Algorithms (DCCS309), 2026
