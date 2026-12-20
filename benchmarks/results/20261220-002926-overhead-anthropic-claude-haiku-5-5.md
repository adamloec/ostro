# Overhead on anthropic:claude-haiku-5-5 replies

87 of 87 cases have replies from every framework; each time is over 20 replays. No network: a run's time is the framework's own.

## Time per run, by suite

| suite | framework | median ms | p90 ms | runs/s on one core |
|---|---|---|---|---|
| basics | ostro | 0.18 | 0.20 | 5,535 |
| basics | pydantic-ai | 4.08 | 4.77 | 245 |
| selection | ostro | 0.79 | 0.91 | 1,274 |
| selection | pydantic-ai | 22.15 | 25.66 | 45 |
| chains | ostro | 1.21 | 1.36 | 823 |
| chains | pydantic-ai | 32.10 | 32.92 | 31 |
| parallel | ostro | 1.09 | 1.38 | 915 |
| parallel | pydantic-ai | 30.43 | 41.37 | 33 |
| structured | ostro | 0.82 | 1.19 | 1,223 |
| structured | pydantic-ai | 27.67 | 36.50 | 36 |
| recovery | ostro | 0.58 | 0.81 | 1,736 |
| recovery | pydantic-ai | 18.44 | 23.09 | 54 |
| memory | ostro | 0.37 | 0.67 | 2,738 |
| memory | pydantic-ai | 5.55 | 8.28 | 180 |
| volume | ostro | 0.88 | 0.97 | 1,139 |
| volume | pydantic-ai | 24.63 | 27.73 | 41 |
| streaming | ostro | 0.79 | 2.23 | 1,261 |
| streaming | pydantic-ai | 22.99 | 77.94 | 43 |

## Time per run as history and tool results grow

| case | ostro ms | pydantic-ai ms |
|---|---|---|
| memory.locker_5 | 0.19 | 3.86 |
| memory.locker_20 | 0.25 | 4.43 |
| memory.locker_50 | 0.39 | 5.74 |
| memory.locker_100 | 0.66 | 8.36 |
| memory.sister_5 | 0.20 | 3.85 |
| memory.sister_20 | 0.25 | 4.40 |
| memory.sister_50 | 0.39 | 5.71 |
| memory.sister_100 | 0.67 | 7.79 |
| volume.doc_20k | 0.63 | 17.85 |
| volume.doc_60k | 0.80 | 19.28 |
| volume.doc_120k | 0.67 | 19.45 |
| volume.search_short | 0.89 | 25.57 |
| volume.search_full | 0.94 | 25.61 |
| volume.search_appendices | 0.95 | 27.12 |

## Throughput: chains.ana_arrival, each reply held back 0.50 s

| at once | framework | runs/s | cpu ms / run | seconds |
|---|---|---|---|---|
| 1 | ostro | 0.4 | 9.13 | 2.52 |
| 1 | pydantic-ai | 0.4 | 100.14 | 2.62 |
| 10 | ostro | 3.9 | 5.15 | 2.54 |
| 10 | pydantic-ai | 3.5 | 42.48 | 2.84 |
| 100 | ostro | 38.8 | 2.26 | 2.58 |
| 100 | pydantic-ai | 23.0 | 32.33 | 4.35 |
| 1000 | ostro | 338.2 | 1.66 | 2.96 |
| 1000 | pydantic-ai | 26.6 | 37.59 | 37.59 |
