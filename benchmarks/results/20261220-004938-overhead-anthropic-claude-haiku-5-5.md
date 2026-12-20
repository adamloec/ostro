# Overhead on anthropic:claude-haiku-5-5 replies

87 of 87 cases have replies from every framework; each time is over 20 replays. No network: a run's time is the framework's own.

## Time per run, by suite

| suite | framework | median ms | p90 ms | runs/s on one core |
|---|---|---|---|---|
| basics | ostro | 0.17 | 0.19 | 6,014 |
| basics | pydantic-ai | 3.72 | 4.58 | 269 |
| basics | pydantic-ai-tuned | 3.61 | 4.18 | 277 |
| selection | ostro | 0.73 | 1.09 | 1,364 |
| selection | pydantic-ai | 21.28 | 26.22 | 47 |
| selection | pydantic-ai-tuned | 21.28 | 26.09 | 47 |
| chains | ostro | 1.24 | 1.41 | 807 |
| chains | pydantic-ai | 31.39 | 32.88 | 32 |
| chains | pydantic-ai-tuned | 31.24 | 34.79 | 32 |
| parallel | ostro | 1.04 | 1.33 | 960 |
| parallel | pydantic-ai | 31.37 | 42.16 | 32 |
| parallel | pydantic-ai-tuned | 31.97 | 40.16 | 31 |
| structured | ostro | 0.81 | 1.15 | 1,231 |
| structured | pydantic-ai | 27.72 | 36.15 | 36 |
| structured | pydantic-ai-tuned | 22.79 | 29.96 | 44 |
| recovery | ostro | 0.57 | 0.82 | 1,741 |
| recovery | pydantic-ai | 18.04 | 22.60 | 55 |
| recovery | pydantic-ai-tuned | 18.18 | 22.73 | 55 |
| memory | ostro | 0.37 | 0.67 | 2,730 |
| memory | pydantic-ai | 5.42 | 8.28 | 185 |
| memory | pydantic-ai-tuned | 5.49 | 8.20 | 182 |
| volume | ostro | 0.87 | 0.96 | 1,148 |
| volume | pydantic-ai | 23.50 | 25.93 | 43 |
| volume | pydantic-ai-tuned | 23.11 | 25.18 | 43 |
| streaming | ostro | 0.78 | 2.25 | 1,288 |
| streaming | pydantic-ai | 23.36 | 75.42 | 43 |
| streaming | pydantic-ai-tuned | 22.62 | 75.82 | 44 |

## Time per run as history and tool results grow

| case | ostro ms | pydantic-ai ms | pydantic-ai-tuned ms |
|---|---|---|---|
| memory.locker_5 | 0.20 | 3.83 | 3.75 |
| memory.locker_20 | 0.25 | 4.42 | 4.35 |
| memory.locker_50 | 0.39 | 5.69 | 6.11 |
| memory.locker_100 | 0.67 | 8.31 | 8.22 |
| memory.sister_5 | 0.19 | 3.80 | 3.79 |
| memory.sister_20 | 0.26 | 4.41 | 4.36 |
| memory.sister_50 | 0.39 | 5.75 | 5.69 |
| memory.sister_100 | 0.66 | 7.92 | 8.10 |
| volume.doc_20k | 0.63 | 17.70 | 17.58 |
| volume.doc_60k | 0.61 | 19.70 | 18.21 |
| volume.doc_120k | 0.67 | 18.84 | 18.93 |
| volume.search_short | 0.91 | 24.21 | 23.84 |
| volume.search_full | 0.92 | 25.54 | 24.34 |
| volume.search_appendices | 0.95 | 24.71 | 24.95 |

## Throughput: chains.ana_arrival, each reply held back 0.50 s

| at once | framework | runs/s | cpu ms / run | seconds |
|---|---|---|---|---|
| 1 | ostro | 0.4 | 12.75 | 2.52 |
| 1 | pydantic-ai | 0.4 | 106.43 | 2.63 |
| 1 | pydantic-ai-tuned | 0.4 | 90.98 | 2.61 |
| 10 | ostro | 3.9 | 5.15 | 2.55 |
| 10 | pydantic-ai | 3.5 | 43.41 | 2.83 |
| 10 | pydantic-ai-tuned | 3.5 | 47.35 | 2.88 |
| 100 | ostro | 38.8 | 2.38 | 2.58 |
| 100 | pydantic-ai | 23.2 | 32.23 | 4.32 |
| 100 | pydantic-ai-tuned | 22.5 | 32.08 | 4.45 |
| 1000 | ostro | 335.4 | 1.68 | 2.98 |
| 1000 | pydantic-ai | 25.6 | 38.79 | 39.01 |
| 1000 | pydantic-ai-tuned | 25.7 | 38.65 | 38.88 |
