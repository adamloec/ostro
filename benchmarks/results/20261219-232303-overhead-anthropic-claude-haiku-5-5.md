# Overhead on anthropic:claude-haiku-5-5 replies

79 of 79 cases have replies from every framework; each time is over 20 replays. No network: a run's time is the framework's own.

## Time per run, by suite

| suite | framework | median ms | p90 ms | runs/s on one core |
|---|---|---|---|---|
| basics | ostro | 0.17 | 0.21 | 5,764 |
| basics | pydantic-ai | 3.58 | 5.77 | 279 |
| selection | ostro | 0.77 | 0.97 | 1,300 |
| selection | pydantic-ai | 21.62 | 25.38 | 46 |
| chains | ostro | 1.25 | 1.40 | 797 |
| chains | pydantic-ai | 31.75 | 33.80 | 31 |
| parallel | ostro | 1.13 | 1.46 | 886 |
| parallel | pydantic-ai | 30.71 | 41.80 | 33 |
| structured | ostro | 0.83 | 1.18 | 1,203 |
| structured | pydantic-ai | 27.72 | 36.34 | 36 |
| recovery | ostro | 0.59 | 0.84 | 1,690 |
| recovery | pydantic-ai | 18.35 | 22.94 | 54 |
| memory | ostro | 0.39 | 0.69 | 2,538 |
| memory | pydantic-ai | 5.59 | 8.28 | 179 |
| volume | ostro | 0.91 | 0.97 | 1,101 |
| volume | pydantic-ai | 24.17 | 25.71 | 41 |

## Time per run as history and tool results grow

| case | ostro ms | pydantic-ai ms |
|---|---|---|
| memory.locker_5 | 0.21 | 3.88 |
| memory.locker_20 | 0.27 | 4.46 |
| memory.locker_50 | 0.40 | 5.79 |
| memory.locker_100 | 0.68 | 8.37 |
| memory.sister_5 | 0.20 | 3.79 |
| memory.sister_20 | 0.27 | 4.40 |
| memory.sister_50 | 0.40 | 5.75 |
| memory.sister_100 | 0.68 | 7.83 |
| volume.doc_20k | 0.64 | 18.55 |
| volume.doc_60k | 0.65 | 20.37 |
| volume.doc_120k | 0.69 | 19.67 |
| volume.search_short | 0.93 | 24.41 |
| volume.search_full | 0.95 | 25.28 |
| volume.search_appendices | 0.97 | 25.19 |

## Throughput: chains.ana_arrival, each reply held back 0.50 s

| at once | framework | runs/s | cpu ms / run | seconds |
|---|---|---|---|---|
| 1 | ostro | 0.4 | 14.18 | 2.52 |
| 1 | pydantic-ai | 0.4 | 107.56 | 2.63 |
| 10 | ostro | 3.9 | 6.43 | 2.55 |
| 10 | pydantic-ai | 3.5 | 49.05 | 2.84 |
| 100 | ostro | 38.8 | 2.54 | 2.58 |
| 100 | pydantic-ai | 23.1 | 32.46 | 4.33 |
| 1000 | ostro | 336.2 | 1.72 | 2.97 |
| 1000 | pydantic-ai | 25.6 | 39.01 | 39.00 |
