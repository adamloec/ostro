# Overhead on openai:gpt-5.4-nano replies

79 of 79 cases have replies from every framework; each time is over 20 replays. No network: a run's time is the framework's own.

## Time per run, by suite

| suite | framework | median ms | p90 ms | runs/s on one core |
|---|---|---|---|---|
| basics | ostro | 0.22 | 0.26 | 4,623 |
| basics | pydantic-ai | 3.81 | 5.14 | 262 |
| selection | ostro | 1.36 | 2.03 | 737 |
| selection | pydantic-ai | 31.26 | 33.61 | 32 |
| chains | ostro | 2.00 | 2.67 | 500 |
| chains | pydantic-ai | 43.70 | 54.94 | 23 |
| parallel | ostro | 1.65 | 2.35 | 607 |
| parallel | pydantic-ai | 37.40 | 56.28 | 27 |
| structured | ostro | 1.40 | 1.89 | 716 |
| structured | pydantic-ai | 35.44 | 106.88 | 28 |
| recovery | ostro | 1.38 | 2.09 | 724 |
| recovery | pydantic-ai | 31.58 | 38.35 | 32 |
| memory | ostro | 0.47 | 0.79 | 2,145 |
| memory | pydantic-ai | 6.55 | 8.75 | 153 |
| volume | ostro | 1.43 | 1.51 | 702 |
| volume | pydantic-ai | 32.82 | 33.55 | 30 |

## Time per run as history and tool results grow

| case | ostro ms | pydantic-ai ms |
|---|---|---|
| memory.locker_5 | 0.30 | 5.06 |
| memory.locker_20 | 0.35 | 5.56 |
| memory.locker_50 | 0.49 | 6.79 |
| memory.locker_100 | 0.79 | 8.70 |
| memory.sister_5 | 0.28 | 5.04 |
| memory.sister_20 | 0.34 | 5.34 |
| memory.sister_50 | 0.48 | 6.72 |
| memory.sister_100 | 0.77 | 8.73 |
| volume.doc_20k | 0.98 | 24.91 |
| volume.doc_60k | 1.00 | 24.32 |
| volume.doc_120k | 1.03 | 24.37 |
| volume.search_short | 1.44 | 33.12 |
| volume.search_full | 1.47 | 33.39 |
| volume.search_appendices | 1.51 | 33.45 |

## Throughput: chains.ben_arrival, each reply held back 0.50 s

| at once | framework | runs/s | cpu ms / run | seconds |
|---|---|---|---|---|
| 1 | ostro | 0.3 | 26.78 | 3.04 |
| 1 | pydantic-ai | 0.3 | 148.88 | 3.17 |
| 10 | ostro | 3.2 | 8.64 | 3.09 |
| 10 | pydantic-ai | 2.8 | 65.51 | 3.57 |
| 100 | ostro | 29.9 | 5.74 | 3.34 |
| 100 | pydantic-ai | 15.4 | 56.19 | 6.51 |
| 1000 | ostro | 259.6 | 3.07 | 3.85 |
| 1000 | pydantic-ai | 15.3 | 65.32 | 65.57 |
