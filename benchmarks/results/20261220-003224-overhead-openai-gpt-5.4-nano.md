# Overhead on openai:gpt-5.4-nano replies

87 of 87 cases have replies from every framework; each time is over 20 replays. No network: a run's time is the framework's own.

## Time per run, by suite

| suite | framework | median ms | p90 ms | runs/s on one core |
|---|---|---|---|---|
| basics | ostro | 0.21 | 0.25 | 4,733 |
| basics | pydantic-ai | 3.77 | 4.95 | 265 |
| selection | ostro | 1.36 | 1.87 | 736 |
| selection | pydantic-ai | 30.85 | 34.86 | 32 |
| chains | ostro | 1.99 | 2.75 | 503 |
| chains | pydantic-ai | 42.90 | 55.04 | 23 |
| parallel | ostro | 1.67 | 2.33 | 600 |
| parallel | pydantic-ai | 37.35 | 56.24 | 27 |
| structured | ostro | 1.40 | 1.98 | 715 |
| structured | pydantic-ai | 35.56 | 106.37 | 28 |
| recovery | ostro | 1.38 | 2.05 | 722 |
| recovery | pydantic-ai | 31.10 | 38.39 | 32 |
| memory | ostro | 0.47 | 0.78 | 2,145 |
| memory | pydantic-ai | 6.52 | 8.75 | 153 |
| volume | ostro | 1.37 | 1.51 | 729 |
| volume | pydantic-ai | 32.37 | 33.44 | 31 |
| streaming | ostro | 4.96 | 8.73 | 202 |
| streaming | pydantic-ai | 149.95 | 234.82 | 7 |

## Time per run as history and tool results grow

| case | ostro ms | pydantic-ai ms |
|---|---|---|
| memory.locker_5 | 0.28 | 5.21 |
| memory.locker_20 | 0.35 | 5.79 |
| memory.locker_50 | 0.48 | 6.56 |
| memory.locker_100 | 0.78 | 8.70 |
| memory.sister_5 | 0.27 | 5.00 |
| memory.sister_20 | 0.36 | 5.76 |
| memory.sister_50 | 0.48 | 6.73 |
| memory.sister_100 | 0.77 | 8.57 |
| volume.doc_20k | 0.97 | 23.91 |
| volume.doc_60k | 1.01 | 23.88 |
| volume.doc_120k | 1.04 | 24.55 |
| volume.search_short | 1.45 | 32.90 |
| volume.search_full | 1.50 | 33.00 |
| volume.search_appendices | 1.49 | 33.23 |

## Throughput: chains.ben_arrival, each reply held back 0.50 s

| at once | framework | runs/s | cpu ms / run | seconds |
|---|---|---|---|---|
| 1 | ostro | 0.3 | 23.78 | 3.04 |
| 1 | pydantic-ai | 0.3 | 143.89 | 3.16 |
| 10 | ostro | 3.2 | 9.09 | 3.08 |
| 10 | pydantic-ai | 2.8 | 62.80 | 3.54 |
| 100 | ostro | 30.8 | 4.70 | 3.24 |
| 100 | pydantic-ai | 15.6 | 55.30 | 6.42 |
| 1000 | ostro | 249.4 | 3.14 | 4.01 |
| 1000 | pydantic-ai | 14.4 | 68.83 | 69.22 |
