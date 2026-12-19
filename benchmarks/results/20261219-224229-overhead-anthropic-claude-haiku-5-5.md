# Overhead on anthropic:claude-haiku-5-5 replies

79 of 79 cases have replies from every framework; each time is over 20 replays. No network: a run's time is the framework's own.

## Time per run, by suite

| suite | framework | median ms | p90 ms | runs/s on one core |
|---|---|---|---|---|
| basics | ostro | 0.18 | 0.19 | 5,593 |
| basics | pydantic-ai | 3.57 | 4.05 | 280 |
| selection | ostro | 5.70 | 6.59 | 176 |
| selection | pydantic-ai | 22.11 | 26.02 | 45 |
| chains | ostro | 6.34 | 7.31 | 158 |
| chains | pydantic-ai | 32.70 | 34.53 | 31 |
| parallel | ostro | 6.26 | 7.23 | 160 |
| parallel | pydantic-ai | 31.34 | 42.93 | 32 |
| structured | ostro | 5.91 | 6.90 | 169 |
| structured | pydantic-ai | 28.26 | 36.93 | 35 |
| recovery | ostro | 5.63 | 6.63 | 178 |
| recovery | pydantic-ai | 18.73 | 23.26 | 53 |
| memory | ostro | 0.39 | 0.69 | 2,534 |
| memory | pydantic-ai | 5.75 | 8.49 | 174 |
| volume | ostro | 17.42 | 52.72 | 57 |
| volume | pydantic-ai | 37.17 | 70.99 | 27 |

## Time per run as history and tool results grow

| case | ostro ms | pydantic-ai ms |
|---|---|---|
| memory.locker_5 | 0.21 | 4.03 |
| memory.locker_20 | 0.27 | 4.61 |
| memory.locker_50 | 0.40 | 5.96 |
| memory.locker_100 | 0.69 | 9.24 |
| memory.sister_5 | 0.21 | 4.17 |
| memory.sister_20 | 0.27 | 4.71 |
| memory.sister_50 | 0.40 | 5.97 |
| memory.sister_100 | 0.69 | 7.95 |
| volume.doc_20k | 6.92 | 19.65 |
| volume.doc_60k | 17.17 | 30.38 |
| volume.doc_120k | 51.52 | 64.20 |
| volume.search_short | 7.26 | 26.49 |
| volume.search_full | 17.59 | 37.73 |
| volume.search_appendices | 52.16 | 71.43 |

## Throughput: chains.ana_arrival, each reply held back 0.50 s

| at once | framework | runs/s | cpu ms / run | seconds |
|---|---|---|---|---|
| 1 | ostro | 0.4 | 21.54 | 2.53 |
| 1 | pydantic-ai | 0.4 | 112.85 | 2.63 |
| 10 | ostro | 3.9 | 15.05 | 2.58 |
| 10 | pydantic-ai | 3.4 | 53.93 | 2.90 |
| 100 | ostro | 31.3 | 12.68 | 3.19 |
| 100 | pydantic-ai | 23.4 | 32.73 | 4.28 |
| 1000 | ostro | 99.1 | 8.82 | 10.09 |
| 1000 | pydantic-ai | 23.8 | 41.77 | 41.95 |
