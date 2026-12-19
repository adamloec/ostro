# Overhead on openai:gpt-5.4-nano replies

79 of 79 cases have replies from every framework; each time is over 20 replays. No network: a run's time is the framework's own.

## Time per run, by suite

| suite | framework | median ms | p90 ms | runs/s on one core |
|---|---|---|---|---|
| basics | ostro | 0.22 | 0.26 | 4,591 |
| basics | pydantic-ai | 3.78 | 4.88 | 264 |
| selection | ostro | 6.52 | 8.14 | 153 |
| selection | pydantic-ai | 31.20 | 35.39 | 32 |
| chains | ostro | 7.45 | 8.84 | 134 |
| chains | pydantic-ai | 45.64 | 57.09 | 22 |
| parallel | ostro | 6.95 | 7.94 | 144 |
| parallel | pydantic-ai | 37.51 | 56.56 | 27 |
| structured | ostro | 6.64 | 7.84 | 151 |
| structured | pydantic-ai | 35.46 | 106.80 | 28 |
| recovery | ostro | 6.42 | 7.44 | 156 |
| recovery | pydantic-ai | 31.71 | 38.70 | 32 |
| memory | ostro | 0.48 | 0.79 | 2,086 |
| memory | pydantic-ai | 6.76 | 8.61 | 148 |
| volume | ostro | 17.99 | 53.80 | 56 |
| volume | pydantic-ai | 44.63 | 80.07 | 22 |

## Time per run as history and tool results grow

| case | ostro ms | pydantic-ai ms |
|---|---|---|
| memory.locker_5 | 0.28 | 5.61 |
| memory.locker_20 | 0.38 | 7.00 |
| memory.locker_50 | 0.53 | 7.00 |
| memory.locker_100 | 0.79 | 8.61 |
| memory.sister_5 | 0.28 | 5.06 |
| memory.sister_20 | 0.35 | 5.34 |
| memory.sister_50 | 0.49 | 6.75 |
| memory.sister_100 | 0.79 | 8.46 |
| volume.doc_20k | 7.30 | 25.71 |
| volume.doc_60k | 17.55 | 35.49 |
| volume.doc_120k | 52.89 | 68.81 |
| volume.search_short | 7.80 | 34.73 |
| volume.search_full | 18.24 | 45.00 |
| volume.search_appendices | 53.41 | 80.73 |

## Throughput: chains.ben_arrival, each reply held back 0.50 s

| at once | framework | runs/s | cpu ms / run | seconds |
|---|---|---|---|---|
| 1 | ostro | 0.3 | 29.13 | 3.04 |
| 1 | pydantic-ai | 0.3 | 153.45 | 3.17 |
| 10 | ostro | 3.3 | 16.97 | 3.07 |
| 10 | pydantic-ai | 2.8 | 80.31 | 3.58 |
| 100 | ostro | 27.7 | 14.17 | 3.61 |
| 100 | pydantic-ai | 16.5 | 52.61 | 6.04 |
| 1000 | ostro | 91.9 | 9.63 | 10.89 |
| 1000 | pydantic-ai | 14.5 | 68.75 | 69.00 |
