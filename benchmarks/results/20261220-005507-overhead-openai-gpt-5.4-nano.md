# Overhead on openai:gpt-5.4-nano replies

87 of 87 cases have replies from every framework; each time is over 20 replays. No network: a run's time is the framework's own.

## Time per run, by suite

| suite | framework | median ms | p90 ms | runs/s on one core |
|---|---|---|---|---|
| basics | ostro | 0.22 | 0.26 | 4,590 |
| basics | pydantic-ai | 3.98 | 4.88 | 251 |
| basics | pydantic-ai-tuned | 3.77 | 4.79 | 265 |
| selection | ostro | 1.37 | 1.81 | 728 |
| selection | pydantic-ai | 31.15 | 38.13 | 32 |
| selection | pydantic-ai-tuned | 30.70 | 32.88 | 33 |
| chains | ostro | 1.99 | 2.69 | 502 |
| chains | pydantic-ai | 43.30 | 54.95 | 23 |
| chains | pydantic-ai-tuned | 43.63 | 60.31 | 23 |
| parallel | ostro | 1.70 | 2.39 | 588 |
| parallel | pydantic-ai | 39.31 | 56.46 | 25 |
| parallel | pydantic-ai-tuned | 38.43 | 54.28 | 26 |
| structured | ostro | 1.41 | 1.90 | 710 |
| structured | pydantic-ai | 37.55 | 106.72 | 27 |
| structured | pydantic-ai-tuned | 32.14 | 40.02 | 31 |
| recovery | ostro | 1.40 | 2.07 | 714 |
| recovery | pydantic-ai | 31.68 | 39.97 | 32 |
| recovery | pydantic-ai-tuned | 31.80 | 39.22 | 31 |
| memory | ostro | 0.47 | 0.78 | 2,112 |
| memory | pydantic-ai | 6.68 | 8.54 | 150 |
| memory | pydantic-ai-tuned | 6.56 | 9.05 | 152 |
| volume | ostro | 1.42 | 1.56 | 704 |
| volume | pydantic-ai | 32.70 | 34.48 | 31 |
| volume | pydantic-ai-tuned | 32.86 | 38.46 | 30 |
| streaming | ostro | 5.00 | 8.74 | 200 |
| streaming | pydantic-ai | 152.09 | 235.19 | 7 |
| streaming | pydantic-ai-tuned | 149.36 | 255.04 | 7 |

## Time per run as history and tool results grow

| case | ostro ms | pydantic-ai ms | pydantic-ai-tuned ms |
|---|---|---|---|
| memory.locker_5 | 0.33 | 5.93 | 5.10 |
| memory.locker_20 | 0.35 | 5.66 | 6.22 |
| memory.locker_50 | 0.51 | 7.30 | 6.79 |
| memory.locker_100 | 0.78 | 8.54 | 9.17 |
| memory.sister_5 | 0.27 | 5.05 | 4.74 |
| memory.sister_20 | 0.34 | 5.32 | 5.25 |
| memory.sister_50 | 0.48 | 6.70 | 6.64 |
| memory.sister_100 | 0.77 | 8.52 | 8.41 |
| volume.doc_20k | 0.98 | 24.20 | 24.32 |
| volume.doc_60k | 1.01 | 24.14 | 24.13 |
| volume.doc_120k | 1.04 | 24.86 | 24.18 |
| volume.search_short | 1.43 | 33.41 | 34.37 |
| volume.search_full | 1.54 | 33.45 | 37.03 |
| volume.search_appendices | 1.53 | 33.80 | 34.85 |

## Throughput: chains.ben_arrival, each reply held back 0.50 s

| at once | framework | runs/s | cpu ms / run | seconds |
|---|---|---|---|---|
| 1 | ostro | 0.3 | 22.90 | 3.03 |
| 1 | pydantic-ai | 0.3 | 143.69 | 3.16 |
| 1 | pydantic-ai-tuned | 0.3 | 141.51 | 3.16 |
| 10 | ostro | 3.3 | 9.97 | 3.05 |
| 10 | pydantic-ai | 2.9 | 73.35 | 3.50 |
| 10 | pydantic-ai-tuned | 2.8 | 61.78 | 3.53 |
| 100 | ostro | 31.2 | 4.39 | 3.20 |
| 100 | pydantic-ai | 16.5 | 51.60 | 6.07 |
| 100 | pydantic-ai-tuned | 16.2 | 52.20 | 6.17 |
| 1000 | ostro | 221.8 | 3.22 | 4.51 |
| 1000 | pydantic-ai | 15.4 | 64.61 | 64.85 |
| 1000 | pydantic-ai-tuned | 15.0 | 66.48 | 66.75 |
