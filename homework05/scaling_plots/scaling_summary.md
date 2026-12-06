| Configuration | Cores | Runs | Vec Bcast | Mat Scatter | Res Reduce | Communication | COO SpMV | Parallel total | Comm share % | Ideal SpMV | SpMV efficiency % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 node, 4 ranks x 1 thread | 4 | 3 | 16.1 | 10.1 | 1.0 | 30.4 | 8.6 | 39.3 | 77 | 8.58 | 100.0 |
| 1 node, 1 rank x 28 threads | 28 | 3 | 0.0 | 0.1 | 0.1 | 0.2 | 49.8 | 50.3 | 0 | 1.23 | 2.5 |
| 2 nodes, 1 rank x 28 threads | 56 | 3 | 18.0 | 20.4 | 0.7 | 41.7 | 64.3 | 101.3 | 42 | 0.61 | 1.0 |
| 3 nodes, 1 rank x 28 threads | 84 | 3 | 27.4 | 28.9 | 2.9 | 57.1 | 33.1 | 91.5 | 63 | 0.41 | 1.2 |
| 4 nodes, 1 rank x 28 threads | 112 | 3 | 13.6 | 25.4 | 2.4 | 41.3 | 10.6 | 52.0 | 79 | 0.31 | 2.9 |

Times in ms, medians over the runs, all measured on rank 0. Communication = Vec Bcast + Mat Scatter + Res Reduce. Parallel total = communication + lock init + COO SpMV. Ideal SpMV = rank 0's non-zeros at the one thread rate times the threads. SpMV efficiency = ideal / measured.
