| seq | location | qa | frames | minutes | poses | stopped_pct | turning_pct | revisit_pct | novel_pct | prev_same_loc | overlap_prev_pct | overlap_any_earlier_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | GDC | yes | 8213 | 13.7 | dense_global | 12.4 | 4.3 | 4.0 | 85.5 |  |  |  |
| 1 | GDC | no | 8705 | 14.5 | dense_global | 10.9 | 6.8 | 6.5 | 85.2 | 0 | 53.3 | 53.3 |
| 2 | Guad | no | 16694 | 27.9 | dense_global | 6.3 | 3.5 | 4.9 | 91.6 |  |  | 21.7 |
| 3 | GDC | yes | 14724 | 24.5 | dense_global | 19.6 | 6.5 | 15.3 | 73.5 | 1 | 68.7 | 98.8 |
| 4 | GDC | yes | 8237 | 13.7 | dense_global | 14.6 | 6.4 | 5.5 | 83.3 | 3 | 97.8 | 100.0 |
| 5 | GDC | no | 7212 | 12.0 | dense_global | 7.5 | 2.1 | 2.6 | 91.0 | 4 | 53.1 | 100.0 |
| 6 | WCP | yes | 13583 | 22.6 | dense_global | 5.7 | 5.4 | 4.0 | 91.5 |  |  | 42.1 |
| 7 | Guad | no | 16191 | 27.0 | dense_global | 6.1 | 2.6 | 3.5 | 92.7 | 2 | 99.8 | 100.0 |
| 8 | UNB+Guad | no | 10209 | 17.0 | dense (unaligned) | 25.7 | 6.4 | 28.8 | 56.0 |  |  |  |
| 9 | WCP | no | 12290 | 20.5 | dense_global | 3.6 | 4.1 | 3.0 | 94.8 | 6 | 87.6 | 88.4 |
| 10 | WCP | no | 13315 | 22.2 | dense_global | 5.7 | 5.5 | 4.0 | 91.2 | 9 | 53.9 | 69.9 |
| 11 | WCP | no | 16490 | 27.5 | dense_global | 15.0 | 5.4 | 11.4 | 78.7 | 10 | 70.1 | 89.4 |
| 12 | Guad | no | 19688 | 32.8 | dense_global | 17.9 | 4.0 | 13.1 | 78.4 | 7 | 53.3 | 53.9 |
| 13 | WCP | no | 15395 | 25.7 | dense_global | 13.4 | 6.0 | 8.0 | 82.9 | 11 | 67.4 | 88.9 |
| 14 | Guad+UNB | no | 11987 | 20.0 | dense (unaligned) | 19.3 | 7.1 | 18.4 | 72.3 |  |  |  |
| 15 | Guad+UNB | no | 11339 | 18.9 | dense (unaligned) | 14.7 | 7.6 | 16.3 | 77.4 |  |  |  |
| 16 | Guad | yes | 17063 | 28.4 | dense_global | 9.8 | 2.8 | 3.7 | 88.6 | 12 | 62.9 | 100.0 |
| 17 | Guad | no | 19520 | 32.5 | dense_global | 13.8 | 4.9 | 7.8 | 82.6 | 16 | 68.4 | 90.7 |
| 18 | GDC | no | 8764 | 14.6 | dense_global | 17.8 | 6.2 | 12.9 | 78.1 | 5 | 54.7 | 99.9 |
| 19 | Guad+GDC | no | 14440 | 24.1 | dense_global | 19.7 | 4.6 | 6.8 | 77.5 | 18 | 13.4 | 34.7 |
| 21 | Guad | yes | 21530 | 35.9 | dense_global | 14.3 | 3.8 | 4.2 | 83.9 | 17 | 76.1 | 79.6 |
| 22 | WCP | yes | 15516 | 25.9 | dense_global | 12.6 | 5.8 | 12.1 | 80.2 | 13 | 97.2 | 99.9 |

Parameters: {'poses_dir': None, 'overview_dir': PosixPath('../overview'), 'seqs': '0-22', 'out': PosixPath('analysis/results/a'), 'window_frames': 10, 'stop_speed': 0.1, 'turn_rate': 20.0, 'revisit_radius': 3.0, 'revisit_heading': 45.0, 'revisit_gap': 60.0, 'novel_max_revisit': 0.5}
Missing poses: [20]
