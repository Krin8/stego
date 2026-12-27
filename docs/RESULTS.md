# Results

All numbers are IoU (0 to 100) at full resolution on every third slice. "Mean of 4" is the average of liver, spleen, right and left kidney per patient, then over patients.
How the versions are made is in [METHOD.md](METHOD.md), what the numbers cannot show is in [LIMITS.md](LIMITS.md).
Every version with every way of naming is in [`results/`](../results).

## 103 evaluation patients: the main result

Scored once, after the method, the groups, the names and the comparisons were fixed.

### Names without labels

| Version | Liver | Spleen | Right kidney | Left kidney | Mean of 4 |
|---|---|---|---|---|---|
| **STEGO, vote of three** | 73.7 | 72.7 | 68.9 | 67.6 | 70.7 |
| STEGO, one training (average of three) | 69.5 | 66.8 | 65.9 | 65.7 | 67.0 |
| STEGO, training 1 | 70.5 | 73.1 | 67.5 | 65.9 | 69.2 |
| STEGO, training 2 | 68.4 | 71.4 | 62.4 | 65.1 | 66.8 |
| STEGO, training 3 | 69.5 | 56.0 | 67.8 | 66.1 | 64.9 |
| K-means + 3D formula, new inputs, vote of three | 68.9 | 66.4 | 57.4 | 42.2 | 58.7 |
| K-means + 3D formula, stronger position, body map, adapting, vote of three | 68.2 | 64.3 | 60.3 | 45.5 | 59.6 |
| K-means + 3D formula, new inputs, one start (average of three) | 66.4 | 57.9 | 56.7 | 44.7 | 56.4 |
| Plain K-means, 384 groups | 61.9 | 54.4 | 47.4 | 40.9 | 51.1 |

K-means may use the naming rule that suits it better ("sure groups first" for the first three K-means rows).

### Names from labels of other patients

| Version | Liver | Spleen | Right kidney | Left kidney | Mean of 4 |
|---|---|---|---|---|---|
| **STEGO, vote of three** | 81.0 | 73.1 | 67.7 | 67.6 | 72.4 |
| STEGO, one training (average of three) | 79.6 | 72.6 | 66.3 | 66.0 | 71.1 |
| STEGO, training 1 | 79.5 | 72.7 | 67.2 | 66.3 | 71.4 |
| STEGO, training 2 | 78.9 | 73.0 | 65.2 | 65.7 | 70.7 |
| STEGO, training 3 | 80.4 | 72.1 | 66.3 | 65.9 | 71.2 |
| K-means + 3D formula, new inputs, start 1 | 76.3 | 66.7 | 61.9 | 57.9 | 65.7 |
| K-means + 3D formula, new inputs, vote of three | 76.9 | 66.7 | 60.6 | 58.1 | 65.6 |
| Plain K-means, 384 groups | 73.8 | 56.5 | 55.7 | 52.4 | 59.6 |
| Plain K-means, 256 groups | 73.1 | 54.9 | 47.3 | 50.4 | 56.4 |
| Plain K-means, 96 groups | 72.6 | 61.6 | 7.9 | 28.0 | 42.5 |

### How large is the lead?

| Comparison, mean of 4 | Lead | 99% interval | Patients better / worse |
|---|---|---|---|
| Vote of three, no labels, against the K-means version that was best on the 25 patients (58.7) | **+12.0** | 9.3 to 14.9 | 97 / 6 |
| The same against the K-means version that is best on the 103 (59.6) | +11.1 | 9.1 to 13.2 | 98 / 5 |
| Vote of three, names from labels, against the best K-means version (65.7) | **+6.7** | 5.0 to 8.4 | 88 / 15 |
| One training, no labels, against one K-means start (57.8) | +9.2 | 6.7 to 11.9 | 90 / 13 |
| One training, names from labels, against one K-means start (65.7) | +5.4 | 3.9 to 7.0 | 87 / 16 |

Per organ, vote of three against the K-means version fixed beforehand:

| | Liver | Spleen | Right kidney | Left kidney |
|---|---|---|---|---|
| No labels | +4.8 (1.9 to 7.5) | +6.3 (3.6 to 8.6) | +11.6 (6.6 to 17.3) | +25.4 (19.2 to 31.9) |
| Names from labels | +4.7 (3.0 to 6.6) | +6.4 (3.8 to 8.8) | +5.8 (1.3 to 9.9) | +9.7 (6.7 to 12.6) |

The large lead for the left kidney without labels comes partly from naming: K-means' left kidney groups often get a wrong name.
Training 3 lost the spleen of one fold when naming without labels, therefore 56.0. The vote repairs it.

## 25 calibration patients

The method was chosen on these patients, so these scores are too optimistic.

| Version | Liver | Spleen | Right kidney | Left kidney | Mean of 4 |
|---|---|---|---|---|---|
| **STEGO, vote of three** | 71.7 | 73.6 | 69.8 | 70.8 | 71.6 |
| STEGO, one training (average of three) | 67.6 | 66.7 | 68.5 | 70.0 | 68.3 |
| K-means + 3D formula, new inputs, vote of three | 66.2 | 66.9 | 62.2 | 50.7 | 61.6 |

With names from labels:

| Version | Liver | Spleen | Right kidney | Left kidney | Mean of 4 |
|---|---|---|---|---|---|
| **STEGO, vote of three** | 78.7 | 73.1 | 65.3 | 73.2 | 72.8 |
| STEGO, one training (average of three) | 77.6 | 72.2 | 63.7 | 71.6 | 71.4 |
| K-means + 3D formula, new inputs, start 1 | 74.4 | 66.7 | 63.1 | 62.0 | 66.7 |

## Side test: fewer groups

384 groups may look like many. Here the finished 384 groups are joined into fewer, larger groups without labels, then named again.
**This test was planned and run after the main result was known.** 384 groups stays the main setting; nothing was chosen from these tables. The labels of the 103 patients were opened a second time for it.

"Best K-means" is the K-means version that scored highest on the 25 patients at that number of groups. It was fixed before the 103 were scored.

### 103 evaluation patients, names without labels

| Groups | STEGO, vote of three | STEGO, one training | Best K-means | Lead of the vote (99% interval) |
|---|---|---|---|---|
| 384 | 70.7 | 67.0 | 58.7 | +12.0 (9.3 to 14.9) |
| 256 | 69.2 | 65.7 | 56.5 | +12.8 (10.2 to 15.5) |
| 192 | 66.5 | 61.5 | 56.6 | +9.9 (7.7 to 12.3) |
| 128 | 59.3 | 56.3 | 55.1 | +4.2 (2.6 to 5.8) |
| 96 | 47.0 | 46.0 | 52.9 | -5.9 (-8.9 to -3.0) |
| 64 | 45.2 | 42.2 | 43.3 | +1.9 (-0.4 to 4.2) |
| 32 | 20.0 | 20.5 | 24.9 | -4.9 (-6.3 to -3.5) |

### 103 evaluation patients, names from labels

| Groups | STEGO, vote of three | STEGO, one training | Best K-means | Lead of the vote (99% interval) |
|---|---|---|---|---|
| 384 | 72.4 | 71.1 | 65.7 | +6.7 (5.0 to 8.4) |
| 256 | 71.7 | 70.0 | 61.3 | +10.3 (8.3 to 12.5) |
| 192 | 69.9 | 66.2 | 60.5 | +9.4 (7.2 to 11.7) |
| 128 | 61.4 | 60.4 | 56.5 | +4.8 (1.8 to 7.8) |
| 96 | 52.2 | 51.0 | 56.3 | -4.1 (-7.7 to -0.3) |
| 64 | 47.6 | 46.1 | 50.1 | -2.6 (-5.8 to 0.6) |
| 32 | 35.1 | 33.5 | 32.0 | +3.1 (1.5 to 4.6) |

### 25 calibration patients, names without labels

| Groups | STEGO, vote of three | STEGO, one training | Best K-means | Lead of the vote (99% interval) |
|---|---|---|---|---|
| 384 | 71.6 | 68.3 | 61.6 | +9.9 (5.9 to 14.8) |
| 256 | 72.0 | 67.6 | 59.2 | +12.8 (8.0 to 18.8) |
| 192 | 69.4 | 64.8 | 59.6 | +9.8 (5.6 to 15.3) |
| 128 | 60.7 | 58.2 | 57.4 | +3.2 (-0.0 to 6.0) |
| 96 | 49.7 | 49.0 | 54.9 | -5.2 (-11.0 to 0.2) |
| 64 | 48.2 | 45.7 | 47.2 | +1.0 (-2.9 to 4.4) |
| 32 | 19.5 | 19.9 | 26.9 | -7.4 (-10.2 to -4.8) |

### 25 calibration patients, names from labels

| Groups | STEGO, vote of three | STEGO, one training | Best K-means | Lead of the vote (99% interval) |
|---|---|---|---|---|
| 384 | 72.8 | 71.4 | 66.7 | +6.1 (3.1 to 8.7) |
| 256 | 72.4 | 71.2 | 62.9 | +9.5 (5.0 to 14.4) |
| 192 | 71.3 | 69.0 | 62.1 | +9.2 (5.0 to 14.5) |
| 128 | 62.4 | 61.8 | 59.6 | +2.8 (-4.3 to 8.6) |
| 96 | 54.3 | 53.3 | 57.9 | -3.6 (-9.0 to 2.3) |
| 64 | 50.1 | 49.4 | 47.9 | +2.2 (-4.9 to 9.8) |
| 32 | 32.7 | 31.8 | 31.1 | +1.6 (-1.4 to 4.6) |

