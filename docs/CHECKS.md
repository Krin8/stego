# How we checked this code

The scores were made with research scripts that grew over many weeks and are hard to read.
For this repository the final pipeline was written again as short scripts. We ran the new code against the saved outputs of the old code:

| Step | Compared on | Result |
|---|---|---|
| 1 Prepare a patient | 2 calibration patients, from the CT file | identical, except 0.03% of the token numbers, which differ by at most 0.0005 |
| 2 Prepare a fold | fold 0 | identical |
| 3 Train the head | fold 1, training 1, from the start | every weight and threshold identical |
| 4 Starting groups | fold 1, training 1 | 96 guide groups identical; 384 groups match one to one, with small differences (0.34% of the body patches of two patients change group) |
| 5 Measure widths | fold 0, training 1 | identical |
| 6 Train the groups | fold 1, training 1, from the saved starting groups | identical |
| 7 Segment | fold 0, training 1, 2 patients | identical |
| 8 Draw | 1 patient, 26 million pixels | identical |
| 9a Names from labels | saved pixel counts, 4 versions, 5 folds, 256 and 64 groups | identical |
| 9b Names without labels | 5 folds, both rules | identical |
| 10 Vote and score | 25 calibration patients, both ways of naming | identical to the four stored decimals |
| Joining groups | 2 versions, 5 folds, into 128 and 64 groups | identical |
| K-means comparison | fold 0, all six versions, 1 or 2 patients, with the saved centres | identical |

K-means on this graphics chip does not repeat exactly: running step 4 twice with the same code gave differences as large as those in the table.
A complete new run from the CT files to the final scores was not made.
