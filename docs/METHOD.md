# The method in detail

Each step starts with *what it does in plain words*, followed by the exact settings. The script that does it is named in brackets.
"**Own choice**" marks a number we picked ourselves, without a published source or a systematic search.
"Label-free" means that no organ mask and no text was read in that step.

| Step | What it does | Organ labels used? |
|---|---|---|
| 1–3 | Data, slices, frozen BiomedCLIP tokens | no |
| 4–6 | STEGO head: inputs, network, training | no |
| 7–8 | 384 groups and training of the groups | no |
| 9–11 | 3D formula, body map, adapting to the patient | no |
| 12 | Drawing the full-size map | no |
| 13a | Names from labels | **yes**: calibration patients of the other four folds |
| 13b | Names without labels | no labels are read (but see [LIMITS.md](LIMITS.md): the rules were developed on the 25) |
| 14 | Vote of three trainings, largest piece | no |
| 16 | Scoring | **yes** |

## 1. Data and folds
*We cut the patients into five parts. Each part is segmented by models that never saw it.*

- AMOS22, CT scans only, 512 x 512 pixels. Development set: 128 patients = 25 calibration + 103 evaluation patients.
- Five folds. For each fold every model is trained on the images of the other four folds (102 or 103 patients) and applied only to the patients of its own fold. Evaluation patients per fold: 21, 21, 20, 20, 21.
- The images (never the labels) of evaluation patients are therefore used in training by the *other* folds.
- The 80 locked test patients were not used for this method. An older method of this project was scored on them once.
- The AMOS MRI scans and 92 CT scans with another image size were not used for this method or these results.

## 2. Images
*Every CT slice is brought to the same brightness scale and cropped to the body. (`1_prepare/prepare_patient.py`)*

- Orientation is taken from the image header, without resampling. Every third axial slice is used (**own choice**).
- Brightness window -150 to 250 HU, scaled to 0–1 and stored as 16-bit.
- Body box: largest connected area above 0.05 in the windowed slice, holes filled, square box 10% larger than its longer side. The box is resized to 448 x 448 (bilinear, antialiased).

## 3. Frozen BiomedCLIP tokens
*A ready-made medical image network describes each small square of a slice with 768 numbers. We never change this network. (`1_prepare/prepare_patient.py`)*

- BiomedCLIP ViT-B/16 (PubMedBERT_256-vit_base_patch16_224), image part only, never trained. The text part is not used.
- The 448 x 448 slice gives 28 x 28 patches with 768 numbers each, scaled to length 1.
- A patch belongs to the body if its centre lies in the body mask (HU > -500, opened with a disk of radius 5 pixels, largest piece, holes filled).
- Position (x, y) is measured from the body's outline (0–1). Millimetre positions come from the header's voxel size.

## 4. Inputs of the STEGO head: 3,862 + 512 + 16 = 4,390 numbers per patch
*Our small network, the head, sees a patch together with its surroundings: the slices above and below, the patches around it, its place in the body and its brightness. (`1_prepare/prepare_fold.py`, `shared/head.py`)*

| Input | Numbers |
|---|---|
| Tokens of the same patch in five neighbouring kept slices (-2 to +2, ends repeated) | 5 x 768 = 3,840 |
| Position x, y in the body | 2 |
| Mean, SD, 10th and 90th percentile of the patch's brightness in the same five slices | 5 x 4 = 20 |
| Tokens of the 8 surrounding patches in the slice, each reduced to 64 numbers | 8 x 64 = 512 |
| Mean brightness on a 4 x 4 grid inside the patch | 16 |

- The 64 directions are the main directions (PCA) of the frozen tokens of up to 2,000 body patches per training patient of the fold. 64 is an **own choice**. At the image border the nearest patch is repeated.
- Brightness summaries are standardised with mean and SD of 20,000 training body patches; the 4 x 4 grid uses the mean and SD of the patch-mean input.

## 5. Network
*The head adds a learned correction to the frozen description. Before training the correction is zero. (`shared/head.py`)*

`code = normalise(T + R(x))`, where T is the frozen token of the patch's own slice and
`R = dropout 0.1 -> linear 4,390 to 768 -> ReLU -> linear 768 to 768`.
The last layer starts at zero, so before training the code equals the frozen token (we checked this).
The code has 768 numbers.

## 6. Training the head
*We look at pairs of patches. Pairs that look alike and lie close together are pulled together. Pairs that look different are pushed apart. A visible edge between two similar patches is a sign of two different organs, so these are pushed apart too. (`2_train/train_head.py`)*

One training sample is 256 random body patches from one slice and its two nearest kept slices. For patches i and j:
- `A_ij` = cosine of their frozen tokens, averaged over five slices with weights 1, 2, 3, 2, 1. `S_ij` = cosine of their codes.
- `d_ij` = distance in mm. `E_ij` = strongest brightness edge on the straight line between them (Gaussian gradient, sigma 2 pixels, 17 points). `B_ij` = difference of their mean brightness.
- `near` = at most 40 mm apart.

**Thresholds, set per fold and start without labels** from 200 random training samples:
| Threshold | Rule | Values found (15 trainings) |
|---|---|---|
| b | 80th percentile of A | 0.850–0.860 |
| E_low / E_high | 30th / 70th percentile of E over near pairs | 0.037–0.041 / 0.075–0.079 |
| B_low / B_high | 30th / 70th percentile of B over near pairs | 0.050–0.054 / 0.214–0.222 |
| b_cross | 80th percentile of A between partner slices of two patients | 0.835–0.841 |

**Rare-tissue weight.** For 40 random training samples (10,240 patches), n_i is the share of them with cosine to patch i of at least b. `w_i = (1/n_i) / median`, limited to 1/3 to 3. Every pair term below is multiplied by `sqrt(w_i w_j)`; the keep term is not.

**Loss terms** (each pair term is a weighted mean):
| Term | Pairs and their weight | Punishes | Weight |
|---|---|---|---|
| Pull | all pairs, max(A - b, 0) x exp(-d²/(2·40²)) x exp(-(HU difference)²/(2·30²)), without the look-alike pairs | 1 - S | 1 |
| Push | all pairs, b - A limited to 0–0.2 | max(S, 0) | 0.5 |
| Keep | every patch | 1 - cosine(code, frozen token) | 1 |
| Smooth | near, E ≤ E_low and B ≤ B_low | 1 - S | 1 |
| Look-alike | near, A ≥ b, and (E ≥ E_high or B ≥ B_high) | max(S, 0) | 0.5 |
| Cross pull | patches of two patients, max(A - b_cross, 0) x exp(-(position difference)²/(2·0.1²)) | 1 - S | 1 |
| Cross push | patches of two patients, b_cross - A limited to 0–0.2 | max(S, 0) | 0.5 |

The partner slice for the cross terms comes from another training patient: one of the five patients whose best slice matches best (mean frozen token in four quarters of the body), drawn at random.

**Settings.** Adam, learning rate 0.0005, 16 samples per update, 100 updates, no schedule. Seed 20261111 + 1000 x fold, plus 0, 100 or 200 for the three trainings. All weights, distances (40 mm, 30 HU, 0.1) and the 100 updates are **own choices**; one value each was set, but several versions of the whole head were compared on the 25 patients.
Stop rules: non-finite values, a dead code number, mean cosine above 0.95, or participation ratio below 2. None was met.

## 7. The 384 starting groups
*K-means puts patches with similar codes into 384 groups. Groups are only numbers; they have no names yet. (`2_train/make_groups.py`)*

- K-means on [code, 0.7 x position], 1,000,000 random body patches of the fold's training patients, k-means++ start, 3 tries, at most 100 rounds, tolerance 1e-4. The random seed is 20261111 + 1000 x fold for all three trainings.
- 384 groups and the position weight 0.7 are **own choices** made on the 25 patients. A second map with 96 groups (weight 0.5) is made the same way; it is used only as a guide in step 13b.

## 8. Training the groups
*Now the groups themselves are trained with the same pair rule: patches that belong together should share a group. (`2_train/measure_widths.py`, `2_train/train_groups.py`)*

The head stays fixed; only the 384 centres are trained. No group number is ever used as a "correct answer".
- A patch belongs softly to the groups: `p = softmax(-squared distance / t)`, t = median gap between the nearest and second-nearest centre (0.031–0.032).
- Two patches overlap by `o = sum over groups of sqrt(p_i p_j)`: 1 = same groups, 0 = none shared.
- One sample is all body patches of one slice.

| Term | Weight |
|---|---|
| Pull pairs (as step 6): 1 - o | 1 |
| Push pairs (as step 6, also x exp(-d²/(2·25²))): o | 0.5 |
| Touching patches without an edge between them: 1 - o | 1 |
| Touching patches with an edge between them: o | 0.5 |
| Keep: half the squared distance of each centre to its start | 1 |
| Guard: KL divergence from the starting group sizes to the new ones | 1 |
| Blur guard: only a rise of the mean membership entropy | 1 |

Adam, learning rate 0.001, 16 slices per update, 100 updates. The weights and the 25 mm are **own choices**; the learning rate was picked from 0.0003, 0.001 and 0.003 by the loss, without labels. Stop rule: fewer than 90% of the used groups stay used.

## 9. 3D formula
*Each patch listens to its neighbours in the slice and in the slices above and below, more to similar ones. This removes speckles. (`shared/spatial.py`)*

Each patch shares its membership with its 26 neighbours in 3D:
`P_new = (1 - a) (I - a W)^-1 P`, a = 0.8 (**own choice**).
W has rows that sum to 1, with weight `exp(-(1 - cosine of the codes)/s) x exp(-(brightness difference)²/(2 b²)) x exp(-mm²/(2 r²))`.
This is known label propagation; LPOSS ([arXiv 2503.19777](https://arxiv.org/abs/2503.19777)) uses it in a similar way for segmentation. Our formula was written anew.
s, b and r are medians over neighbouring body patches of every tenth training patient: s 0.084–0.089, b 0.081–0.087, r 17.0–18.1 mm.

## 10. Body map
*Every group has places in the body where it usually lies. A group far from its usual place becomes less likely. (`shared/spatial.py`)*

- The height of every slice in the body is estimated without labels from five simple numbers per slice (share of air, of bone or contrast, of soft tissue, of dark tissue and air, and height-to-width of the outline), by fitting all training patients to one common template (stretch 0.85–1.15, shift up to 600 mm).
- For each group: where in the body does it usually lie? 20 x 20 bins in the plane, 20 mm bins in height, each training patient with equal weight, smoothed with 1 bin, 0.1% floor.
- Memberships are multiplied by p(place | group) / p(place). Bin sizes and smoothing are **own choices**.

## 11. Adapting to the patient
*The groups move a little towards how this patient looks. (`3_segment/segment_patches.py`)*

Three rounds, without labels, on the new patient's own image. Each centre moves by how far this patient's members lie from the training patients' members of the same group, weighted against the group's usual size, and the memberships are computed again with the body map. Then the 3D formula (step 9) is applied and the largest membership wins.

## 12. Drawing
*The coarse map is enlarged to the full slice and follows the edges seen in the CT. (`3_segment/draw_maps.py`)*

The 28 x 28 map of each slice is enlarged to 512 x 512: every group's area is enlarged bilinearly, sharpened along the CT's edges with a guided filter (17 x 17 pixels, 0.01), and the group with the largest value wins. Outside the body box there is no group.

## 13. Names
*A group number becomes an organ name. We do this in two ways and always report both.*

Names are given to groups per fold, from the calibration patients of the other four folds, and then stay fixed. Not one label of an evaluation patient is used for a name.

**13a. Names from labels** (`name_from_labels.py`). Start with no names. Again and again give the one group-and-organ name that raises the mean IoU of the four organs most; stop when nothing raises it.

**13b. Names without labels, "coarse to fine"** (`name_from_anatomy.py`). Only images are read.
1. Landmarks: base of the right lung (lowest slice with at least 10 cm² of it) and the spine (bright, central, at the back).
2. Expected centre, size and volume of each organ, in mm from spine and lung base (left, front, below):

| Organ | Centre | Full size | Volume |
|---|---|---|---|
| Liver | -60, 45, 20 | 220 x 120 x 160 | 1,550 mL |
| Spleen | 95, -10, 10 | 60 x 90 x 100 | 210 mL |
| Right kidney | -55, -5, 80 | 60 x 40 x 110 | 175 mL |
| Left kidney | 55, -5, 65 | 60 x 40 x 110 | 175 mL |

3. A soft-tissue group (median 0–200 HU) can be an organ if its median position lies in the organ's ellipsoid (half size joined with 20 mm for differences between people). Groups are ranked by squared position distance plus squared brightness difference / 30 HU, and added until the volume is nearest to the expected one. A group must mostly join the organ's one large 3D piece.
4. These rules on the 96-group map give a rough liver and spleen area. A 384 group is called liver or spleen if more than half of it lies in that area. The kidneys are named directly on the 384 groups. A group that could be both goes to the larger share.

The volumes come from published CT studies (149 adults, doi 10.1007/s00261-003-0139-2; also Folia Morphologica FM.2014.0038 for the spleen). The centres in mm, the 20 mm, 30 HU, 10 cm² and "more than half" are **own choices**.

## 14. Vote and cleanup
*Three trainings with different random starts vote on every pixel. (`4_name_and_score/vote_and_score.py`)*

- The three trainings are drawn and named separately. For each voxel, the name that two of the three agree on wins. **If all three differ, the first training decides.**
- Per organ only the largest connected 3D piece is kept.

## 15. K-means baselines
*The comparison: the same frozen tokens, grouped without any training. (`5_kmeans_baseline/kmeans_baseline.py`)*

All use the same frozen tokens, patches, 1,000,000 training patches, K-means rules, drawing, naming rules, cleanup and folds.
| Version | What it is |
|---|---|
| Plain | BiomedCLIP tokens + position, K-means with 96, 256 or 384 groups |
| + 3D formula | the same formula as step 9 |
| + 3D formula, stronger position | position weight 0.87–0.88 instead of 0.7 (0.62–0.63 instead of 0.5 for the 96-group map), so that position counts as much as it does in STEGO |
| + 3D formula, + new inputs | K-means also sees the surrounding patches and the 4 x 4 brightness grid; each is scaled to vary as much as the weighted position |
| + 3D formula, body map and adapting | steps 9 to 11 |
| Vote | three random starts (seed + 0, 100, 200), vote as in step 14; for some versions also an average of the soft memberships |

The script covers all versions except the average of soft memberships, which scored lower than the vote.
The stronger position weights are listed in the script, because they were measured on an earlier STEGO head that is not in this repository.
The groups of the oldest plain version were fitted with scikit-learn on the processor, all others with the K-means in this repository.

Without labels, K-means may also use a second naming rule, "sure groups first", which suits it better: groups that fit an organ very well are named first and similar groups join them.

## 16. Scoring
*We measure how well the result and the true organ overlap. (`4_name_and_score/vote_and_score.py`)*

- IoU per organ on every third slice at full resolution, 0 to 100. An organ a patient does not have is left out for that patient.
- "Mean of 4": average over the organs present per patient, then over patients.
- 99% intervals: 10,000 paired bootstrap draws of patients, seed 20261112, 0.5th and 99.5th percentile. Not corrected for the many side comparisons.
- The evaluation was locked before (files, groups, names, code, comparisons), all maps were hashed before a label was opened, and it was scored once.

## Software used
Python 3.14.0, PyTorch 2.10.0, torchvision 0.25.0, NumPy 2.4.4, SciPy 1.17.1, scikit-learn 1.8.0, open_clip 3.3.0, nibabel 5.4.2, on an Apple computer (training on the processor, K-means on the GPU for all but the oldest baselines). Another computer can give slightly different numbers.
