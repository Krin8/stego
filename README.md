# Finding abdominal organs in CT scans without training labels

A normal organ-segmentation network needs many scans in which a person has outlined every organ.
This project trains without any outlines: it teaches a small network which image patches belong together, and groups them.
On 103 CT scans it finds the liver, spleen and both kidneys clearly better than plain grouping of the same image features.

> Research code, not a medical product. The 103 scans are development data, not an independent test set. Please read [docs/LIMITS.md](docs/LIMITS.md).

## How it works

```mermaid
flowchart TD
    A[CT slice] --> B[Cut into 28 x 28 patches]
    B --> C[BiomedCLIP describes each patch<br/>ready-made, never changed]
    C --> D[Small STEGO head<br/>learns which patches belong together]
    D --> E[384 groups of patches]
    E --> F[Smooth in 3D, use the usual place<br/>in the body, adapt to the patient]
    F --> G[Enlarge to the full slice]
    G --> H[Give groups organ names]
    H --> I[Three trainings vote]
    I --> J[Liver, spleen, right and left kidney]
```

The training idea comes from [STEGO](https://arxiv.org/abs/2203.08414) (Hamilton et al., 2022). The image network is BiomedCLIP. [docs/METHOD.md](docs/METHOD.md) explains every step.

## Main result

Average overlap (IoU, 0 to 100, higher is better) of liver, spleen, right and left kidney on 103 scans, every third slice:

| | Names without labels | Names from labels |
|---|---|---|
| **STEGO, vote of three trainings** | **70.7** | **72.4** |
| STEGO, one training (average of three) | 67.0 | 71.1 |
| Best K-means version, chosen beforehand | 58.7 | 65.7 |
| Plain BiomedCLIP + K-means, 384 groups | 51.1 | 59.6 |

Lead of the STEGO vote over the best K-means version: **+12.0** without labels (99% interval 9.3 to 14.9) and **+6.7** with names from labels (5.0 to 8.4).
Each organ, all versions and the test with fewer groups are in [docs/RESULTS.md](docs/RESULTS.md).

## What "without labels" means

- **Training never sees a label.** Not one organ outline and no text is used to train the network or to make the groups.
- A group is only a number. Someone must still say "group 37 is liver". We do this in two ways:
  - **Names without labels:** simple anatomy rules, for example where the liver usually lies and how large it is.
  - **Names from labels:** outlines of a few *other* patients (20 per fold) decide the names. This way is not fully label-free.
- The scores are computed with labels, of course.

## Word list

| Word | Meaning |
|---|---|
| Patch | One small square of a slice. Each slice has 28 x 28 of them. |
| BiomedCLIP | A network trained by others on medical images and texts. We use only its image part. |
| Token | The 768 numbers with which BiomedCLIP describes a patch. |
| Head | The small network that we train on top of the tokens. |
| Group | Patches that look alike to the method. There are 384. |
| K-means | A standard way to make groups, without any training. It is our comparison. |
| Vote | Three trainings; each pixel gets the name that at least two agree on. |
| IoU | Shared area divided by joined area of result and true organ. 100 is perfect, 0 is no overlap. |
| Fold | One of five parts of the patients. Each part is segmented by models that never trained on it. |

## How to run it

**1. Get the software** (Python 3.14 was used):

```bash
pip install -r requirements.txt
```

**2. Get the data and the image network yourself.** They are not part of this repository.

| What | Where | Licence |
|---|---|---|
| AMOS22, CT scans and labels | [zenodo.org/records/7262581](https://zenodo.org/records/7262581) | Its sources name different Creative Commons licences (BY, BY-SA, BY-NC-SA). We treat it as non-commercial, share-alike. Check it yourself. |
| BiomedCLIP, `open_clip_config.json` and `open_clip_pytorch_model.bin` | [microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) | See its page. |

Put all CT scans you use into one image folder and their masks into one label folder.

**3. Write two small files.** Copy `config.example.json` to `config.json` and fill in your folders. Make a `patients.csv` like this:

```text
patient,fold,role
scan_a, 0, calibration
scan_b, 0, evaluation
```

The name is the file name without `.nii.gz`. `fold` is 0 to 4. `calibration` patients help to name the groups of other folds; `evaluation` patients are only scored. The grouping needs at least 1,000,000 body patches per fold, about 54 scans.

**4. Run the steps in this order:**

```bash
export STEGO_CONFIG=config.json
python code/1_prepare/prepare_patient.py all
for FOLD in 0 1 2 3 4; do
  python code/1_prepare/prepare_fold.py $FOLD
  for RUN in 1 2 3; do
    python code/2_train/train_head.py $FOLD $RUN
    python code/2_train/make_groups.py $FOLD $RUN
    python code/2_train/measure_widths.py $FOLD $RUN
    python code/2_train/train_groups.py $FOLD $RUN
    python code/3_segment/segment_patches.py $FOLD $RUN
    python code/3_segment/draw_maps.py stego_run$RUN $FOLD
  done
done
for RUN in 1 2 3; do
  python code/4_name_and_score/name_from_anatomy.py stego_run$RUN coarse
  python code/4_name_and_score/name_from_labels.py stego_run$RUN
done
python code/4_name_and_score/vote_and_score.py evaluation coarse stego_run1 stego_run2 stego_run3
python code/4_name_and_score/vote_and_score.py evaluation labels stego_run1 stego_run2 stego_run3
```

The comparison with K-means:

```bash
for FOLD in 0 1 2 3 4; do
  for START in 1 2 3; do
    python code/5_kmeans_baseline/kmeans_baseline.py $FOLD $START formula_inputs
    python code/3_segment/draw_maps.py kmeans_formula_inputs_start$START $FOLD
  done
done
for START in 1 2 3; do
  python code/4_name_and_score/name_from_anatomy.py kmeans_formula_inputs_start$START sure
done
python code/4_name_and_score/vote_and_score.py evaluation sure kmeans_formula_inputs_start1 kmeans_formula_inputs_start2 kmeans_formula_inputs_start3
```

For K-means with names from labels, run `name_from_labels.py` on the same maps and then `vote_and_score.py` with the rule `labels`.

Each script says at its top what it does, what goes in and what comes out.

**Computer.** It was made on a laptop with 14 processor cores and 24 GB of memory. The grouping uses the graphics chip if there is one. Another computer can give slightly different numbers.

## What is in this repository

| Folder | Content |
|---|---|
| `code/1_prepare` | CT scans to patches, tokens and brightness |
| `code/2_train` | training of the head and of the groups |
| `code/3_segment` | groups for new patients, enlarged to full slices |
| `code/4_name_and_score` | organ names, vote, scores |
| `code/5_kmeans_baseline` | the comparison without training |
| `code/shared` | functions used by several steps |
| `docs` | method, results, limits, work by others, and how we checked this code |
| `results` | summary tables as CSV |

The older CHAOS experiments that used to be here are in the branch `old-chaos-work`.

There are no scans, labels, maps or trained weights here, and no list of the patients we used. With your own split the numbers will differ a little.

## Limits in short

- The 103 scans are development data. Other methods were scored on them before. The 80 locked test patients were not used for this method. An older method of this project was scored on them once.
- The version was chosen on 25 other patients after about 1,172 scored combinations.
- Only AMOS CT scans of one image size were used. Nothing here shows how the method works on MRI or in other hospitals.
- Naming without labels can fail: in one training the spleen of one fold was missed completely. The vote repaired it.
