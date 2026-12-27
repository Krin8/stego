# What must be said together with the results

## The patients
- **Not an independent test set.** The 103 evaluation patients belong to the development set. Other methods were scored on them earlier in this project, and an older STEGO head was scored on their liver and spleen on 23 December 2026. The label file of one of them was opened by mistake on 24 December 2026.
- Images of these patients, never their labels, were used in training by the other folds.
- The 80 locked test patients were not used for this method. An older method of this project was scored on them once.
- The AMOS MRI scans and 92 CT scans with another image size were not used for this method or these results. Nothing here shows how the method works on MRI, other hospitals or other image sizes.

## How the version was chosen
- The final version was chosen on 25 calibration patients after about 1,172 scored combinations of methods and settings. The scores on these 25 are therefore too optimistic.
- The 103 were scored once with this final version, after files, groups, names and comparisons were locked and all maps were sealed.
- The labels of the 103 were opened a second time for a side test with fewer groups. It was planned after the main result was known, and nothing was chosen from it.
- The naming rules without labels never read a label, but they were developed after seeing scores on the 25 patients.
- Many weights, distances and sizes in the method are our own choices (marked in METHOD.md).

## The names
- **"Names from labels" is not fully unsupervised.** Training uses no labels, but the groups are named with the organ masks of calibration patients of the other folds.
- **"Names without labels"** use no masks, but general knowledge of anatomy (where organs lie and how big they are).
- **The naming without labels can slip.** In training 3, fold 0, the four real spleen groups were not named and three wrong groups were called spleen. Spleen fell to 0.3 for the 21 patients of that fold and to 56.0 on average. With names from labels the same fold scores 75.3. The vote of three repaired this case; one training alone would not have.
- About half of STEGO's lead without labels comes from the left kidney (+25.4), where the groups of K-means are often named wrongly (below 10 points in 35 patients). The lead with names from labels (+6.7) shows the quality of the groups more directly.

## The comparison
- Without labels the vote leads the best K-means version by 12.0 points, 99% interval 9.3 to 14.9. So a lead above 10 is measured but not certain. With names from labels the lead is 6.7 (5.0 to 8.4).
- One training leads one K-means run by 9.2 points without labels and by 5.4 with labels.
- The vote costs three trainings. K-means was given votes, the 3D formula, the body map, the adapting step and the new inputs as well, and its best version is shown.
- No other published unsupervised method was compared on these four organs on the same patients in the final evaluation.
- Intervals are not corrected for the many side comparisons.

## Other limits
- Every third slice is used and scored. The patch grid is 28 x 28, which limits how exact small organs can be.
- Many groups are needed. With 256 groups the vote loses about 1 point, with 192 groups 2 to 4. From 128 groups downward the kidneys mix with the tissue around them and the lead over K-means shrinks or disappears (see RESULTS.md).
- Only liver, spleen and both kidneys are covered. Other organs were tried during development and scored low.
- This is research code, not a medical product.
