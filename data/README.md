# Dataset and Split Indices

Dataset: Oxford-IIIT Pet Dataset.

Official dataset archives:

- https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
- https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz

Original classification splits:

| Split | Images |
|---|---:|
| TRAIN | 2944 |
| VAL | 736 |
| TEST | 3669 |

The original Milestone 1 split indices are preserved in
`data/splits/`.

TRAIN and VAL indices refer to the official trainval.txt
records. TEST indices refer to the official test.txt records.

Segmentation uses the same original partition after excluding
14 annotations without pet pixels: 7 TRAIN and 7 TEST.

Corrected segmentation splits:

| Split | Images |
|---|---:|
| TRAIN | 2937 |
| VAL | 736 |
| TEST | 3662 |

The excluded annotations and valid image names are recorded
in the corrected semantic segmentation results directory.

Original trimap labels:

- 1: Pet
- 2: Background
- 3: Border

Semantic segmentation retains all three classes.
Instance segmentation excludes border pixels from the pet mask.

The original image and annotation archives are not committed
to Git.
