# Confusion Matrices: fold1 / test subject f2

Rows are true labels, columns are predicted labels. Label order: `climb_stairs`, `drink_glass`, `getup_bed`, `pour_water`, `walk`.

## Tiny - Float

Top1: 81.03%, Macro-F1: 69.54%, Balanced Acc: 73.09%, n=58

| true \ pred | climb_stairs | drink_glass | getup_bed | pour_water | walk |
|---|---:|---:|---:|---:|---:|
| climb_stairs | 6 | 0 | 0 | 0 | 0 |
| drink_glass | 0 | 16 | 0 | 3 | 0 |
| getup_bed | 0 | 0 | 13 | 3 | 0 |
| pour_water | 0 | 0 | 0 | 12 | 0 |
| walk | 0 | 0 | 3 | 2 | 0 |

## Tiny - Post-QAT

Top1: 84.48%, Macro-F1: 71.86%, Balanced Acc: 75.39%, n=58

| true \ pred | climb_stairs | drink_glass | getup_bed | pour_water | walk |
|---|---:|---:|---:|---:|---:|
| climb_stairs | 6 | 0 | 0 | 0 | 0 |
| drink_glass | 0 | 17 | 0 | 2 | 0 |
| getup_bed | 0 | 0 | 14 | 2 | 0 |
| pour_water | 0 | 0 | 0 | 12 | 0 |
| walk | 0 | 0 | 3 | 2 | 0 |

## Tiny - q8

Top1: 84.48%, Macro-F1: 71.86%, Balanced Acc: 75.39%, n=58

| true \ pred | climb_stairs | drink_glass | getup_bed | pour_water | walk |
|---|---:|---:|---:|---:|---:|
| climb_stairs | 6 | 0 | 0 | 0 | 0 |
| drink_glass | 0 | 17 | 0 | 2 | 0 |
| getup_bed | 0 | 0 | 14 | 2 | 0 |
| pour_water | 0 | 0 | 0 | 12 | 0 |
| walk | 0 | 0 | 3 | 2 | 0 |

## Small - Float

Top1: 74.14%, Macro-F1: 63.86%, Balanced Acc: 67.89%, n=58

| true \ pred | climb_stairs | drink_glass | getup_bed | pour_water | walk |
|---|---:|---:|---:|---:|---:|
| climb_stairs | 6 | 0 | 0 | 0 | 0 |
| drink_glass | 0 | 17 | 0 | 2 | 0 |
| getup_bed | 0 | 3 | 8 | 5 | 0 |
| pour_water | 0 | 0 | 0 | 12 | 0 |
| walk | 0 | 0 | 2 | 3 | 0 |

## Small - Post-QAT

Top1: 77.59%, Macro-F1: 66.72%, Balanced Acc: 70.39%, n=58

| true \ pred | climb_stairs | drink_glass | getup_bed | pour_water | walk |
|---|---:|---:|---:|---:|---:|
| climb_stairs | 6 | 0 | 0 | 0 | 0 |
| drink_glass | 0 | 17 | 0 | 2 | 0 |
| getup_bed | 0 | 3 | 10 | 3 | 0 |
| pour_water | 0 | 0 | 0 | 12 | 0 |
| walk | 0 | 0 | 2 | 3 | 0 |

## Small - q8

Top1: 77.59%, Macro-F1: 66.72%, Balanced Acc: 70.39%, n=58

| true \ pred | climb_stairs | drink_glass | getup_bed | pour_water | walk |
|---|---:|---:|---:|---:|---:|
| climb_stairs | 6 | 0 | 0 | 0 | 0 |
| drink_glass | 0 | 17 | 0 | 2 | 0 |
| getup_bed | 0 | 3 | 10 | 3 | 0 |
| pour_water | 0 | 0 | 0 | 12 | 0 |
| walk | 0 | 0 | 2 | 3 | 0 |

## ResNet - Float

Top1: 74.14%, Macro-F1: 63.31%, Balanced Acc: 67.70%, n=58

| true \ pred | climb_stairs | drink_glass | getup_bed | pour_water | walk |
|---|---:|---:|---:|---:|---:|
| climb_stairs | 6 | 0 | 0 | 0 | 0 |
| drink_glass | 0 | 18 | 0 | 1 | 0 |
| getup_bed | 0 | 4 | 7 | 5 | 0 |
| pour_water | 0 | 0 | 0 | 12 | 0 |
| walk | 0 | 0 | 2 | 3 | 0 |

## ResNet - Post-QAT

Top1: 82.76%, Macro-F1: 70.43%, Balanced Acc: 73.95%, n=58

| true \ pred | climb_stairs | drink_glass | getup_bed | pour_water | walk |
|---|---:|---:|---:|---:|---:|
| climb_stairs | 6 | 0 | 0 | 0 | 0 |
| drink_glass | 0 | 18 | 0 | 1 | 0 |
| getup_bed | 0 | 1 | 12 | 3 | 0 |
| pour_water | 0 | 0 | 0 | 12 | 0 |
| walk | 0 | 0 | 3 | 2 | 0 |

## ResNet - q8

Top1: 86.21%, Macro-F1: 73.06%, Balanced Acc: 76.45%, n=58

| true \ pred | climb_stairs | drink_glass | getup_bed | pour_water | walk |
|---|---:|---:|---:|---:|---:|
| climb_stairs | 6 | 0 | 0 | 0 | 0 |
| drink_glass | 0 | 18 | 0 | 1 | 0 |
| getup_bed | 0 | 1 | 14 | 1 | 0 |
| pour_water | 0 | 0 | 0 | 12 | 0 |
| walk | 0 | 0 | 3 | 2 | 0 |
