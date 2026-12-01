# COSC 5361

How to install the dependencies.

```bash
pip install -r requirements.txt
```

To train a model with logistic regression.

```bash
python main.py --data $DATA --ml
```

where `$DATA` is the path to the yaml file inside a YOLO formatted dataset.

To train a model using a CNN.

```bash
python main.py --data $DATA --train --epochs $EPOCHS --optim $OPTIM
```

where `$DATA` is the path to the yaml file inside a YOLO formatted dataset, `$EPOCHS` is the number of epochs and `$OPTIM` is the name of the optimizer algorithm to use, i.e. `[None, sgd, adamw]`.

To train a model using the hybrid CNN/Transformer architecture.

```bash
python main.py --data $DATA --train --epochs $EPOCHS --optim $OPTIM --weight_decay 0.001 --hybrid
```

where `$DATA` is the path to the yaml file inside a YOLO formatted dataset, `$EPOCHS` is the number of epochs and `$OPTIM` is the name of the optimizer algorithm to use, i.e. `[None, sgd, adamw]`. We tested weight decays from `0.1` to `0.00001`, `0.001` was found to give the best results.

To display results of a model.

```bash
python dataframe_plotting.py --data $DATA --plot
```

where `$DATA` is the path to the directory full of `*.csv` files.

## Results

### Non-Augmented

| Model | Epochs | Optimizer | Test Accuracy | Precision | Recall | F1-Score |
| -- | -- | -- | -- | -- | -- | -- |
| `LogisticRegression` | 0 | `None` | $89.95$% | $0.90$ | $0.89$ | $0.90$ |
| `SimpleCNN` | 50 | `None` | $26.48$% | $0.1636$ | $0.2648$ | $0.1784$ |
| `SimpleCNN` | 100 | `None` | $33.33$% | $0.1111$ | $0.3333$ | $0.1667$ |
| `SimpleCNN` | 50 | `SGD` | $97.72$% | $0.9775$ | $0.9772$ | $0.9771$ |
| `SimpleCNN` | 100 | `SGD` | $98.63$% | $0.9869$ | $0.9863$ | $0.9863$ |
| `SimpleCNN` | 50 | `ADAMW` | $99.54$% | $0.9955$ | $0.9954$ | $0.9954$ |
| `SimpleCNN` | 100 | `ADAMW` | $98.63$% | $0.9864$ | $0.98643 | $0.9863$ |

### Augmented

| Model | Epochs | Optimizer | Test Accuracy | Precision | Recall | F1-Score |
| -- | -- | -- | -- | -- | -- | -- |
| `LogisticRegression` | 0 | `None` | $89.95$% | $0.91$ | $0.90$ | $0.90$ |
| `SimpleCNN` | 50 | `None` | $34.70$% | $0.1204$ | $0.3470$ | $0.1788$ |
| `SimpleCNN` | 100 | `None` | $34.70$% | $0.1022$ | $$ | $$ |
| `SimpleCNN` | 50 | `SGD` | $97.26$% | $0.9819$ | $0.9817$ | $0.9818$ |
| `SimpleCNN` | 100 | `SGD` | $99.09$% | $0.9779$ | $0.9772$ | $0.9773$ |
| `SimpleCNN` | 50 | `ADAMW` | $99.54$% | $0.9863$ | $0.9863$ | $0.9863$ |
| `SimpleCNN` | 100 | `ADAMW` | $99.54$% | $0.9774$ | $0.9772$ | $0.9772$ |

### Misclassifications:

```
paper_back_2_wade_jpeg.rf.c9f4f1beefdc93b57636f0fde6449160.jpg: Rock (96.05%)
paper_back_4_huggins_jpeg.rf.f7c60b3b80d8389b99ccca8e3694dbf2.jpg: Rock (52.86%)
paper_back_5_hopkins_jpeg.rf.e3897f4e1e702a2aed173df6d174d53a.jpg: Paper (99.95%)
paper_front_2_wade_jpeg.rf.1c1aab77038d910031ddd9f6e44c93e7.jpg: Rock (85.64%)
paper_front_4_huggins_jpeg.rf.3537ff5ee92502051036fb8a876f8821.jpg: Rock (95.55%)
paper_front_5_hopkins_jpeg.rf.a4a1a6da9cca9d821240ab841221cea4.jpg: Rock (96.34%)
rock_back_3_huggins_jpeg.rf.914410b1b3093681b0cc15d38d6141b0.jpg: Rock (79.69%)
rock_back_3_wirsdorfer_jpeg.rf.8a889919821139717f22da4c34e2be5b.jpg: Rock (90.94%)
rock_back_4_hopkins_jpeg.rf.5b82dbfe521e059f012031620ffe1734.jpg: Rock (96.16%)
rock_front_3_huggins_jpeg.rf.f338e9feeb4788ef37591ae38b793d79.jpg: Paper (88.99%)
rock_front_3_wirsdorfer_jpeg.rf.f35675f0fc3cf6f5467f37aae41b85f4.jpg: Rock (75.38%)
rock_front_4_hopkins_jpeg.rf.a5939ec7ac6e2c484462c0ee07191d00.jpg: Rock (95.84%)
scissors_back_2_wirsdorfer_jpeg.rf.df5257bd6b0463514d404d78b118464a.jpg: Rock (95.97%)
scissors_back_3_wade_jpeg.rf.be5d9e6434d67e1d3bb2fc887b30d951.jpg: Paper (76.16%)
scissors_back_4_huggins_jpeg.rf.09a615d96663414bb56c2b2f2fbfd139.jpg: Paper (68.46%)
scissors_front_2_wirsdorfer_jpeg.rf.dee9cce09d86fa8eb06ad01b51dad11c.jpg: Rock (51.42%)
scissors_front_3_wade_jpeg.rf.fb2837d8e57c70ee4840f8eb2c68ebe5.jpg: Paper (90.27%)
scissors_front_4_huggins_jpeg.rf.a950219a42a65899b045106d42143332.jpg: Paper (79.73%)
```


## References

```bibtex
@INPROCEEDINGS{10111433,
  author={Ahmed, Fahad and Khan, Wasim Ahmad and Iqbal, Muhammad and Ahmad Abazeed, Ashraf Riad and Alrababah, Hamza and Khan, Muhammad Farhan},
  booktitle={2023 International Conference on Business Analytics for Technology and Security (ICBATS)}, 
  title={Rock-Paper-Scissors Image Classification Using Transfer Learning}, 
  year={2023},
  volume={},
  number={},
  pages={1-6},
  keywords={Training;Analytical models;Image recognition;Transfer learning;Games;Rocks;Security;Transfer learning (TL);AlexNet;Rock-Paper-Scissors},
  doi={10.1109/ICBATS57792.2023.10111433}}

@misc{leung2019pphp,
  author    = {Leung, Man Fung and Wong, Ka Chung and Han, Chenfeng},
  title     = {PPHP: Project Hand Pose -- An Exploration to Develop Neural Networks for Personal Devices},
  year      = {2019},
  howpublished = {\url{https://hemanlmf.github.io/research/pphp/report.pdf}},
  note      = {Supervised by Dr. Libo Zhang. Image Processing at ISCAS}
}
```

* [https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors](https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors)

CNN - 300

```
Test accuracy: 61.29%
Weighted Precision: 0.6185
Weighted Recall: 0.6129
Weighted F1-Score: 0.6133
           True \ Pred   Paper    RockScissors
             Paper      44      15      10
              Rock      13      35       7
          Scissors      14      13      35
```

Hybrid - 300

```
Test accuracy: 72.04%
Weighted Precision: 0.7318
Weighted Recall: 0.7204
Weighted F1-Score: 0.7214
           True \ Pred   Paper    RockScissors
             Paper      50      15       4
              Rock       6      43       6
          Scissors      11      10      41
```

CNN - 500

```
Test accuracy: 67.20%
Weighted Precision: 0.6828
Weighted Recall: 0.6720
Weighted F1-Score: 0.6725
           True \ Pred   Paper    RockScissors
             Paper      47      16       6
              Rock       5      41       9
          Scissors      12      13      37
```

Hybrid - 500

```
Test accuracy: 73.12%
Weighted Precision: 0.7492
Weighted Recall: 0.7312
Weighted F1-Score: 0.7330
           True \ Pred   Paper    RockScissors
             Paper      50      14       5
              Rock       4      45       6
          Scissors       7      14      41
```

New

CNN - 50

```
Test accuracy: 51.08%
Weighted Precision: 0.5335
Weighted Recall: 0.5108
Weighted F1-Score: 0.5120
           True \ Pred   Paper    RockScissors
             Paper      32      24      13
              Rock      12      34       9
          Scissors      10      23      29
```

Hybrid - 50

```
Test accuracy: 31.18%
Weighted Precision: 0.3512
Weighted Recall: 0.3118
Weighted F1-Score: 0.2422
           True \ Pred   Paper    RockScissors
             Paper      10      57       2
              Rock       6      44       5
          Scissors      10      48       4
```

CNN - 300

```
Test accuracy: 65.05%
Weighted Precision: 0.6546
Weighted Recall: 0.6505
Weighted F1-Score: 0.6483
           True \ Pred   Paper    RockScissors
             Paper      41      16      12
              Rock       8      43       4
          Scissors      15      10      37
```

Hybrid - 300

```
Test accuracy: 51.08%
Weighted Precision: 0.5325
Weighted Recall: 0.5108
Weighted F1-Score: 0.5020
           True \ Pred   Paper    RockScissors
             Paper      24      30      15
              Rock       9      40       6
          Scissors      11      20      31
```

CNN - 500

```
Test accuracy: 62.90%
Weighted Precision: 0.6450
Weighted Recall: 0.6290
Weighted F1-Score: 0.6259
           True \ Pred   Paper    RockScissors
             Paper      37      18      14
              Rock       5      44       6
          Scissors      10      16      36
```

Hybrid - 500

```
Test accuracy: 58.06%
Weighted Precision: 0.6016
Weighted Recall: 0.5806
Weighted F1-Score: 0.5804
           True \ Pred   Paper    RockScissors
             Paper      33      28       8
              Rock       8      39       8
          Scissors      13      13      36
```

REVERTED

CNN - 50

```
Test accuracy: 59.14%
Weighted Precision: 0.6065
Weighted Recall: 0.5914
Weighted F1-Score: 0.5881
           True \ Pred   Paper    RockScissors
             Paper      31      22      16
              Rock      11      36       8
          Scissors       5      14      43
```

Hybrid - 50

```
Test accuracy: 67.74%
Weighted Precision: 0.6883
Weighted Recall: 0.6774
Weighted F1-Score: 0.6768
           True \ Pred   Paper    RockScissors
             Paper      46      13      10
              Rock       9      43       3
          Scissors      10      15      37
```

CNN - 300

```
Test accuracy: 65.05%
Weighted Precision: 0.6654
Weighted Recall: 0.6505
Weighted F1-Score: 0.6508
           True \ Pred   Paper    RockScissors
             Paper      40      17      12
              Rock       6      41       8
          Scissors       8      14      40
```

Hybrid - 300

```
Test accuracy: 79.57%
Weighted Precision: 0.8022
Weighted Recall: 0.7957
Weighted F1-Score: 0.7953
           True \ Pred   Paper    RockScissors
             Paper      53       9       7
              Rock       3      49       3
          Scissors       7       9      46
```

CNN - 500

```
Test accuracy: 66.13%
Weighted Precision: 0.6709
Weighted Recall: 0.6613
Weighted F1-Score: 0.6581
           True \ Pred   Paper    RockScissors
             Paper      39      17      13
              Rock       5      45       5
          Scissors      11      12      39
```

Hybrid - 500

```
Test accuracy: 75.81%
Weighted Precision: 0.7651
Weighted Recall: 0.7581
Weighted F1-Score: 0.7587
           True \ Pred   Paper    RockScissors
             Paper      51      11       7
              Rock       6      45       4
          Scissors       7      10      45
```

11/30/26

CNN - 25

```
Test accuracy: 50.00%
Weighted Precision: 0.5147
Weighted Recall: 0.5000
Weighted F1-Score: 0.5019
           True \ Pred   Paper    RockScissors
             Paper      32      23      14
              Rock       7      30      18
          Scissors      14      17      31
```

Hybrid - 25

```
Test accuracy: 61.29%
Weighted Precision: 0.6937
Weighted Recall: 0.6129
Weighted F1-Score: 0.6048
           True \ Pred   Paper    RockScissors
             Paper      37      29       3
              Rock       2      51       2
          Scissors      12      24      26
```

Hybrid - 75 - 0.1 Weight Decay

```
Test accuracy: 63.98%
Weighted Precision: 0.6527
Weighted Recall: 0.6398
Weighted F1-Score: 0.6431
           True \ Pred   Paper    RockScissors
             Paper      45      18       6
              Rock      12      35       8
          Scissors       9      14      39
```

Hybrid - 75 - 0.01 Weight Decay

```
Test accuracy: 68.28%
Weighted Precision: 0.7038
Weighted Recall: 0.6828
Weighted F1-Score: 0.6820
           True \ Pred   Paper    RockScissors
             Paper      39      18      12
              Rock       5      43       7
          Scissors       5      12      45
```

Hybrid - 75 - 0.001 Weight Decay

```
Test accuracy: 69.35%
Weighted Precision: 0.7145
Weighted Recall: 0.6935
Weighted F1-Score: 0.6905
           True \ Pred   Paper    RockScissors
             Paper      38      16      15
              Rock       5      45       5
          Scissors       4      12      46
```

Hybrid - 75 - 0.0001 Weight Decay

```
Test accuracy: 67.20%
Weighted Precision: 0.6845
Weighted Recall: 0.6720
Weighted F1-Score: 0.6739
           True \ Pred   Paper    RockScissors
             Paper      45      10      14
              Rock       7      40       8
          Scissors       5      17      40
```

Hybrid - 75 - 0.00001 Weight Decay

```
Test accuracy: 68.28%
Weighted Precision: 0.6936
Weighted Recall: 0.6828
Weighted F1-Score: 0.6803
           True \ Pred   Paper    RockScissors
             Paper      47      12      10
              Rock       7      45       3
          Scissors      11      16      35
```

LAST - 0.001 Weight Decay

CNN - 50 - 0.01 Weight Decay

```
Test accuracy: 53.76%
Weighted Precision: 0.5533
Weighted Recall: 0.5376
Weighted F1-Score: 0.5377
MAE: 0.6022
MSE: 0.8817
R²: -0.2544
           True \ Pred   Paper    RockScissors
             Paper      32      20      17
              Rock      10      34      11
          Scissors       9      19      34
```

CNN - 100 - 0.01 Weight Decay

```
Test accuracy: 62.90%
Weighted Precision: 0.6615
Weighted Recall: 0.6290
Weighted F1-Score: 0.6287
MAE: 0.4624
MSE: 0.6452
R²: 0.0821
           True \ Pred   Paper    RockScissors
             Paper      41      19       9
              Rock       6      44       5
          Scissors       8      22      32
```

Hybrid - 50 - 0.001 Weight Decay

```
Test accuracy: 66.67%
Weighted Precision: 0.6838
Weighted Recall: 0.6667
Weighted F1-Score: 0.6700
MAE: 0.4086
MSE: 0.5591
R²: 0.2045
           True \ Pred   Paper    RockScissors
             Paper      44      17       8
              Rock       6      38      11
          Scissors       6      14      42
```

Hybrid - 100 - 0.001 Weight Decay

```
Test accuracy: 68.82%
Weighted Precision: 0.7031
Weighted Recall: 0.6882
Weighted F1-Score: 0.6882
MAE: 0.3978
MSE: 0.5699
R²: 0.1892
           True \ Pred   Paper    RockScissors
             Paper      49      12       8
              Rock       7      43       5
          Scissors       8      18      36
```

Hybrid - 50 - 0.01 Weight Decay

```
Test accuracy: 61.29%
Weighted Precision: 0.6646
Weighted Recall: 0.6129
Weighted F1-Score: 0.6161
MAE: 0.4570
MSE: 0.5968
R²: 0.1510
           True \ Pred   Paper    RockScissors
             Paper      35      26       8
              Rock       4      42       9
          Scissors       5      20      37
```

Hybrid - 100 - 0.01 Weight Decay

```
Test accuracy: 69.35%
Weighted Precision: 0.7111
Weighted Recall: 0.6935
Weighted F1-Score: 0.6956
MAE: 0.3817
MSE: 0.5323
R²: 0.2428
           True \ Pred   Paper    RockScissors
             Paper      44      17       8
              Rock       6      42       7
          Scissors       6      13      43
```

12/01/26

1.15 seconds per epoch

CNN - 50 - Weight Decay: 0.01

```
Test accuracy: 99.54%
Weighted Precision: 0.9955
Weighted Recall: 0.9954
Weighted F1-Score: 0.9954
MAE: 0.0091
MSE: 0.0183
R²: 0.9726
           True \ Pred   Paper    RockScissors
             Paper      70       0       0
              Rock       0      73       0
          Scissors       1       0      75
```

CNN - 100 - Weight Decay: 0.01

```
Test accuracy: 99.09%
Weighted Precision: 0.9911
Weighted Recall: 0.9909
Weighted F1-Score: 0.9909
MAE: 0.0091
MSE: 0.0091
R²: 0.9863
           True \ Pred   Paper    RockScissors
             Paper      69       1       0
              Rock       0      73       0
          Scissors       0       1      75
```

Hybrid - 50 - Weight Decay: 0.01

```
Test accuracy: 98.63%
Weighted Precision: 0.9869
Weighted Recall: 0.9863
Weighted F1-Score: 0.9863
MAE: 0.0274
MSE: 0.0548
R²: 0.9177
           True \ Pred   Paper    RockScissors
             Paper      70       0       0
              Rock       0      73       0
          Scissors       3       0      73
```

Hybrid - 100 - Weight Decay: 0.01

```
Test accuracy: 99.54%
Weighted Precision: 0.9955
Weighted Recall: 0.9954
Weighted F1-Score: 0.9954
MAE: 0.0091
MSE: 0.0183
R²: 0.9726
           True \ Pred   Paper    RockScissors
             Paper      69       0       1
              Rock       0      73       0
          Scissors       0       0      76
```

Hybrid - 50 - Weight Decay: 0.001

```
Test accuracy: 100.00%
Weighted Precision: 1.0000
Weighted Recall: 1.0000
Weighted F1-Score: 1.0000
MAE: 0.0000
MSE: 0.0000
R²: 1.0000
           True \ Pred   Paper    RockScissors
             Paper      70       0       0
              Rock       0      73       0
          Scissors       0       0      76
```

Hybrid - 100 - Weight Decay: 0.001

```
Test accuracy: 100.00%
Weighted Precision: 1.0000
Weighted Recall: 1.0000
Weighted F1-Score: 1.0000
MAE: 0.0000
MSE: 0.0000
R²: 1.0000
           True \ Pred   Paper    RockScissors
             Paper      70       0       0
              Rock       0      73       0
          Scissors       0       0      76
```

