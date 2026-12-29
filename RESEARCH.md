# Olympus Vision: Research Log

# Terrain segmentation of Mars rover photos with a small U-Net

Live app: [olympusvision](https://olympusvision.streamlit.app/)

## Summary
I built a model that labels every pixel of a Mars rover photo as soil, bedrock, sand or big rock.
On 322 expert-labelled photos it scored **0.762 mIoU** (strictest labels). It does well on soil,
bedrock and sand, and badly on big rock.

## 1. Question
Can a small model, trained on a laptop (RTX 3050 Ti, 4 GB), map Martian terrain from single greyscale photos?

## 2. Data
- NASA/JPL AI4Mars v0.6 (CC BY 4.0), Curiosity NavCam part.
- Training labels come from crowd volunteers. Test labels come from experts.
- Classes: 0 soil, 1 bedrock, 2 sand, 3 big rock, 255 no label.
- In a sample of 200 masks: soil 21%, bedrock 28%, sand 6%, big rock 0.3%, no label 44% of pixels.

## Which part I chose
- I chose the Curiosity NavCam images (folder msl/ncam) because the changelog says it has the cleanest labels and it has an expert test set.
- Pairing results: 18,127 photos, 16,064 train labels (all have a photo), 322 expert test photos (3 label versions each, 966 files), 1,741 photos with no label, and no photo in both train and test.

## 3. Splitting the data
Photos taken close together look alike, so a random split could leak information.
I grouped photos by a code in the file name and kept each group in one set.
Training 14,446, validation 1,609 (I used 300 of them), test 322.
I removed 9 training photos whose group also appeared in the test set.

## 4. Method
- Photos and masks resized to 256 x 256. 
- U-Net with 483,204 weights, Adam, learning rate 0.001, batch size 8, random horizontal flips.
- Cross-entropy loss that skips unlabelled pixels.
- Metric: IoU for each class and the mean (mIoU), because pixel accuracy hides rare classes.

## 5. The model (model.py)
- A small U-Net: it shrinks the photo three times to see the big picture, then grows it back to full size to say what each pixel is. Skip connections copy sharp detail from the way down to the way up (torch.cat).
- Base size 16 channels (16, 32, 64, then 128 in the middle). 483,204 weights. Input (2, 1, 256, 256) gives output (2, 4, 256, 256): 4 class scores for every pixel.
- PyTorch can use my GPU (cuda available: True, RTX 3050 Ti). A forward pass on 2 photos used 181 MB.

## 6. Checking the code first
I trained on 20 photos to see if the model could memorise them.
My first try reached 100%, but those photos were all soil, so it proved little.
With 20 mixed photos it reached 99.9% after 300 epochs. That was a real check.

## 7. Training run 1
- Settings: 2,000 training photos, 300 validation photos, 20 epochs, batch size 8, Adam optimizer with learning rate 0.001, CrossEntropyLoss with ignore_index = 255, random flip. I keep the model with the best validation mIoU (best_model.pt).
- Time: 543 seconds in total (the first epoch 43 s, the others about 26 s each).
- Validation mIoU by epoch: 0.377 (epoch 1), 0.504 (epoch 3), 0.371 (epoch 4, validation loss jumped to 1.0314), 0.579 (epoch 12), 0.59 (epoch 20, the best).
- Result at the best epoch (20): train loss 0.2725, validation loss 0.2757. IoU: soil 0.838, bedrock 0.87, sand 0.652, big rock 0.0.
- Confusion matrix (rows = true class, columns = guess): soil [4062854, 178619, 78815, 1], bedrock [269584, 4780204, 51461, 30], sand [252496, 113425, 932435, 2], big rock [5876, 98172, 1734, 0].
- Pixel accuracy is about 90.3 percent (9,775,493 correct out of 10,825,708 labelled pixels), but mIoU is only 0.59. The difference is because big rock is only about 1 percent of the validation pixels, so missing it hardly changes the accuracy. This is why I report IoU for each class.
- Big rock: there are 105,782 real big rock pixels in the validation photos. The model called 92.8 percent of them bedrock. It predicted big rock for only 33 pixels in total. So it basically never predicts big rock. This is a problem for my project, because big rocks are the main hazard.
- Train loss and validation loss are almost the same, so the model is not memorising. It was still getting better at epoch 20, so it needs more training.

## 8.Training run 2: class weights 
- Only change from run 1: class weights in the loss, 1 / sqrt(share of pixels), divided by the average.
- Training pixels: soil 25,745,406, bedrock 37,705,020, sand 9,066,350, big rock 626,854 (about 0.86 percent). Weights: 0.40, 0.33, 0.68, 2.58.
- Best epoch 20: validation mIoU 0.64 (run 1: 0.59). IoU: soil 0.82, bedrock 0.851, sand 0.627, big rock 0.263 (run 1: 0.0).
- Big rock: about 46 percent of real big rock pixels found, about 38 percent of big rock guesses correct. 52 percent still called bedrock.
- Soil, bedrock and sand got slightly worse. Scores jump a lot between epochs, and this is a single run.


### Why I used class weights
In run 1 the model got IoU 0.0 for big rock. Big rock is very rare, so ignoring it barely raises the average loss. In run 2 I gave each class a weight in the loss: 1 / sqrt(share of pixels), divided by the average weight. Rare classes get bigger weights. I chose the square root as a milder option than 1 / share. It is a heuristic that I have not tuned. A published alternative is median frequency balancing (used in the SegNet paper). I changed only the loss weights, so I can compare run 2 with run 1.

## 9. Run 3: 6,000 training photos 
- Only change from run 2: 6,000 training photos instead of 2,000.
- Best epoch 19: validation mIoU 0.71. IoU: soil 0.875, bedrock 0.881, sand 0.797, big rock 0.288.
- Big rock: about 57 percent of real pixels found, about 37 percent of guesses correct. Still weak.

## 10. Run 4
- All 14,446 training photos, 40 epochs, cosine learning rate schedule, class weights.
- This run was done after I had already seen the run 3 test scores. I chose it by validation only.
- Best epoch 35: validation mIoU 0.771 (run 3: 0.71). IoU soil 0.906, bedrock 0.904, sand 0.867, big rock 0.405.
- Big rock: about 74 percent of real pixels found, about 47 percent of guesses correct.


Expert test for run 4 (second look at the test set): min3 mIoU 0.762, min2 0.699, min1 0.652. Min3 IoU: soil 0.974, bedrock 0.924, sand 0.941, big rock 0.211. Run 3 min3 was 0.703.

## 11. Experiments (validation)
| Run | Change | mIoU | Big rock IoU |
|---|---|---|---|
| 1 | 2,000 photos, 20 epochs | 0.590 | 0.000 |
| 2 | added class weights | 0.640 | 0.263 |
| 3 | 6,000 photos | 0.710 | 0.288 |
| 4 | 14,446 photos, 40 epochs, cosine learning rate | 0.771 | 0.405 |

Class weights were 1 / sqrt(class share), scaled to average 1. I chose this as a simple rule and did not tune it.
Repeating the run 3 setup gave 0.699 instead of 0.71, so small differences can be chance.

![Training curves for run 4](training_curves.png)

## 12. Test results (expert labels, run 4)
| Labels | mIoU | Soil | Bedrock | Sand | Big rock |
|---|---|---|---|---|---|
| min3 (all 3 experts agree) | 0.762 | 0.974 | 0.924 | 0.941 | 0.211 |
| min2 | 0.699 | 0.947 | 0.859 | 0.905 | 0.083 |
| min1 | 0.652 | 0.902 | 0.786 | 0.830 | 0.091 |

I tested twice. Run 3 scored 0.703 (min3). Run 4 came after I had seen that score,
so its test result is not a completely fresh one. I chose run 4 using validation only.

![Photo, expert mask and model guess](test_examples.png)

In this picture: tan is soil, grey is bedrock, orange is sand, blue is big rock, black is unlabelled.

## 13. From masks to hazards
Sand and big rock regions of at least 100 pixels are flagged.
Risk score = 0.5 x sand % + 1.0 x big rock %. It is an experiment with weights I did not validate.

## 14. Limitations
- **Big rock:** on min3 the model finds 98% of rock pixels, but only 21% of its rock guesses are right.
- File names come in two styles, so the photo grouping may be uneven. I have not verified it.
- The same 300 validation photos chose every model, so validation scores are a bit optimistic.
- Photos are shrunk to 256 x 256, which may hide small rocks.
- A photo cannot show depth, slope or soil strength.

## 15. What I learned
- Look at the data before training.
- A test can pass for the wrong reason.
- High accuracy can hide a class the model never finds.
- More data helped more than anything else I tried.
