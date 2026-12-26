# Olympus Vision
AI terrain segmentation for Mars rover photos.

## What it does 
Takes a photo from the Curiosity rover and colours each pixel by terrain:
soil, bedrock, sand or big rock.

## Data
NASA/JPL AI4Mars dataset, version 0.6 (CC BY 4.0), Zenodo record 15995036.
The data is not in this repo. I use the Curiosity NavCam part (msl/ncam).
Labels: 0 soil, 1 bedrock, 2 sand, 3 big rock, 255 = no label.
Please cite the AI4Mars paper (Swan et al., CVPR Workshops 2021) if you use the data.

## Files
- visualize.py: colour a mask, count class percentages, draw it over a photo
- test_visualize.py: checks for visualize.py
- get_data.py: copies some photos and labels out of the zip
- split_data.py: makes the train / validation / test split
- check_masks.py: counts the pixel values in the masks
- show_samples.py: draws photo, mask and overlay side by side
- notes.md: my notes

## How it works 
- The photo is made greyscale and resized to 256 x 256.
- A small U-Net (483,204 weights) built with PyTorch labels every pixel.
- Sand and big rock regions of at least 100 pixels are flagged as hazards.
- A simple formula turns them into an experimental risk score.

## How I made this
I selftaught Python and deep learning. I took assistance from an AI called CLAUDE
which explained the ideas and helped me structure the project and also fix errors.

