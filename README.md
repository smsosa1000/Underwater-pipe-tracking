**Adaptive Image Correction for Underwater Pipeline Tracking on a Low-Cost Raspberry Pi**

CSE281 Digital Image Processing
Galala University
Supervised By: Dr. Ashgan Hussein

## Aim

Underwater, water absorbs and scatters light, so camera images turn blue, green or foggy. A robot that cannot see a pipe cannot follow it.

This project helps a low-cost robot **see an underwater pipe in murky water and work out where to steer**. The system:

1. Looks at each image and decides the water type (clear, blue, green or cloudy).
2. Corrects the image with the fix that suits that water.
3. Finds the pipe's centerline and measures how far off-center it is. This is the signal a robot would use to follow the pipe.

The goal is to protect and inspect underwater infrastructure. Underwater internet cables are the real motivation, but no public cable dataset exists. We therefore use a real underwater **pipeline** as a stand-in, since a pipe and a cable look alike to a camera.

## What is real and what is simulated

- **Real:** underwater pipeline images from the SubPipe dataset.
- **Simulated:** the water types and murkiness (we add them to the clean images in code, so we know the right answer).
- **Hardware (optional):** a rover with a Raspberry Pi and camera. It runs on land, so it is a demo of the vision pipeline and not an underwater test.

## Future work

- Detect damage to the cable or pipe.
- Detect nearby threats such as debris, fishing gear or animals.
- Real underwater testing with a waterproof housing.

## Image processing used

Noise models, color-channel analysis, gray-world white balance, contrast stretching, histogram equalization and CLAHE, unsharp masking, median and bilateral filters, Dark Channel Prior dehazing, Canny edge detection, Hough transform, Otsu thresholding and K-means segmentation, Fourier-domain filtering, and DCT/JPEG compression.

## Project structure

```
Underwater-pipe-tracking/
  main.py                   runs the whole pipeline
  m1_simulator.py           water simulator and test set
  m2_water_type.py          color analysis and water-type estimator
  m3_contrast.py            contrast and sharpening
  m4_denoise_dehaze.py      denoising and dehazing
  m5_edges_lines.py         edges and pipe line finding
  m6_segmentation.py        segmentation
  m7_freq_compress.py       frequency domain and compression
  Docs/                     notes and the data-prep script
  data/                     NOT on GitHub (see below)
```

## Getting started

**Install:**

```
python -m pip install numpy opencv-python matplotlib scikit-learn
```

## Team

| Name | ID |
|---|---|
| Khaled Nageh Khalifa Hanafi | 224103141 |
| Fatma Osama Fawzi Zaki | 224105600 |
| Kevin Harvey | 224100234 |
| Abdallah Ahmed | 224108049 |
| Manar Ibrahem | 224200139 |
| Samaa Mohamed Saleh | 223101629 |
| Omar Mohamed Gamaleldin Masoud Khalifa | 223101614 |

## Acknowledgments

SubPipe is a public dataset of a submarine outfall pipeline, property of Oceanscan-MST. This dataset was acquired with a Light Autonomous Underwater Vehicle by Oceanscan-MST, within the scope of Challenge Camp 1 of the H2020 REMARO project. License: CC BY 4.0. DOI: 10.5281/zenodo.12666132
