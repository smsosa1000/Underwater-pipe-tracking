# PipeFollow

**Adaptive Image Correction for Underwater Pipeline Tracking on a Low-Cost Raspberry Pi**

CSE281 Digital Image Processing, Galala University. Instructor: Dr. Ashgan Hussein.

## What it does

Underwater, water absorbs and scatters light, so camera images turn blue, green or foggy, and a robot can lose sight of a pipe. This project:

1. Looks at an image and decides the water type (clear, blue, green or cloudy) and how murky it is.
2. Corrects the image with the steps that suit that water.
3. Finds the pipe's centerline and measures how far off-center it is.
4. Turns that into a steering command (for example "turn right 12 degrees, forward 15 cm") for a rover.

The pipe is a stand-in for subsea internet cables. The water conditions are simulated on real pipeline images (SubPipe dataset). The rover runs on land, so it demonstrates the vision pipeline in real time and is not an underwater test.

## Requirements

| Item | Needed | Tested with |
|---|---|---|
| Python | 3.9 or newer | 3.12 |
| numpy | 1.24+ | 2.5 |
| opencv-python | 4.8+ | 5.0 |
| scikit-learn | 1.3+ | 1.9 |
| matplotlib | 3.7+ | 3.11 |
| gpiozero | Raspberry Pi only | not tested here |

The lower versions are what we expect to work. We only tested the "Tested with" column.

```
python -m pip install -r requirements.txt
```

## Setup

1. Clone the repository (code only).
2. Download `subpipe_sample.zip` from the link in the team chat. Create a `data` folder in the project and unzip it so you have `data/sample/images/`, `data/sample/masks/` and `data/sample/ground_truth.csv`.
3. Run every command below from the project root folder (the one that contains `main.py`).

Making the sample from the original dataset (one person, one time): set `ZIP_PATH` inside `Docs/dataprep.py`, then run `python Docs/dataprep.py`. It creates `data/sample/images`, `masks` and `ground_truth.csv`.

## Project structure

```
main.py                 full pipeline, demo and experiment
common.py               shared helpers (paths, saving, montage)
m1_simulator.py         water simulator and the test set
m2_water_type.py        water-type and murkiness estimator, white balance
m3_contrast.py          contrast stretching, histogram equalization, CLAHE, sharpening
m4_denoise_dehaze.py    median, bilateral, Gaussian filters, dehazing
m5_edges_lines.py       Canny, Sobel, Prewitt edges, Hough line (classical baseline)
m6_segmentation.py      pipe segmentation: learned Random Forest (main detector), Otsu, K-means
m7_freq_compress.py     Fourier spectrum, high-pass filter, JPEG-style compression
m8_steering.py          pipe position to steering command
diagnose.py             checks pipe angles and draws true vs detected line on clean frames
rover.py                rover motors and live camera loop
Docs/dataprep.py        builds data/sample from the original SubPipeMini.zip
data/                   not on GitHub (images, masks, test set, trained model)
results/                created automatically, not on GitHub
```

## Running each technique alone

Run in this order the first time: `m1`, `m2`, `m6`, then `main.py`. Later steps need the test set from `m1`, the water model from `m2` and the segmentation models from `m6`.

| Command | What it does | Look at |
|---|---|---|
| `python m1_simulator.py` | Builds the underwater test set (60 frames x 3 water types x 5 levels = 900 images) | `results/m1/water_grid.jpg` |
| `python m2_water_type.py` | Trains the water-type model (about 1 minute) and reports its accuracy | `results/m2/gray_world.jpg` |
| `python m3_contrast.py` | Compares stretching, equalization and CLAHE, plus unsharp masking | `results/m3/` |
| `python m4_denoise_dehaze.py` | Compares denoising filters (PSNR) and shows dehazing | `results/m4/` |
| `python m5_edges_lines.py` | Compares Canny, Sobel, Prewitt and the Hough line (a classical baseline; it fails on the real frames, which is a result to report) | `results/m5/` |
| `python m6_segmentation.py` | Trains the pixel classifier (two models, a few minutes the first time), then compares Otsu, K-means and the learned segmenter on IoU and pipe-found rate | `results/m6/` |
| `python m7_freq_compress.py` | Spectrum, high-pass filter, compression ratio vs PSNR | `results/m7/` |
| `python m8_steering.py` | Prints the steering command for a few frames | `results/m8/` |

## Running the whole pipeline

```
python main.py demo          saves every stage for 4 images in results/pipeline/
python main.py experiment    tracking success vs murkiness, saves the main plot
python main.py               both
```

Open `results/pipeline/<image>/all_stages.jpg` to see an image go from input to detection to compressed. The main result is `results/tracking_vs_murkiness.png`.

Pipeline order: estimate water type, median filter, white balance (blue and green water), dehaze, bilateral filter, CLAHE, unsharp masking, learned pipe segmentation, line fit, steering. Clear images are left untouched.

Why a learned detector: on the real SubPipe frames the pipe is a wide, soft, dark band, and the sand ripples have stronger edges than the pipe. Canny with Hough and plain thresholding both fail (see `m5` and the Otsu column in `m6`). So the detector is a Random Forest that classifies each pixel as pipe or not, using smoothed color, texture and local-darkness features, trained on the real masks of the training frames. The experiment compares two models that differ only in preprocessing: one trained and used on raw images, one on restored images.

## How to check that it works

1. **m1:** it prints the number of images written, and `water_grid.jpg` shows blue water losing red, green water turning green, and cloudy water fading to gray, more strongly at higher levels.
2. **m2:** type accuracy should be high for all three water types, clear frames should be recognised as clear, and the murk error should be small (about 0.1 or less). If not, the model is not matching your real frames. Send us the printout.
3. **m3 and m4:** CLAHE spreads the histograms without exploding the noise. Median and Gaussian PSNR are clearly above the noisy PSNR. Dehazed images look less foggy.
4. **m5 and m6:** m5 is expected to fail on real frames. In m6, look at the table: the learned segmenter should beat Otsu and K-means, and the learned model on restored images should beat the one on raw images. Check the saved pictures in `results/m6/`: the mask should cover the pipe band.
5. **m7:** compression ratio goes up and PSNR goes down as quality goes down.
6. **m8:** a pipe to the right of center gives "right", to the left gives "left".
7. **main experiment:** `tracking_vs_murkiness.png` has two rows. Top row: the fitted line is within 25 px of the true pipe at the bottom row (strict, because the pipe is about 100 px wide and the true line is itself fitted). Bottom row: the fitted line crosses the true pipe at mid-height (what matters for steering). Report both. Each point is only 60 images, so differences under about 0.12 are noise. The printout also shows water-type accuracy and time per image. On our synthetic stand-in data both lines stay near 100%, because the drawn pipe is easy. Only real frames can show whether restoration helps, so expect lower numbers and a gap that grows with murkiness. If the adaptive line is not above the raw line on real data, that is a result to report and investigate, not a bug to hide.

## Rover

Hardware plan: Raspberry Pi 4, USB camera, 6 DC motors on Cytron MDD3A drivers, 2S LiPo with fuse, emergency stop and buck converter (see the bill of materials).

**Do we need an .iso?** No. Flash Raspberry Pi OS (64-bit) onto the SD card with the Raspberry Pi Imager, then copy the project over and run `rover.py` with Python. Nothing else is needed.

**Is `rover.py` guaranteed to work?** No. The vision and steering parts are tested, and the motor logic was tested only in a simulated dry run. The GPIO pins, the wiring and the calibration numbers below must be confirmed on the real rover.

Install on the Pi:

```
sudo apt update
sudo apt install python3-opencv python3-numpy python3-sklearn python3-matplotlib python3-gpiozero git
```

Assumed wiring (change `LEFT_PINS` and `RIGHT_PINS` in `rover.py` to match yours): all left-side driver inputs A to GPIO 18 and B to GPIO 19, all right-side inputs A to GPIO 12 and B to GPIO 13, and the Pi ground connected to the driver ground. This assumes the MDD3A drivers are used in their two-PWM mode. If a motor spins the wrong way, swap its two wires.

Calibration (do this before trusting any command):

- `SPEED`: drive forward 2 seconds, measure the distance in cm, and divide by 2.
- `TURN_RATE`: spin in place for 1 second and measure the angle in degrees.
- `FOV_DEG` in `m8_steering.py`: the camera's horizontal field of view (check the camera spec). A wrong value scales every turn.

Run:

```
python rover.py dry        no motors, prints what it would do (try this first, on a laptop)
python rover.py            real motors
```

It waits for Enter, takes one photo, finds the line, prints the command, and moves. Set `SIMULATE = ("cloudy", 0.6)` inside `rover.py` to apply a virtual underwater filter to the live camera image. With `SIMULATE = None` it tracks a plain line (for example tape) on the floor.

Safety: test with the wheels off the ground first, keep the emergency stop in reach, check battery polarity before connecting, and keep turns and distances capped (`MAX_TURN`, `STEP_CM`).

## Known limitations

- The pipe angle in your sample is mostly 12 to 26 degrees from vertical (checked with `diagnose.py`), so the near-vertical assumption (`MAX_ANGLE` in `m5_edges_lines.py`) is fine.
- The learned detector was only tested here on synthetic stand-in data. Its real performance is whatever `python m6_segmentation.py` prints on your frames.
- The learned detector is trained on the first 70% of the recording and tested on the last 30%. If the seabed looks different later in the recording, scores drop.
- Thresholds were tuned on stand-in data. Retune on the real frames if results look wrong.
- The water model learns from SubPipe frames, which are already underwater. "Clear" here means "unmodified frame".
- White balance can over-correct images with a strong top-to-bottom fade.
- The compression demo works on grayscale. The compression ratio is estimated with zlib, not a full JPEG coder.
- The pipeline is a stand-in for cables, and damage and threat detection are future work.

## Team

| Name | ID |
|---|---|
| Khaled Nageh Khalifa Hanafi | 224103141 |
| Fatma Osama Fawzi Zaki | 224105600 |
| Kevin Harvey | 224100234 |
| Abdallah Ahmed | 224108049 |
| Manar Ibrahem | 224200139 |
| Samaa Mohamed Saleh Hussein Abdelhamid | 223101629 |
| Omar Mohamed Gamaleldin Masoud Khalifa | 223101614 |

## Acknowledgments

SubPipe is a public dataset of a submarine outfall pipeline, property of Oceanscan-MST. This dataset was acquired with a Light Autonomous Underwater Vehicle by Oceanscan-MST, within the scope of Challenge Camp 1 of the H2020 REMARO project. License: CC BY 4.0. DOI: 10.5281/zenodo.12666132
