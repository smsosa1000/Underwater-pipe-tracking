
# =====================================================================
# PERSON 7 - FREQUENCY AND COMPRESSION            (Lectures 8, 10)
# File: m7_freq_compress.py    Start from: (new)  ALSO: paper editing
# =====================================================================
# TODO 7.1  Compute the 2D FFT, shift it, and show the log-magnitude spectrum
# TODO 7.2  Gaussian HIGH-pass filter to flatten uneven lighting; use IFFT to get
#           the image back; show before/after
# TODO 7.3  JPEG-style compression: 8x8 blocks, DCT, quantization (several quality
#           levels), inverse DCT
# TODO 7.4  Report compression ratio and PSNR per quality level; plot CR vs PSNR
# TODO 7.5  Test: does a compressed frame still track the pipe? (success rate vs quality)
# TODO 7.6  Edit the paper: keep one consistent voice, check the references
def highpass_gaussian(img, d0=30):
    return img.copy()  # TODO replace


def jpeg_compress(img, quality=50):
    """Return (reconstructed_image, compression_ratio, psnr)."""
    return img.copy(), 1.0, float("inf")  # TODO replace
