
# =====================================================================
# PERSON 2 - COLOR AND WATER-TYPE ESTIMATOR       (Lectures 1-2)
# File: m2_water_type.py       Start from: estimate_water(), gray_world()
# =====================================================================
# TODO 2.1  Study color spaces: look at RGB, HSV and LAB channels of the test set
# TODO 2.2  Improve estimate_water(): features = mean B/G/R, ratios, contrast,
#           dark channel. Report accuracy on the test set (target > 90%)
# TODO 2.3  Check gray_world(): does it over-correct blue water? Fix the gain limit
# TODO 2.4  Test on REAL SubPipe frames and retune the thresholds
# TODO 2.5  Stretch goal: train a Random Forest (scikit-learn) on the same
#           features and compare accuracy with the rules
def estimate_water(img):
    """Return (water_type, murk) where type is 'air'|'blue'|'green'|'cloudy', murk 0..1."""
    return "air", 0.0  # TODO replace


def gray_world(img):
    """Color-cast correction (white balance)."""
    return img.copy()  # TODO replace

