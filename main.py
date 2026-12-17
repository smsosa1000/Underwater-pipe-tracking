import numpy as np
import cv2
# =====================================================================
# MAIN - run
# =====================================================================
def run_pipeline(img):
    water, murk = estimate_water(img)              
    out = denoise(img, "median")                  
    if water in ("blue", "green"):
        out = gray_world(out)                      
    if water != "air":
        out = dehaze(out)                         
        out = enhance_contrast(out, "clahe")     
    x, edges = detect_pipe(out)                
    return water, x


if __name__ == "__main__":
    test = np.zeros((480, 640, 3), np.uint8)
    print("Pipeline runs:", run_pipeline(test))
