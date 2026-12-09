# =============================================================================
# Ex 3 – Pixelwise operations on video (Ex 16–18) – exam reference
# -----------------------------------------------------------------------------
# Learning objective                 -> function / formula                       -> where below
# 1  uint8 -> float                  -> img_as_float(img)  (0..255 -> 0..1)      -> [GAMMA]
# 2  float -> uint8                  -> img_as_ubyte(img)  (0..1 -> 0..255)      -> [GAMMA]
# 3  Linear histogram stretching     -> (f - f.min()) * (max_d - min_d) / (f.max() - f.min()) + min_d
#                                       (in ex3.ipynb, Ex 5)
# 4  Gamma mapping                   -> np.power(img_float, gamma); γ<1 brighter, γ>1 darker -> [GAMMA]
# 5  Threshold gray image            -> img_as_ubyte(img > thres)   (ex3.ipynb, Ex 9)
# 6  Otsu threshold                  -> skimage.filters.threshold_otsu(img)  (ex3.ipynb, Ex 11)
# 7  RGB thresholding                -> (r < ..) & (g > ..) & (b > ..)          -> [SIGNS – RGB]
# 8  RGB -> HSV                      -> color.rgb2hsv(img_rgb); H, S, V all in [0, 1] -> [SIGNS – HSV]
# 9  Show H, S, V channels           -> hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2] (ex3.ipynb, Ex 15)
# 10 HSV thresholding                -> red hue wraps: (h < 0.05) | (h > 0.95)  -> [SIGNS – HSV]
# 11 Pixelwise ops on a video stream -> loop: read -> BGR->RGB -> process -> imshow -> [VIDEO LOOP]
#
# Exercises (website readme):
#   Ex 16 run the script.
#   Ex 17 change the gray-scale processing (threshold, gamma, ...)  -> [GAMMA] (gamma_map, currently unused)
#   Ex 18 real-time DTU sign detection, binary output               -> [SIGNS] + [VIDEO LOOP]
#
# Gotchas: OpenCV frames are BGR -> flip with frame[:, :, ::-1] before skimage.
#          Binary (bool) image -> uint8 for imshow: img_as_ubyte(mask) or mask.astype(np.uint8) * 255.
# =============================================================================

import time

import cv2
import numpy as np
from skimage import color
from skimage.util import img_as_float, img_as_ubyte


def show_in_moved_window(win_name, img, x, y):
    """
    Show an image in a window, where the position of the window can be given
    """
    cv2.namedWindow(win_name)
    cv2.moveWindow(win_name, x, y)
    cv2.imshow(win_name, img)


# --- [GAMMA] Ex 17: gray-scale processing (uint8 -> float -> power -> uint8) ---
def gamma_map(img, gamma):
    input_image = img_as_float(img)

    output_image = np.power(input_image, gamma)

    return img_as_ubyte(output_image)


# --- [SIGNS] Ex 18: DTU sign detection (returns a binary/bool image) ---
def process_blue(img):
    return detect_dtu_signs(img, "blue")


def process_red(img):
    return detect_dtu_signs(img, "red")


def detect_dtu_signs(im_org, type, use_hsv=True):
    """
    Segment blue or red DTU signs. im_org must be RGB (not OpenCV BGR).
    use_hsv=True  -> threshold in HSV (robust to lighting, good for live camera)
    use_hsv=False -> threshold in RGB (ranges tuned on DTUSigns2.jpg)
    """
    if type not in ("blue", "red"):
        raise ValueError("type must be 'blue' or 'red'")

    # --- [SIGNS – HSV] RGB -> HSV, threshold on hue (+ saturation/value) ---
    if use_hsv:
        # rgb2hsv is slow, so only compute it when HSV is actually used
        hsv_img = color.rgb2hsv(im_org)
        hue = hsv_img[:, :, 0]
        saturation = hsv_img[:, :, 1]
        value = hsv_img[:, :, 2]

        if type == "blue":
            return (hue > 0.50) & (hue < 0.70) & (saturation > 0.50) & (value > 0.20)
        # Red lies at both ends of the circular hue scale
        return ((hue < 0.05) | (hue > 0.95)) & (saturation > 0.30) & (value > 0.20)

    # --- [SIGNS – RGB] threshold each colour channel (uint8 0..255) ---
    r_comp = im_org[:, :, 0]
    g_comp = im_org[:, :, 1]
    b_comp = im_org[:, :, 2]

    if type == "blue":
        return (
            (r_comp < 10)
            & (g_comp > 85)
            & (g_comp < 105)
            & (b_comp > 180)
            & (b_comp < 200)
        )
    return (
        (r_comp > 110)
        & (r_comp < 180)
        & (g_comp > 16)
        & (g_comp < 64)
        & (b_comp > 6)
        & (b_comp < 67)
    )


# --- [VIDEO LOOP] Ex 16–18: camera -> per-frame pixelwise processing -> display ---
def capture_from_camera_and_show_images():
    print("Starting image capture")

    print("Opening connection to camera")
    url = 0
    use_droid_cam = False
    if use_droid_cam:
        url = "http://192.168.1.120:4747/video"
    cap = cv2.VideoCapture(url)
    if not cap.isOpened():
        print("Cannot open camera")
        exit()

    print("Starting camera loop")
    # To keep track of frames per second using a high-performance counter
    old_time = time.perf_counter()
    fps = 0
    stop = False
    while not stop:
        ret, new_frame = cap.read()
        if not ret:
            print("Can't receive frame. Exiting ...")
            break

        # [VIDEO LOOP] Change from OpenCV BGR to scikit image RGB
        new_image = new_frame[:, :, ::-1]
        # [SIGNS] Ex 18 – binary masks (Ex 17: e.g. gamma_map(cv2.cvtColor(new_frame, cv2.COLOR_BGR2GRAY), 2))
        procy = process_red(new_image)
        proc_img = process_blue(new_image)

        # bool mask -> uint8 (0/255) -> 3-channel so it can be shown with imshow
        proc_img = cv2.cvtColor(
            proc_img.astype(np.uint8) * 255,
            cv2.COLOR_GRAY2BGR,
        )
        procy = cv2.cvtColor(
            procy.astype(np.uint8) * 255,
            cv2.COLOR_GRAY2BGR,
        )

        # update FPS - but do it slowly to avoid fast changing number
        new_time = time.perf_counter()
        time_dif = new_time - old_time
        old_time = new_time
        fps = fps * 0.95 + 0.05 * 1 / time_dif

        # Put the FPS on the new_frame
        str_out = f"fps: {int(fps)}"
        font = cv2.FONT_HERSHEY_COMPLEX
        cv2.putText(new_frame, str_out, (100, 100), font, 1, 255, 1)

        # Display the resulting frame
        show_in_moved_window("Input", new_frame, -500, 10)
        show_in_moved_window("red", procy, 600, 10)
        show_in_moved_window("blue", proc_img, 1200, 10)

        if cv2.waitKey(1) == ord("q"):
            stop = True

    print("Stopping image loop")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    capture_from_camera_and_show_images()
