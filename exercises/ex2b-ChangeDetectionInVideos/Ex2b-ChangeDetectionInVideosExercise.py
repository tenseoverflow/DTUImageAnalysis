# =============================================================================
# Ex 2b – Change detection in videos (exam reference)
# -----------------------------------------------------------------------------
# Learning objective            -> function / formula                        -> where below
# Access camera (webcam/phone)  -> cap = cv2.VideoCapture(0 or "http://IP:4747/video");
#                                  ret, frame = cap.read()                    -> [CAMERA]
# Colour -> gray                -> cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)     -> [STEP 1]
# Integer -> float              -> img_as_float(img)   (uint8 0..255 -> 0..1) -> [STEP 1]
# Float -> uint8                -> img_as_ubyte(img)   (0..1 -> 0..255)      -> [STEP 7]
# Absolute difference image     -> np.abs(new - background)                  -> [STEP 2]
# Frames per second (FPS)       -> n_frames / (time.time() - start_time)     -> [FPS]
#                                  (exam: fps = 1 / slowest step time; transfer time = bytes / speed)
# Text on image                 -> cv2.putText(img, text, (x, y), font, scale, colour, thickness)
#                                  colour is BGR: (0, 0, 255) = red           -> [STEP 6]
# Show + zoom on pixel values   -> cv2.imshow(win_name, img); zoom in the window -> [STEP 7]
# Binary image (threshold)      -> dif_img > T  or  cv2.threshold(dif_img, T, 1.0, cv2.THRESH_BINARY)[1]
#                                  (cv2.threshold returns (retval, image))     -> [STEP 3]
# Count changed pixels          -> np.sum(binary) or np.count_nonzero(binary) -> [STEP 4]
# Decision (alarm)              -> F = changed / total * 100;  if F > A: alarm -> [STEP 5]
# Background update             -> bg = alpha * bg + (1 - alpha) * new       -> [STEP 8]
# Stop                          -> cv2.waitKey(1) == ord("q")                -> [STEP 9]
#
# Parameters:
#   alpha = background "memory" (high = slow update)        readme start: 0.95
#   T     = per-pixel intensity threshold on dif_img (0..1)  readme start: 0.1
#   A     = alarm level, fraction/percent of changed pixels  readme start: 0.05 (= 5 %)
#
# Exercises (website readme): Ex 1 run the script, Ex 2 find the gray-scale
# conversion (cv2.cvtColor), Ex 3 implement the program below, Ex 4 change
# alpha/T/A, Ex 5 zoom in the imshow window, Ex 6 putText info + coloured text.
# =============================================================================

import sys
import time

import cv2
import numpy as np
from skimage import img_as_ubyte
from skimage.util import img_as_float

# --- Parameters (Ex 4: try changing these) ---
T = 0.1
A = 5
Alpha = 0.85
# ex4: Changing alpha to lesser value makes background refresh faster. Changing alarm value to higher, makes the alarm text appear if that amount of percentage change is happening. Changing threshold higher makes the foreground pixels only appear when there's too much change in intensity, more than T.


def show_in_moved_window(win_name, img, x, y):
    """
    Show an image in a window, where the position of the window can be given
    """
    cv2.namedWindow(win_name)
    cv2.moveWindow(win_name, x, y)
    cv2.imshow(win_name, img)


def capture_from_camera_and_show_images():
    # --- [CAMERA] Connect to camera (0 = webcam, url = phone with DroidCam) ---
    print("Opening connection to camera")
    url = 0
    use_droid_cam = False
    if use_droid_cam:
        url = "http://192.168.1.120:4747/video"
    cap = cv2.VideoCapture(url)
    # cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        sys.exit()

    # --- [BACKGROUND] Acquire first image -> gray -> float = initial background ---
    print("Starting camera loop")
    # Get first image
    ret, frame = cap.read()
    # if frame is read correctly ret is True
    if not ret:
        print("Can't receive frame")
        sys.exit()

    # Transform image to gray scale and then to float, so we can do some processing. So this is `I_new`
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_gray = img_as_float(frame_gray)

    background = frame_gray

    # --- [FPS] Keep track of frames per second: frames processed / seconds elapsed ---
    start_time = time.time()
    n_frames = 0

    # --- [LOOP] ---
    stop = False
    while not stop:
        # --- [STEP 1] New image -> gray (cvtColor) -> float (img_as_float) = I_new ---
        ret, new_frame = cap.read()
        if not ret:
            print("Can't receive frame. Exiting ...")
            break

        # Transform image to gray scale and then to float, so we can do some processing
        new_frame_gray = cv2.cvtColor(new_frame, cv2.COLOR_BGR2GRAY)
        new_frame_gray = img_as_float(new_frame_gray)

        # --- [STEP 2] Absolute difference image (float) ---
        # Compute difference image
        dif_img = np.abs(new_frame_gray - background)

        # --- [STEP 3] Binary image: threshold dif_img with T ---
        thresholded_img = cv2.threshold(dif_img, T, 1.0, cv2.THRESH_BINARY)

        # --- [STEP 4] Count changed (foreground) pixels ---
        count_of_foreground_pixels = np.count_nonzero(thresholded_img[1])
        count_of_pixels = new_frame_gray.size

        # --- [STEP 5] Percentage of changed pixels F (compared with A below) ---
        percentage = count_of_foreground_pixels / count_of_pixels * 100

        # --- [STEP 6] putText: info on the image (Ex 6) + alarm text ---
        # [FPS] count this frame and compute average FPS since start
        n_frames = n_frames + 1
        elapsed_time = time.time() - start_time
        fps = int(n_frames / elapsed_time)

        # Put the FPS on the new_frame
        str_out = f"fps: {fps}"
        font = cv2.FONT_HERSHEY_COMPLEX
        cv2.putText(new_frame, str_out, (100, 100), font, 1, 255, 1)
        cv2.putText(
            new_frame, str(count_of_foreground_pixels), (180, 120), font, 1, 255, 1
        )
        cv2.putText(new_frame, str(dif_img.min()), (140, 140), font, 1, 255, 1)
        cv2.putText(new_frame, str(dif_img.max()), (220, 180), font, 1, 255, 1)

        if percentage > A:
            cv2.putText(new_frame, "ALARM", (260, 220), font, 1, (0, 0, 255), 1)  # BGR

        # --- [STEP 7] Show input, background, difference and binary (binary -> img_as_ubyte) ---
        # Display the resulting frame
        show_in_moved_window("Input", new_frame, 0, 10)
        show_in_moved_window("back", background, 10, 20)
        show_in_moved_window("dif", dif_img, 20, 30)
        show_in_moved_window("fore", img_as_ubyte(thresholded_img[1]), 30, 40)

        # --- [STEP 8] Update background: alpha * old + (1 - alpha) * new ---
        background = Alpha * background + (1 - Alpha) * new_frame_gray

        # --- [STEP 9] Stop on 'q' ---
        if cv2.waitKey(1) == ord("q"):
            stop = True

    print("Stopping image loop")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    capture_from_camera_and_show_images()
