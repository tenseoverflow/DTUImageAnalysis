# =============================================================================
# Ex 4 – Image filtering on video (Ex 11–12) – exam reference
# -----------------------------------------------------------------------------
# Learning objective                 -> function / formula                         -> where
# 1  Correlation image * filter      -> scipy.ndimage.correlate(img, weights)      (ex4.ipynb, Ex 1)
# 2  Border handling                 -> correlate(..., mode="reflect")  default
#                                       correlate(..., mode="constant", cval=10)   (ex4.ipynb, Ex 2)
# 3  Mean filter                     -> weights = np.ones([s, s]) / s**2; correlate (ex4.ipynb, Ex 3)
# 4  Median filter                   -> skimage.filters.median(img, np.ones([s, s])) -> [FILTER] (+ ex4.ipynb, Ex 4)
# 5  Gaussian filter                 -> skimage.filters.gaussian(img, sigma)       (ex4.ipynb, Ex 6–7)
# 6  Effect on noise                 -> Gaussian noise: mean/Gaussian smooth, median keeps edges
#                                       Salt & pepper (outliers): median removes it, mean smears it (ex4.ipynb, Ex 4–5)
# 7  Image edge                      -> place where intensity changes abruptly
# 8  Image gradient                  -> rate of intensity change in x / y; large at edges
# 9  Prewitt edges                   -> prewitt_h (horizontal edges), prewitt_v (vertical edges),
#                                       prewitt (combined magnitude, >= 0)         -> [EDGES] (+ ex4.ipynb, Ex 8–9)
# 10 Threshold edge image            -> threshold_otsu(edges); binary = edges > thres -> [THRESHOLD]
# 11 Automatic edge detector         -> smooth -> prewitt -> threshold             -> process_gray_image (+ ex4.ipynb, Ex 10)
# 12 Filters on a video stream       -> loop: read -> BGR->RGB -> gray -> process -> imshow -> [VIDEO LOOP]
# 13 Frame rate vs. filter           -> [FPS]; big median = slow (sorts every neighbourhood),
#                                       mean/Gaussian = fast (weighted sum)
#
# Exercises (website readme):
#   Ex 11 put your edge detector into process_gray_image          -> [FILTER] [EDGES] [THRESHOLD]
#   Ex 12 try different filters/sizes and watch the FPS            -> [FPS]
#
# Gotchas: OpenCV frames are BGR -> flip with frame[:, :, ::-1] before skimage.
#          rgb2gray returns float 0..1; return uint8 (img_as_ubyte) for imshow.
# =============================================================================

import time

import cv2
import numpy
from skimage import color
from skimage.filters import median, prewitt, threshold_otsu
from skimage.util import img_as_ubyte


def show_in_moved_window(win_name, img, x, y):
    """
    Show an image in a window, where the position of the window can be given
    """
    cv2.namedWindow(win_name)
    cv2.moveWindow(win_name, x, y)
    cv2.imshow(win_name, img)


# --- Ex 11: automatic edge detector (smooth -> prewitt -> threshold) ---
def process_gray_image(img):
    """
    Do a simple processing of an input gray scale image and return the processed image.
    # https://scikit-image.org/docs/stable/user_guide/data_types.html#image-processing-pipeline
    """
    # Do something here:
    proc_img = img.copy()

    # [FILTER] smooth to remove noise (Ex 12: try other sizes / gaussian / mean)
    footprint = numpy.ones([5, 5])
    proc_img = median(proc_img, footprint)

    # [EDGES] gradient magnitude (combined horizontal + vertical edges)
    proc_img = prewitt(proc_img)

    # [THRESHOLD] keep only the significant edges -> binary image
    otsu = threshold_otsu(proc_img)

    proc_img = proc_img > otsu

    return img_as_ubyte(proc_img)


def process_rgb_image(img):
    """
    Simple processing of a color (RGB) image
    """
    # Copy the image information so we do not change the original image
    proc_img = img.copy()
    r_comp = proc_img[:, :, 0]
    proc_img[:, :, 0] = 1 - r_comp
    return proc_img


# --- [VIDEO LOOP] Ex 11–12: camera -> gray -> filter -> display ---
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
    process_rgb = False
    while not stop:
        ret, new_frame = cap.read()
        if not ret:
            print("Can't receive frame. Exiting ...")
            break

        # Change from OpenCV BGR to scikit image RGB
        new_image = new_frame[:, :, ::-1]
        new_image_gray = color.rgb2gray(new_image)
        if process_rgb:
            proc_img = process_rgb_image(new_image)
            # convert back to OpenCV BGR to show it
            proc_img = proc_img[:, :, ::-1]
        else:
            proc_img = process_gray_image(new_image_gray)

        # [FPS] Ex 12 – update FPS - but do it slowly to avoid fast changing number
        new_time = time.perf_counter()
        time_dif = new_time - old_time
        old_time = new_time
        fps = fps * 0.95 + 0.05 * 1 / time_dif

        # Put the FPS on the new_frame
        str_out = f"fps: {int(fps)}"
        font = cv2.FONT_HERSHEY_COMPLEX
        cv2.putText(new_frame, str_out, (100, 100), font, 1, 255, 1)

        # Display the resulting frame
        show_in_moved_window("Input", new_frame, 0, 10)
        show_in_moved_window("Input gray", new_image_gray, 600, 10)
        show_in_moved_window("Processed image", proc_img, 1200, 10)

        if cv2.waitKey(1) == ord("q"):
            stop = True

    print("Stopping image loop")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    capture_from_camera_and_show_images()
