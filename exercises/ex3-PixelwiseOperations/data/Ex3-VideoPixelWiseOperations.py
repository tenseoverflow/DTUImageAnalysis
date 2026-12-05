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


def gamma_map(img, gamma):
    input_image = img_as_float(img)

    output_image = np.power(input_image, gamma)

    return img_as_ubyte(output_image)


def process_blue(img):
    proc_img = img.copy()

    return detect_dtu_signs(proc_img, "blue")


def process_red(img):
    proc_img = img.copy()

    return detect_dtu_signs(proc_img, "red")


def detect_dtu_signs(im_org, type):
    r_comp = im_org[:, :, 0]
    g_comp = im_org[:, :, 1]
    b_comp = im_org[:, :, 2]

    hsv_img = color.rgb2hsv(im_org)
    hue = hsv_img[:, :, 0]
    saturation = hsv_img[:, :, 1]
    value = hsv_img[:, :, 2]

    if type == "blue":
        rgb_segm = (
            (r_comp < 10)
            & (g_comp > 85)
            & (g_comp < 105)
            & (b_comp > 180)
            & (b_comp < 200)
        )
        # hsv_segm = (hue > 0.50) & (hue < 0.70) & (saturation > 0.50) & (value > 0.20)
    elif type == "red":
        rgb_segm = (
            (r_comp > 110)
            & (r_comp < 180)
            & (g_comp > 16)
            & (g_comp < 64)
            & (b_comp > 6)
            & (b_comp < 67)
        )
        # hsv_segm = ((hue < 0.05) | (hue > 0.95)) & (saturation > 0.30) & (value > 0.20)
    else:
        raise ValueError("type must be 'blue' or 'red'")

    segm = rgb_segm  # & hsv_segm
    return segm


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

        # Change from OpenCV BGR to scikit image RGB
        new_image = new_frame[:, :, ::-1]
        procy = process_red(new_image)
        proc_img = process_blue(new_image)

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
