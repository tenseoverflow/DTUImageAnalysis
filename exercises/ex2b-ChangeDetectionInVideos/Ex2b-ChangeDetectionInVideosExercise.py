import sys

import cv2
import numpy as np
from skimage import img_as_ubyte
from skimage.util import img_as_float

T = 0.1
A = 5
Alpha = 0.85
# ex4: Changing alpha to lesser value makes background refresh faster. Changing alarm value to higher, makes the alarm text appear if that amount of percentage change is happening. Changing threshold higher makes the foreground pixels only appear when there's too much change in area.


def show_in_moved_window(win_name, img, x, y):
    """
    Show an image in a window, where the position of the window can be given
    """
    cv2.namedWindow(win_name)
    cv2.moveWindow(win_name, x, y)
    cv2.imshow(win_name, img)


def capture_from_camera_and_show_images():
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

    stop = False
    while not stop:
        ret, new_frame = cap.read()
        if not ret:
            print("Can't receive frame. Exiting ...")
            break

        # Transform image to gray scale and then to float, so we can do some processing
        new_frame_gray = cv2.cvtColor(new_frame, cv2.COLOR_BGR2GRAY)
        new_frame_gray = img_as_float(new_frame_gray)

        # Compute difference image
        dif_img = np.abs(new_frame_gray - background)

        thresholded_img = cv2.threshold(dif_img, T, 1.0, cv2.THRESH_BINARY)

        count_of_foreground_pixels = np.count_nonzero(thresholded_img[1])
        count_of_pixels = new_frame_gray.size

        percentage = count_of_foreground_pixels / count_of_pixels * 100

        # Put the FPS on the new_frame
        str_out = "fps"
        font = cv2.FONT_HERSHEY_COMPLEX
        cv2.putText(new_frame, str_out, (100, 100), font, 1, 255, 1)
        cv2.putText(
            new_frame, str(count_of_foreground_pixels), (180, 120), font, 1, 255, 1
        )
        cv2.putText(new_frame, str(dif_img.min()), (140, 140), font, 1, 255, 1)
        cv2.putText(new_frame, str(dif_img.max()), (220, 180), font, 1, 255, 1)

        if percentage > A:
            cv2.putText(new_frame, "ALARM", (50, 50), font, 1, 50, 1)

        # Display the resulting frame
        show_in_moved_window("Input", new_frame, 0, 10)
        show_in_moved_window("back", background, 10, 20)
        show_in_moved_window("dif", dif_img, 20, 30)
        show_in_moved_window("fore", img_as_ubyte(thresholded_img[1]), 30, 40)

        background = Alpha * background + (1 - Alpha) * new_frame_gray
        # Old frame is updated
        frame_gray = new_frame_gray

        if cv2.waitKey(1) == ord("q"):
            stop = True

    print("Stopping image loop")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    capture_from_camera_and_show_images()
