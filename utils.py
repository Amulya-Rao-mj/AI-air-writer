import numpy as np
import cv2

def trajectory_to_image(points):

    canvas = np.zeros((480,640), dtype=np.uint8)

    for i in range(1, len(points)):
        cv2.line(canvas, points[i-1], points[i], 255, 5)

    img = cv2.resize(canvas, (28,28))

    img = img/255.0

    img = np.expand_dims(img, axis=0)

    img = np.expand_dims(img, axis=0)

    return img