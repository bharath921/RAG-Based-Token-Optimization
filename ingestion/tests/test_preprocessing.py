import pathlib as path
import cv2

image_path = path.Path("outputs/page_18_original.png")

image = cv2.imread(str(image_path))

if image is None:
    print(f"Failed to load image from {image_path}")

else:
    print(f"Image loaded successfully from {image_path}")

    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray_path = path.Path("outputs/page_18_gray.png")
    gray_saved = cv2.imwrite(str(gray_path), gray_image)

    adaptive_image = cv2.adaptiveThreshold(
        gray_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    adaptive_path = path.Path("outputs/page_18_adaptive.png")
    adaptive_saved = cv2.imwrite(str(adaptive_path), adaptive_image)

    if gray_saved and adaptive_saved:
        print("Both images saved successfully")
    else:
        print("One or more images could not be saved")