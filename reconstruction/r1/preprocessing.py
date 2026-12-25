import cv2
import os


def select_views(image_names, max_views):
    total_images = len(image_names)

    if max_views == 0 or max_views >= total_images:
        return image_names

    if max_views < 2:
        raise ValueError("At least two views are required")

    selected_names = []
    step = (total_images - 1) / (max_views - 1)

    for i in range(max_views):
        index = round(i * step)
        selected_names.append(image_names[index])

    return selected_names


def load_images(folder_path, max_views=0):
    images = []
    image_names = []

    files = os.listdir(folder_path)
    files.sort()

    for i in range(len(files)):
        filename = files[i]

        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image_names.append(filename)

    if len(image_names) < 2:
        raise ValueError("At least two images are required")

    image_names = select_views(image_names, max_views)

    for i in range(len(image_names)):
        filename = image_names[i]
        image_path = os.path.join(folder_path, filename)
        image = cv2.imread(image_path)

        if image is None:
            raise ValueError("Cannot read image: " + filename)

        images.append(image)

    return images, image_names


def resize_image(image, max_size):
    height = image.shape[0]
    width = image.shape[1]
    largest_side = max(height, width)

    if largest_side <= max_size:
        return image, 1.0, 1.0

    scale = max_size / largest_side
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized_image = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    scale_x = new_width / width
    scale_y = new_height / height

    return resized_image, scale_x, scale_y


def convert_to_grayscale(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray_image


def enhance_contrast(image):
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    enhanced_image = clahe.apply(image)
    return enhanced_image


def denoise_image(image):
    filtered_image = cv2.GaussianBlur(image, (3, 3), 0)
    return filtered_image


def preprocess_images(images, config):
    resized_images = []
    gray_images = []
    scale_factors = []

    max_size = config["max_image_size"]

    for i in range(len(images)):
        image = images[i]
        resized, scale_x, scale_y = resize_image(image, max_size)
        gray = convert_to_grayscale(resized)

        if config["apply_contrast_enhancement"]:
            gray = enhance_contrast(gray)

        if config["apply_denoising"]:
            gray = denoise_image(gray)

        resized_images.append(resized)
        gray_images.append(gray)
        scale_factors.append((scale_x, scale_y))

    return resized_images, gray_images, scale_factors


def load_masks(mask_folder, image_names):
    masks = []

    for i in range(len(image_names)):
        image_name = image_names[i]
        name = os.path.splitext(image_name)[0]
        image_id = int(name)
        mask_name = str(image_id).zfill(3) + ".png"
        mask_path = os.path.join(mask_folder, mask_name)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if mask is None:
            raise ValueError("Cannot read mask: " + mask_name)

        threshold, mask = cv2.threshold(
            mask, 127, 255, cv2.THRESH_BINARY
        )

        masks.append(mask)

    return masks


def resize_masks(masks, resized_images):
    resized_masks = []

    if len(masks) != len(resized_images):
        raise ValueError("Image and mask counts do not match")

    for i in range(len(masks)):
        height = resized_images[i].shape[0]
        width = resized_images[i].shape[1]

        mask = cv2.resize(
            masks[i],
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

        resized_masks.append(mask)

    return resized_masks
