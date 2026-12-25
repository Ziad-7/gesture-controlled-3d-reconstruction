import cv2


def create_detector(method, config):

    if method == "SIFT":

        number_of_features = config["sift_features"]

        detector = cv2.SIFT_create(
            nfeatures=number_of_features
        )

    elif method == "ORB":

        number_of_features = config["orb_features"]

        detector = cv2.ORB_create(
            nfeatures=number_of_features
        )

    else:
        raise ValueError("Unsupported feature extraction method")

    return detector


def extract_features(image, detector, mask=None):

    keypoints, descriptors = detector.detectAndCompute(
        image, mask
    )

    return keypoints, descriptors


def extract_all_features(gray_images, detector, masks=None):

    all_keypoints = []
    all_descriptors = []

    if masks is not None:
        if len(gray_images) != len(masks):
            raise ValueError("Image and mask counts do not match")

    for i in range(len(gray_images)):

        image = gray_images[i]

        mask = None

        if masks is not None:
            mask = masks[i]

        keypoints, descriptors = extract_features(
            image, detector, mask
        )

        all_keypoints.append(keypoints)
        all_descriptors.append(descriptors)

    return all_keypoints, all_descriptors
