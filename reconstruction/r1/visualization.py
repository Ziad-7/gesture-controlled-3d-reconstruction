import cv2
import numpy as np
import matplotlib.pyplot as plt


def draw_keypoints(image, keypoints):
    result = cv2.drawKeypoints(
        image,
        keypoints,
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    return result


def draw_matches(image1, image2, keypoints1, keypoints2,
                 matches, max_matches):
    selected_matches = []
    number_of_matches = len(matches)

    if number_of_matches <= max_matches:
        selected_matches = matches
    else:
        step = number_of_matches / max_matches
        for i in range(max_matches):
            index = int(i * step)
            selected_matches.append(matches[index])

    result = cv2.drawMatches(
        image1,
        keypoints1,
        image2,
        keypoints2,
        selected_matches,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        matchesThickness=2
    )
    return result


def draw_inlier_matches(image1, image2, keypoints1,
                        keypoints2, matches, mask, max_matches):
    inlier_matches = []
    mask = np.asarray(mask).reshape(-1)

    if len(matches) != len(mask):
        raise ValueError("Matches and mask sizes do not match")

    for i in range(len(matches)):
        if mask[i] == 1:
            inlier_matches.append(matches[i])

    result = draw_matches(
        image1,
        image2,
        keypoints1,
        keypoints2,
        inlier_matches,
        max_matches
    )
    return result


def save_comparison(image1, image2, title1, title2, output_path):
    rgb1 = cv2.cvtColor(image1, cv2.COLOR_BGR2RGB)
    rgb2 = cv2.cvtColor(image2, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(14, 10))

    plt.subplot(2, 1, 1)
    plt.imshow(rgb1)
    plt.title(title1)
    plt.axis("off")

    plt.subplot(2, 1, 2)
    plt.imshow(rgb2)
    plt.title(title2)
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
