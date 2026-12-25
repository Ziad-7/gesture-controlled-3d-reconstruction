import os
import json
import numpy as np

from .preprocessing import load_images, preprocess_images
from .preprocessing import load_masks, resize_masks
from .features import create_detector, extract_all_features
from .matching import match_all_pairs
from .evaluation import evaluate_all_pairs, save_evaluation
from .visualization import draw_keypoints, draw_matches, save_comparison


def save_image_info(image_names, images, resized_images, scale_factors, output_folder, is_dtu=False):
    image_info = []

    for i in range(len(images)):
        info = {}
        info["image_id"] = i
        info["filename"] = image_names[i]

        if is_dtu:
            name = os.path.splitext(image_names[i])[0]
            info["camera_id"] = int(name)
        else:
            info["camera_id"] = None

        info["original_width"] = images[i].shape[1]
        info["original_height"] = images[i].shape[0]
        info["processed_width"] = resized_images[i].shape[1]
        info["processed_height"] = resized_images[i].shape[0]
        info["scale_x"] = scale_factors[i][0]
        info["scale_y"] = scale_factors[i][1]
        image_info.append(info)

    path = os.path.join(output_folder, "images.json")
    with open(path, "w") as file:
        json.dump(image_info, file, indent=4)


def save_features(all_keypoints, all_descriptors, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for i in range(len(all_keypoints)):
        keypoints = all_keypoints[i]
        descriptors = all_descriptors[i]
        points = []

        for j in range(len(keypoints)):
            point = keypoints[j].pt
            points.append(point)

        points = np.array(points, dtype=np.float32).reshape(-1, 2)
        filename = str(i) + ".npz"
        path = os.path.join(output_folder, filename)

        if descriptors is None:
            np.savez_compressed(path, image_id=i, points=points)
        else:
            np.savez_compressed(
                path, image_id=i, points=points, descriptors=descriptors
            )


def save_matches(all_results, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for index in range(len(all_results)):
        result = all_results[index]
        i = result["image1"]
        j = result["image2"]
        filename = str(i) + "_" + str(j) + ".npz"
        path = os.path.join(output_folder, filename)

        np.savez_compressed(
            path,
            image1=i,
            image2=j,
            points1=result["points1"],
            points2=result["points2"],
            query_indices=result["query_indices"],
            train_indices=result["train_indices"],
            distances=result["distances"]
        )


def run_method(gray_images, image_names, method, config, output_folder, masks=None):
    method_folder = os.path.join(output_folder, method)
    features_folder = os.path.join(method_folder, "features")
    matches_folder = os.path.join(method_folder, "matches")

    detector = create_detector(method, config)
    keypoints, descriptors = extract_all_features(gray_images, detector, masks)
    save_features(keypoints, descriptors, features_folder)

    results = match_all_pairs(keypoints, descriptors, method, config)
    save_matches(results, matches_folder)

    evaluation = evaluate_all_pairs(results, image_names, keypoints, method)
    return keypoints, results, evaluation


def run_pipeline(input_folder, output_folder, config, is_dtu=False):
    os.makedirs(output_folder, exist_ok=True)
    masks = None

    if is_dtu:
        image_folder = os.path.join(input_folder, "image")
        mask_folder = os.path.join(input_folder, "mask")
        max_views = config["max_views"]
        images, image_names = load_images(image_folder, max_views)

        if config["use_masks"]:
            masks = load_masks(mask_folder, image_names)
    else:
        images, image_names = load_images(input_folder)

    resized_images, gray_images, scale_factors = preprocess_images(images, config)

    if masks is not None:
        masks = resize_masks(masks, resized_images)

    save_image_info(
        image_names, images, resized_images, scale_factors, output_folder, is_dtu
    )

    sift_keypoints, sift_results, sift_evaluation = run_method(
        gray_images, image_names, "SIFT", config, output_folder, masks
    )
    orb_keypoints, orb_results, orb_evaluation = run_method(
        gray_images, image_names, "ORB", config, output_folder, masks
    )

    comparison = sift_evaluation + orb_evaluation
    csv_path = os.path.join(output_folder, "comparison.csv")
    save_evaluation(comparison, csv_path)

    visualization_folder = os.path.join(output_folder, "visualizations")
    os.makedirs(visualization_folder, exist_ok=True)

    sift_image = draw_keypoints(resized_images[0], sift_keypoints[0])
    orb_image = draw_keypoints(resized_images[0], orb_keypoints[0])
    save_comparison(
        sift_image, orb_image, "SIFT Keypoints", "ORB Keypoints",
        os.path.join(visualization_folder, "keypoints.png")
    )

    best_index = 0
    for index in range(len(sift_results)):
        current_count = sift_results[index]["good_count"]
        best_count = sift_results[best_index]["good_count"]
        if current_count > best_count:
            best_index = index

    sift_pair = sift_results[best_index]
    orb_pair = orb_results[best_index]
    i = sift_pair["image1"]
    j = sift_pair["image2"]
    max_matches = config["max_display_matches"]

    sift_image = draw_matches(
        resized_images[i], resized_images[j], sift_keypoints[i], sift_keypoints[j],
        sift_pair["good_matches"], max_matches
    )
    orb_image = draw_matches(
        resized_images[i], resized_images[j], orb_keypoints[i], orb_keypoints[j],
        orb_pair["good_matches"], max_matches
    )
    save_comparison(
        sift_image, orb_image, "SIFT Matches", "ORB Matches",
        os.path.join(visualization_folder, "matches.png")
    )
