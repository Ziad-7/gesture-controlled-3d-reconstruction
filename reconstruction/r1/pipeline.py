import os
import json
from pathlib import Path
import cv2
import numpy as np

from .preprocessing import load_images, preprocess_images
from .preprocessing import load_masks, resize_masks
from .features import create_detector, extract_all_features
from .matching import iter_matches, match_all_pairs
from .evaluation import evaluate_all_pairs, save_evaluation
from .visualization import draw_keypoints, draw_matches, save_comparison


def image_info_row(i, name, image, resized, scale, is_dtu=False):
    return dict(
        image_id=i, filename=name, camera_id=int(Path(name).stem) if is_dtu else None,
        original_width=image.shape[1], original_height=image.shape[0],
        processed_width=resized.shape[1], processed_height=resized.shape[0],
        scale_x=scale[0], scale_y=scale[1],
    )


def save_image_info(image_names, images, resized_images, scale_factors, output_folder, is_dtu=False):
    image_info = [
        image_info_row(i, name, images[i], resized_images[i], scale_factors[i], is_dtu)
        for i, name in enumerate(image_names)
    ]

    path = os.path.join(output_folder, "images.json")
    with open(path, "w") as file:
        json.dump(image_info, file, indent=4)


def save_features(all_keypoints, all_descriptors, output_folder, start=0):
    os.makedirs(output_folder, exist_ok=True)

    for i in range(len(all_keypoints)):
        keypoints = all_keypoints[i]
        descriptors = all_descriptors[i]
        points = []

        for j in range(len(keypoints)):
            point = keypoints[j].pt
            points.append(point)

        points = np.array(points, dtype=np.float32).reshape(-1, 2)
        filename = str(start + i) + ".npz"
        path = os.path.join(output_folder, filename)

        if descriptors is None:
            np.savez_compressed(path, image_id=start + i, points=points)
        else:
            np.savez_compressed(
                path, image_id=start + i, points=points, descriptors=descriptors
            )


def save_matches(all_results, output_folder, on_saved=None):
    os.makedirs(output_folder, exist_ok=True)

    for count, result in enumerate(all_results, 1):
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
        if on_saved:
            on_saved(count)


def match_upload(folder, output, config, progress):
    """Produce the SIFT handoff for the viewer, without the research comparisons."""
    folder, output = Path(folder), Path(output)
    photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    n = len(photos)
    if n < 2:
        raise ValueError("At least two photos are required")
    detector = create_detector("SIFT", config)
    rows, keys, descriptors = [], [], []
    for i, path in enumerate(photos):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path.name}")
        resized, gray, scales = preprocess_images([image], config)
        rows.append(image_info_row(i, path.name, image, resized[0], scales[0]))
        points, desc = detector.detectAndCompute(gray[0], None)
        del image, resized, gray
        keys.append(points)
        descriptors.append(desc)
        save_features([points], [desc], output / "SIFT/features", start=i)
        if progress:
            progress(f"1/4  Features  {i + 1}/{n}")
    (output / "images.json").write_text(json.dumps(rows), encoding="utf-8")
    total = n * (n - 1) // 2

    def update(count):
        if progress and (count == total or count % max(1, total // 500) == 0):
            progress(f"1/4  Matching pairs  {count}/{total}")

    update(0)
    save_matches(iter_matches(keys, descriptors, "SIFT", config), output / "SIFT/matches", update)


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
