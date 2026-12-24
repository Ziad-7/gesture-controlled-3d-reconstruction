import csv
import numpy as np


def calculate_percentage(part, total):
    if total == 0:
        return None

    percentage = (part / total) * 100
    return round(percentage, 2)


def count_inliers(mask):
    mask = np.asarray(mask).reshape(-1)
    count = 0

    for i in range(len(mask)):
        if mask[i] == 1:
            count += 1

    return count


def evaluate_pair(result, image_names, all_keypoints, method, mask=None):
    i = result["image1"]
    j = result["image2"]

    statistics = {}
    statistics["method"] = method
    statistics["image1"] = image_names[i]
    statistics["image2"] = image_names[j]
    statistics["features1"] = len(all_keypoints[i])
    statistics["features2"] = len(all_keypoints[j])
    statistics["knn_count"] = result["knn_count"]
    statistics["good_count"] = result["good_count"]

    statistics["retention_rate"] = calculate_percentage(
        result["good_count"],
        result["knn_count"]
    )

    statistics["inlier_count"] = None
    statistics["inlier_ratio"] = None

    if mask is not None:
        if np.asarray(mask).size != result["good_count"]:
            raise ValueError("Invalid RANSAC mask size")

        inliers = count_inliers(mask)
        statistics["inlier_count"] = inliers
        statistics["inlier_ratio"] = calculate_percentage(
            inliers,
            result["good_count"]
        )

    return statistics


def evaluate_all_pairs(all_results, image_names, all_keypoints, method, masks=None):
    evaluation = []

    for index in range(len(all_results)):
        result = all_results[index]
        mask = None

        if masks is not None:
            i = result["image1"]
            j = result["image2"]
            pair_id = (i, j)

            if pair_id in masks:
                mask = masks[pair_id]

        statistics = evaluate_pair(
            result,
            image_names,
            all_keypoints,
            method,
            mask
        )
        evaluation.append(statistics)

    return evaluation


def save_evaluation(evaluation, output_path):
    columns = [
        "method",
        "image1",
        "image2",
        "features1",
        "features2",
        "knn_count",
        "good_count",
        "retention_rate",
        "inlier_count",
        "inlier_ratio"
    ]

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for i in range(len(evaluation)):
            writer.writerow(evaluation[i])
