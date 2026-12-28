import cv2
import numpy as np


def generate_pairs(number_of_images):
    pairs = []

    for i in range(number_of_images):
        for j in range(i + 1, number_of_images):
            pairs.append((i, j))

    return pairs


def create_matcher(method):
    if method == "SIFT":
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    elif method == "ORB":
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    else:
        raise ValueError("Unsupported matching method")

    return matcher


def match_descriptors(descriptors1, descriptors2, matcher):
    if descriptors1 is None or descriptors2 is None:
        return []

    if len(descriptors1) == 0 or len(descriptors2) < 2:
        return []

    matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
    return matches


def ratio_test(matches, threshold):
    good_matches = []

    for i in range(len(matches)):
        if len(matches[i]) < 2:
            continue

        best_match = matches[i][0]
        second_match = matches[i][1]

        if best_match.distance < threshold * second_match.distance:
            good_matches.append(best_match)

    return good_matches


def extract_matched_points(keypoints1, keypoints2, good_matches):
    points1 = []
    points2 = []
    query_indices = []
    train_indices = []
    distances = []

    for i in range(len(good_matches)):
        match = good_matches[i]
        index1 = match.queryIdx
        index2 = match.trainIdx

        point1 = keypoints1[index1].pt
        point2 = keypoints2[index2].pt

        points1.append(point1)
        points2.append(point2)
        query_indices.append(index1)
        train_indices.append(index2)
        distances.append(match.distance)

    points1 = np.array(points1, dtype=np.float32).reshape(-1, 2)
    points2 = np.array(points2, dtype=np.float32).reshape(-1, 2)
    query_indices = np.array(query_indices, dtype=np.int32)
    train_indices = np.array(train_indices, dtype=np.int32)
    distances = np.array(distances, dtype=np.float32)

    return points1, points2, query_indices, train_indices, distances


def match_all_pairs(all_keypoints, all_descriptors, method, config):
    return list(iter_matches(all_keypoints, all_descriptors, method, config))


def iter_matches(all_keypoints, all_descriptors, method, config):
    from itertools import combinations

    number_of_images = len(all_keypoints)
    matcher = create_matcher(method)

    if method == "SIFT":
        threshold = config["sift_ratio_threshold"]
    else:
        threshold = config["orb_ratio_threshold"]

    for i, j in combinations(range(number_of_images), 2):

        matches = match_descriptors(
            all_descriptors[i],
            all_descriptors[j],
            matcher
        )

        good_matches = ratio_test(matches, threshold)

        data = extract_matched_points(
            all_keypoints[i],
            all_keypoints[j],
            good_matches
        )

        result = {}
        result["image1"] = i
        result["image2"] = j
        result["points1"] = data[0]
        result["points2"] = data[1]
        result["query_indices"] = data[2]
        result["train_indices"] = data[3]
        result["distances"] = data[4]
        result["knn_count"] = len(matches)
        result["good_count"] = len(good_matches)
        result["good_matches"] = good_matches

        yield result
