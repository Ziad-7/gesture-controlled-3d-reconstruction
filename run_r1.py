import json
import os
import sys
import yaml

from reconstruction.r1.pipeline import run_pipeline


def load_config():
    with open("config.yaml", "r") as file:
        config = yaml.safe_load(file)

    return config


def load_splits():
    path = os.path.join("data", "objects", "splits.json")

    with open(path, "r") as file:
        splits = json.load(file)

    return splits


def process_object(object_name, config):
    dtu_folder = os.path.join("data", "dtu", object_name)
    custom_folder = os.path.join("data", "objects", object_name)
    output_folder = os.path.join("results", "r1", object_name)

    if os.path.isdir(dtu_folder):
        input_folder = dtu_folder
        is_dtu = True
    elif os.path.isdir(custom_folder):
        input_folder = custom_folder
        is_dtu = False
    else:
        print("Object does not exist:", object_name)
        return False

    print("Processing:", object_name)
    run_pipeline(input_folder, output_folder, config, is_dtu)
    print("Completed:", object_name)
    print("Results saved in:", output_folder)

    return True


def get_objects(folder):
    objects = []

    if not os.path.isdir(folder):
        return objects

    files = os.listdir(folder)
    files.sort()

    for i in range(len(files)):
        name = files[i]

        if name.startswith("."):
            continue

        path = os.path.join(folder, name)

        if os.path.isdir(path):
            objects.append(name)

    return objects


def main():
    if len(sys.argv) != 2:
        print("Usage: python run_r1.py <object_name>")
        print("Example: python run_r1.py keyboard")
        print("Example: python run_r1.py scan24")
        print("Example: python run_r1.py dtu")
        print("Example: python run_r1.py all")
        print("Example: python run_r1.py development")
        print("Example: python run_r1.py validation")
        print("Example: python run_r1.py test")
        return 1

    object_name = sys.argv[1]
    config = load_config()
    dtu_objects = get_objects("data/dtu")
    custom_objects = get_objects("data/objects")
    objects = []

    if object_name == "all":
        objects = dtu_objects.copy()

        for i in range(len(custom_objects)):
            name = custom_objects[i]

            if name not in objects:
                objects.append(name)

    elif object_name == "dtu":
        objects = dtu_objects

    elif object_name in ["development", "validation", "test"]:
        splits = load_splits()
        objects = splits[object_name]

    else:
        if object_name not in dtu_objects and object_name not in custom_objects:
            print("Unknown object:", object_name)
            return 1

        objects.append(object_name)

    if len(objects) == 0:
        print("No datasets found")
        return 1

    for i in range(len(objects)):
        success = process_object(objects[i], config)

        if not success:
            return 1

    print("R1 completed successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
