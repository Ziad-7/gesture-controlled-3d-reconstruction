import os
import sys
import yaml

from reconstruction.r1.pipeline import run_pipeline


def load_config():
    with open("config.yaml", "r") as file:
        config = yaml.safe_load(file)

    return config


def process_object(object_name, config):
    input_folder = os.path.join("data", "objects", object_name)
    output_folder = os.path.join("results", "r1", object_name)

    if not os.path.isdir(input_folder):
        print("Object folder does not exist:", input_folder)
        return False

    print("Processing object:", object_name)

    run_pipeline(input_folder, output_folder, config)

    print("Processing completed:", object_name)
    print("Results saved in:", output_folder)

    return True


def main():
    if len(sys.argv) != 2:
        print("Usage: python run_r1.py <object_name>")
        print("Example: python run_r1.py keyboard")
        print("Example: python run_r1.py all")
        return 1

    object_name = sys.argv[1]
    config = load_config()
    objects_folder = os.path.join("data", "objects")

    if not os.path.isdir(objects_folder):
        print("Objects folder does not exist")
        return 1

    objects = os.listdir(objects_folder)
    objects.sort()

    if object_name == "all":
        processed_count = 0

        for i in range(len(objects)):
            name = objects[i]
            folder = os.path.join(objects_folder, name)

            if os.path.isdir(folder):
                process_object(name, config)
                processed_count += 1

        if processed_count == 0:
            print("No object folders found")
            return 1

    else:
        if object_name not in objects:
            print("Unknown object:", object_name)
            return 1

        success = process_object(object_name, config)

        if not success:
            return 1

    print("R1 completed successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
