from huggingface_hub import snapshot_download


def download_scan(scan_name):
    print("Downloading:", scan_name)

    files = [
        scan_name + "/image/*.png",
        scan_name + "/mask/*.png",
        scan_name + "/cameras.npz"
    ]

    snapshot_download(
        repo_id="turandai/gaussian-surfels-dtu",
        repo_type="dataset",
        local_dir="data/dtu",
        allow_patterns=files,
        max_workers=4
    )

    print("Download completed:", scan_name)


def main():
    scans = [
        "scan24",
        "scan37",
        "scan40",
        "scan55",
        "scan65"
    ]

    for i in range(len(scans)):
        download_scan(scans[i])

    print("All datasets downloaded successfully")


if __name__ == "__main__":
    main()
