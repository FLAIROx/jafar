import numpy as np
from pathlib import Path
from tqdm import tqdm
import os

import numpy as np
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp
import os


def get_length(file_path):
    """Load a .npy file and return its path and length."""
    try:
        data = np.load(file_path, allow_pickle=True)
        return str(file_path), len(data)
    except Exception as e:
        return str(file_path), f"error: {e}"


if __name__ == "__main__":
    directories = [
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_500M_npy_arr_rec/npy/train",
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_250M_npy_arr_rec/npy/train"
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_10M_npy_arr_rec/npy/test/sample_subset"
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_10M_npy_arr_rec/npy/test/single_episode"
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_10M_npy_arr_rec/npy/test/ep_254/"
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_10M_npy_arr_rec/npy/test/ep_100/",
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_10M_npy_arr_rec/npy/test/ep_101/",
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_10M_npy_arr_rec/npy/test/ep_102/",
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_10M_npy_arr_rec/npy/test/ep_103/",
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_10M_npy_arr_rec/npy/test/ep_104/",
        # "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_10M_npy_arr_rec/npy/test/ep_105/",
        "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_500M_npy_arr_rec/npy/train",
    ]

    directory_path = Path(directories[0])
    npy_files = list(directory_path.glob("*.npy"))
    print(f"Found {len(npy_files)} .npy files")

    metadata = []
    total_length = 0

    # Use all available CPUs (or tune this if memory is tight)
    num_workers = os.cpu_count()

    with mp.Pool(processes=num_workers) as pool:
        for path, length in tqdm(
            pool.imap_unordered(get_length, npy_files, chunksize=16),
            total=len(npy_files),
            desc="Processing episodes",
        ):
            if isinstance(length, int):
                metadata.append({"path": path, "length": length})
                total_length += length
            else:
                print(f"Error reading {path}: {length}")

    # Save metadata
    metadata_path = directory_path / f"metadata_w_length_{len(npy_files)}.npy"
    np.save(metadata_path, metadata)

    print(f"\nMetadata saved with {len(metadata)} episodes")
    print(f"Total length: {total_length}")
    if metadata:
        print("Sample metadata entry:", metadata[0])
