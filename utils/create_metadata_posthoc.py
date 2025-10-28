import numpy as np
from pathlib import Path
from tqdm import tqdm
import os

# Specify the directory containing the .npy files
directories = [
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

for directory in tqdm(directories, desc="Processing directories"):
    print(f"Processing directory: {directory}")
    print(f"Number of files in directory: {len(os.listdir(directory))}")
    # Collect paths of all .npy files in the directory
    directory_path = Path(directory)
    npy_files = list(directory_path.glob("*.npy"))

    # Create metadata in the same style as shown in terminal
    metadata = []
    for file in tqdm(npy_files, desc="Processing episodes"):
        # Load the .npy file to get its length
        # data = np.load(file)
        # length = len(data)

        metadata.append(
            {
                "path": str(file)
                # 'length': length
            }
        )

    # Save the metadata to metadata.npy
    metadata_path = directory_path / "metadata.npy"
    np.save(metadata_path, metadata)

    print(f"Metadata saved with {len(metadata)} episodes")
    print("Sample metadata entry:", metadata[0] if metadata else "No data")
