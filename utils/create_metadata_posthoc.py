import numpy as np
from pathlib import Path
from tqdm import tqdm

# Specify the directory containing the .npy files
directory = Path(
    "/fast/project/HFMI_SynergyUnit/jafar_ws/data/coinrun/array_records_250M_npy_arr_rec/npy/train"
)

# Collect paths of all .npy files in the directory
npy_files = list(directory.glob("*.npy"))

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
metadata_path = directory / "metadata.npy"
np.save(metadata_path, metadata)

print(f"Metadata saved with {len(metadata)} episodes")
print("Sample metadata entry:", metadata[0] if metadata else "No data")
