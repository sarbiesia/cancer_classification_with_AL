import os
import numpy as np
import pandas as pd
from PIL import Image

PRIMARY_FOLDER = "Train"   # change to your path
OUTPUT_CSV = "image_pixels_2.csv"
RESIZE_TO = (28, 28)  # resize ALL images to the same size

# ============================
# FUNCTION TO CONVERT IMAGE → ROW
# ============================

def image_to_pixel_row(image_path, label):
    # Load image
    img = Image.open(image_path).convert("L").resize(RESIZE_TO)

    # Convert to normalized array
    arr = np.asarray(img) / 255.0

    # Flatten
    flat = arr.flatten()

    # Column names pixel0000...
    columns = [f"pixel{str(i).zfill(4)}" for i in range(len(flat))]

    # Add label column
    columns.append("label")

    # Build row
    row = list(flat) + [label]

    return row, columns

# ============================
# MAIN LOOP — SCAN FOLDERS
# ============================

all_rows = []
column_names = None

for class_folder in os.listdir(PRIMARY_FOLDER):
    class_path = os.path.join(PRIMARY_FOLDER, class_folder)

    if not os.path.isdir(class_path):
        continue  # skip non-folders

    label = class_folder  # folder name = label

    for file in os.listdir(class_path):
        image_path = os.path.join(class_path, file)

        # skip non-images
        if not file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tiff")):
            continue

        row, columns = image_to_pixel_row(image_path, label)

        if column_names is None:
            column_names = columns  # set once

        all_rows.append(row)

        print(f"Processed: {image_path}")

# ============================
# SAVE TO CSV
# ============================

df = pd.DataFrame(all_rows, columns=column_names)
df.to_csv(OUTPUT_CSV, index=False)

print("\nDONE! CSV saved as:", OUTPUT_CSV)
