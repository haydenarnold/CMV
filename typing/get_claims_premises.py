import glob
import os
import pandas as pd
import xml.etree.ElementTree as ET

def get_claims_premises():
    # Directories to search
    base_dirs = [
        "change-my-view-modes-master/v1.0/negative",
        "change-my-view-modes-master/v1.0/positive",
    ]

    records = []

    # Recursively search for XML files and extract <claim> and <premise> text
    for base in base_dirs:
        xml_files = glob.glob(os.path.join(base, "**", "*.xml"), recursive=True)
        for file_path in xml_files:
            try:
                tree = ET.parse(file_path)
                root = tree.getroot()
                # Iterate over all child elements to find claims and premises
                for elem in root.iter():
                    if elem.tag in {"claim", "premise"}:
                        text = "".join(elem.itertext()).strip()
                        if text:
                            records.append({"text": text, "type": elem.tag})
            except Exception as e:
                # Skip files that can't be parsed and continue
                print(f"Skipping {file_path}: {e}")

    # Create the final DataFrame
    df = pd.DataFrame(records, columns=["text", "type"])

    # Optionally save the whole thing
    df.to_csv("claims_and_premises.csv", index=False)