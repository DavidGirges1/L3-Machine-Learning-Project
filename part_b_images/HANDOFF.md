# TrashNet dataset acquisition — David → Abdallah

**David's scope:** fetch the **original** TrashNet archive, load and verify the image files, and produce a five-class image manifest. **Abdallah's next scope:** preprocessing and feature extraction.

## Run the notebook

1. Clone the repo and check out the feature branch (or main after merge):

   \`\`\`bash
   git clone https://github.com/DavidGirges1/L3-Machine-Learning-Project.git
   cd L3-Machine-Learning-Project
   \`\`\`

2. Install Python 3.10+ and the packages:

   \`\`\`bash
   python -m pip install -r part_b_images/requirements-data.txt
   \`\`\`

3. Launch Jupyter Lab:

   \`\`\`bash
   python -m jupyter lab
   \`\`\`

4. Open **part_b_images/01_trashnet_data_loading.ipynb** and select **Run All**. First run will download the original **dataset-original.zip (~3.6 GB)** from [Gary Thung and Mindy Yang's TrashNet](https://huggingface.co/datasets/garythung/trashnet/blob/main/dataset-original.zip). Allow disk space for both ZIP and extracted images.

   If network download fails, manually download the [original ZIP](https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-original.zip), save it to **part_b_images/datasets/dataset-original.zip** and rerun. If the raw folder already exists, download is skipped.

5. Confirm all notebook checks say **PASS**: 2,527 original photos across six folders and 2,390 selected photos across five classes. Files remain local:
   - Raw originals: **part_b_images/datasets/dataset-original/{class}/**
   - Generated CSV: **part_b_images/datasets/image_manifest.csv**

## Data interface for Abdallah

- The DataFrame named **manifest** has columns: relative_path, label, width, height, mode, format, size_bytes.
- The original images can be loaded with **Image.open(RAW_DIR / manifest.loc[0, "relative_path"])**.
- Selected classes: cardboard 403, glass 501, metal 410, paper 594, plastic 482; exclude **trash** (137) from the ML manifest.
- The raw photos and generated CSV are deliberately excluded from Git. Run the notebook locally to regenerate them.

## Responsibility boundary

No resizing, normalization, augmentation, train/test splitting, feature extraction, or model training is done in David's notebook. Abdallah owns those steps, with stratified classification splits and learned preprocessing fitted on training data only, as specified in AGENTS.md. Use a separate preprocessing notebook, reusing the original paths and manifest.

**Dataset citation:** Gary Thung and Mindy Yang, [TrashNet](https://github.com/garythung/trashnet).