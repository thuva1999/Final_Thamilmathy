# CottonCare

A first-check assistant for cotton farmers in Uzbekistan. Take or upload a photo of a cotton leaf. The app says which disease, pest or stress problem the leaf most likely has, and how sure it is. It then gives short, source-based advice in **Uzbek, Russian or English**.

> CottonCare is a first check, not a replacement for an agronomist.

CSAI-3210 Introduction to AI, final project, Webster University in Tashkent (Fall 2026).


**Live app:** [https://cottoncare.streamlit.app/](https://cottoncare.streamlit.app/) (works in a phone browser)

## How it works
1. **Computer vision:** a fine-tuned MobileNetV3 (PyTorch, ImageNet weights) classifies the leaf photo and gives its top 3 classes with confidence.
2. **Confidence rule:** a threshold chosen on the validation set decides between a *diagnosis*, a *"possibly A or B"* answer, or *"please take a clearer photo"*.
3. **Language model with retrieval (RAG):** the predicted class looks up rows in a cotton disease treatment table. A pretrained LLM turns those rows into advice in four parts: what it is, what to do now, how to prevent it, and when to call an agronomist. Without an API key, the app shows the table row directly.

## Setup (Windows, PowerShell, CPU only)
```powershell
# 1. Python 3.14 must be installed (python.org)

# 2. Get the code
git clone https://github.com/thuva1999/Final_Thamilmathy.git
cd Final_Thamilmathy

# 3. Create and activate the virtual environment
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 4. Install the libraries
python -m pip install --upgrade pip
pip install -r requirements-dev.txt   # app only: requirements.txt

# 5. (Optional) LLM key: copy the example and put your key inside
Copy-Item .env.example .env

# 6. Check everything
python src/check_setup.py
```
If PowerShell blocks `Activate.ps1`, run this once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

## Run the app
```powershell
streamlit run app.py
```
It opens at http://localhost:8501. It needs `models/cottoncare_model.pt` (made by
`src/train_cnn.py` + `src/evaluate.py`). Without an LLM key the advice is shown
directly from the knowledge base.

App tabs: **Check a leaf** (photo → result → advice), **My checks** (results of this
browser session only, nothing saved), **Weather** (Open-Meteo forecast for the regional
centre + a simple "can I spray now?" rule: wind ≤ 15 km/h, gusts ≤ 25 km/h, rain chance
< 50% for 6 hours; app rule based on KB018), **Calendar** (season tasks by crop stage
from `data/crop_calendar.csv`; every task cites knowledge-base rows; months are
approximate) and **About**. Weather data: [Open-Meteo.com](https://open-meteo.com/),
CC BY 4.0, no API key needed.

## Deploy (Streamlit Community Cloud, free)
The repo already holds everything the app needs online: `app.py`, `src/`,
`models/cottoncare_model.pt` + `models/model_info.json` + `models/unknown_check.npz`, `data/knowledge_base.csv`,
`.streamlit/config.toml` and the app-only `requirements.txt`. No images are uploaded.

1. Go to https://share.streamlit.io and sign in with the GitHub account that owns this repo.
2. **Create app** → **Deploy a public app from GitHub**:
   repository `thuva1999/Final_Thamilmathy`, branch `main`, main file `app.py`;
   choose an app URL, e.g. `cottoncare`.
3. **Advanced settings**: Python version **3.12**. In **Secrets** paste
   (with your own key):
   ```toml
   LLM_API_KEY = "your-gemini-key"
   ```
4. **Deploy**. The first build takes about 5–10 minutes (PyTorch download).

Notes: everyone who uses the public app uses your free Gemini quota (do not enable
billing on that key); when the quota is used up the app shows the knowledge-base
rows instead. A free app sleeps after some days without visitors; opening the link
wakes it up in about a minute.

## Datasets (download by hand; images are not in this repo)
Download each dataset from Mendeley Data and unzip it into the folder shown. Keep the folder names inside the zip as they are.

| Dataset | Use in this project | Unzip into |
|---|---|---|
| SAR-CLD-2024 (**Original** images only) | train / validation / test | `data/raw/sarcld2024/` |
| Cotton Leaf Image Dataset, East West University (**Original** set only) | external test | `data/raw/ewu_cotton/` |
| Cotton disease treatment dataset (table) | knowledge base for advice | `data/raw/treatment/` |

Augmented copies are never used. They would leak copies of test images into training.

### Citations
Please cite these datasets if you use this project. Copy the full author list from the "Cite" box on each Mendeley page.

1. *SAR-CLD-2024* (cotton leaf disease dataset). Daffodil International University. Mendeley Data, 2024. DOI: [10.17632/b3jy2p6k8w](https://doi.org/10.17632/b3jy2p6k8w). Described in *Data in Brief*, 2024.
2. *Cotton Leaf Image Dataset for Disease Classification.* East West University. Mendeley Data, 2025. DOI: [10.17632/t9hgvk2h9p.1](https://doi.org/10.17632/t9hgvk2h9p.1).
3. *A Comprehensive Dataset of Cotton Plant Diseases for National Disease Identification and Treatment Guidance* (cotton disease treatment dataset). Mendeley Data, 2025. DOI: [10.17632/533j2mzd4s.1](https://doi.org/10.17632/533j2mzd4s.1).
4. *PlantDoc: A Dataset for Visual Plant Disease Detection.* Singh, Jain, Jain, Kayal, Kumawat, Batra (IIT Gandhinagar), CoDS-COMAD 2020. DOI: [10.1145/3371158.3371196](https://doi.org/10.1145/3371158.3371196), photos: https://github.com/pratikkayal/PlantDoc-Dataset. Used only to set and test the "not a cotton leaf" check (`src/unknown_check.py`): all test photos + up to 20 training photos per class, in `data/raw/plantdoc/repo/train` and `.../test`.

Licence: all four datasets are **CC BY 4.0** (Mendeley datasets checked 2026-12-10, PlantDoc 2026-12-15). No images are in this repo or in the app. The treatment table is redistributed in cleaned form as `data/knowledge_base.csv`. Changes made: empty rows removed, feature-name typos fixed, row ids KB001–KB071 added, features grouped into advice parts.

## Project structure
```
data/class_mapping.csv   class names shared between the two image datasets
data/splits/             CSV lists of train/val/test file paths (no images)
src/                     all Python code (data checks, training, evaluation, advisor)
app.py                   Streamlit app
models/                  trained model (+ class list and threshold)
results/                 metrics (CSV) and figures (PNG) for the report
```
