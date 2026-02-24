from pathlib import Path
import requests
from tqdm import tqdm
import zipfile

def download_nlp26_openwebtext():
    # ←←← REPLACE WITH THE TRAINING URL YOU GET FROM CANVAS/TAs ←←←
    url = "https://drive.switch.ch/...your-training-link-here..."  
    
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    zip_path = raw_dir / "nlp26_openwebtext_train.zip"
    
    if zip_path.exists():
        print("✅ Dataset already downloaded")
        return
    
    print("Downloading NLP26_OpenWebText training set...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(zip_path, "wb") as f, tqdm(
        desc=zip_path.name,
        total=total_size,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            size = f.write(chunk)
            bar.update(size)
    
    # Unzip
    print("Unzipping...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(raw_dir)
    
    print("✅ Download complete!")