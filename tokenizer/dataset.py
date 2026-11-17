
import urllib.request
from pathlib import Path

url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"

Path("data").mkdir(exist_ok=True)

urllib.request.urlretrieve(url, "data/the-verdict.txt")

print("Dataset downloaded successfully!")
