import os
import json
import urllib.request
from pathlib import Path

def download_sdist(package_name, dest_dir):
    print(f"Fetching metadata for {package_name} from PyPI...")
    url = f"https://pypi.org/pypi/{package_name}/json"
    req = urllib.request.Request(
        url, 
        headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    )
    with urllib.request.urlopen(req) as response:
        data = json.loads(response.read().decode())
    
    # Get releases
    releases = data.get("releases", {})
    latest_version = data.get("info", {}).get("version")
    print(f"Latest version of {package_name} is {latest_version}")
    
    # Find the sdist (.tar.gz) for the latest version
    urls = releases.get(latest_version, [])
    sdist_url = None
    filename = None
    for u in urls:
        if u.get("packagetype") == "sdist" and u.get("filename", "").endswith(".tar.gz"):
            sdist_url = u.get("url")
            filename = u.get("filename")
            break
            
    if not sdist_url:
        # Fallback to any sdist in latest releases
        for version in sorted(releases.keys(), reverse=True):
            for u in releases[version]:
                if u.get("packagetype") == "sdist" and u.get("filename", "").endswith(".tar.gz"):
                    sdist_url = u.get("url")
                    filename = u.get("filename")
                    latest_version = version
                    break
            if sdist_url:
                break
                
    if not sdist_url:
        raise RuntimeError(f"Could not find .tar.gz source distribution for {package_name}")
        
    dest_path = dest_dir / filename
    print(f"Downloading {filename} from {sdist_url}...")
    
    # Download
    urllib.request.urlretrieve(sdist_url, dest_path)
    print(f"Successfully downloaded {package_name} to {dest_path}")

def main():
    dest_dir = Path("project/kaggle_upload")
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    download_sdist("causal-conv1d", dest_dir)
    download_sdist("mamba-ssm", dest_dir)

if __name__ == "__main__":
    main()
