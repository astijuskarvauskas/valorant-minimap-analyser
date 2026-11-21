import cv2 as cv
import numpy as np
import requests
import pathlib
import os
import urllib
import re

API_URL = 'https://valorant-api.com/v1/agents'
result = requests.get(API_URL)
data = result.json()
    
def safe_filename(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "-", name)

def fetch_agent_icons():
    for agent in data['data']:
        icon_url = agent['displayIconSmall']
        name = safe_filename(agent['displayName'])

        dir = pathlib.Path("res") / "icons"
        dir.mkdir(parents=True, exist_ok=True)
        
        fetch_path = os.path.join(dir, name+".png")
        urllib.request.urlretrieve(icon_url, fetch_path)

def main():
    if result.status_code != 200:
        print("Failed to fetch from API! Exiting! \n")
        return -1
    fetch_agent_icons()
if __name__ == '__main__':
    main()    
    
# matchTemplate() stuff here...
"""
void cv::matchTemplate
(
    InputArray image,
    InputArray templ,
    OutputArray result,
    int method,
    InputArray mask = noArray() 
)
"""