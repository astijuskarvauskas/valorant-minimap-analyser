import cv2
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
    """
    TODO: Don't fetch if files are already here.
    Also, do we even need to fetch? The end goal is to have this service running on web. 
    Assets shouldn't be getting fetched more than once... 
    """
    for agent in data['data']:
        icon_url = agent['displayIconSmall']
        name = safe_filename(agent['displayName'])

        dir = pathlib.Path("res") / "icons"
        dir.mkdir(parents=True, exist_ok=True)
    
        fetch_path = os.path.join(dir, name+".png")
        urllib.request.urlretrieve(icon_url, fetch_path)

"""
This function returns blacked out image and mask.
Mask is to be used to distinguish between pixels that are black due to discarding 
and pixels that were in the original image that happen to be be black.
"""
def crop_circle(img: cv2.Mat, center=None, radius=None): 
    h, w = img.shape[:2]
    if center is None:
        center = (w // 2, h // 2)
    if radius is None:
        # for non-square images and off-centre points
        radius = min(center[0], center[1], w - center[0], h - center[1])

    # build a mask: 255 inside the circle (keep), 0 outside (discard)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, thickness=-1)

    # crop both img and mask to box bounding circle
    x0, y0 = center[0] - radius, center[1] - radius
    x1, y1 = center[0] + radius + 1, center[1] + radius + 1
    img, mask = img[y0:y1, x0:x1], mask[y0:y1, x0:x1]   

    # discard pixels outside circle
    return cv2.bitwise_and(img, img, mask=mask), mask

"""
This function crops the agent icons fetched from the val-api, only if they are on disk.
Returns both the cropped image and the mask, to prevent having to recompute later
"""
def crop_agent_icons(src="res/icons", dst="res/templates", radius_frac=0.8):
    src, dst = pathlib.Path(src), pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)

    for path in src.glob("*.png"):
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        h, w = img.shape[:2]
        radius = int(min(h, w) / 2 * radius_frac)
        cropped, mask = crop_circle(img, radius=radius)
        cv2.imwrite(str(dst / path.name), cropped)
        cv2.imwrite(str(dst / (path.stem + "_mask.png")), mask)


def main():
    if result.status_code != 200:
        print("Failed to fetch from API! Exiting! \n")
        return -1
    
    fetch_agent_icons()
    crop_agent_icons()

if __name__ == '__main__':
    main()        

"""
TODO:

Since you'll be matching these against the minimap, 
keep in mind that the in-game minimap icons don't look 
exactly like any of the API images. They're tiny, 
circular and wrapped in a team-coloured ring. 
displayIconSmall is probably the closest starting point, 
but expect to crop it to a circle, 
mask out the ring, 
and try a few scales before template matching works well against VOD frames. 
Compression in YouTube footage will make that harder still.
"""



"""
NOTE: Template Matching is a method for searching and finding the location of a template image in a larger image.
"""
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