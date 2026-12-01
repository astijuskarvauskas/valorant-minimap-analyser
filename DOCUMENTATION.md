This document will contain important details about how each of our functions work.
Helper functions will contain in-line documentation (refer to utility.py for details)

A good place to start would be to note the different template matching approaches that are made available to us by OpenCV + the reasoning behind our choice.

### TM_CCOEFF_NORMED


Template matching does not account well for rotation and scale variance in images.
For this reason, this software will need to be calibrated per user.
Required data:
- In-game resolution
- Minimap size
- Minimap zoom

The software will use this information to determine the pixel position of the minimap in a frame.
Without this information, differences in in-game settings across VODS are bound to cause errors in minimap / agent icon cropping.