# joint-hamilton-beach-0030

Clips: IMG_1783 (the reference: it goes 2.99 times around the object) and IMG_0030. Each clip was reconstructed on its own (see its folder). Their frames were then matched against each other, and each clip's model was mapped into IMG_1783's through the 3D points those matches link (`cwar.capture.align`). A single joint COLMAP reconstruction is not used: on these captures it rebuilt the scan wrongly while its reprojection error stayed under 1 px.

## Placement

- **IMG_0030 placed in IMG_1783's frame.** 3343 frame pairs share matches, giving 2699 3D links; 1419 (53%) agree on one similarity within 1% of the scan's camera distance (median residual 0.15% of it).
  - Agreeing points: 1403 on the machine, 14 on the table, 2 elsewhere (room, ruler, cables).
  - The placement rests on points on the machine, so these poses hold relative to the machine.
  - Another group of 373 links (17 on the machine, 356 on the table, 0 elsewhere) agrees on a placement 8.2 deg and 5.4% of the camera distance away from the one used: part of the scene moved relative to the rest between the clips.
  - IMG_0030 was filmed from 347.1 deg of azimuth around the machine (from 138.7 to 125.8 deg, 0 = where IMG_1783 starts), elevation 22.4 deg (17.3 to 32.0), at 1.1x the scan's camera distance.
  - Its cameras in IMG_1783's frame: `cameras_IMG_0030_in_IMG_1783.json`.

## Files

- `links_IMG_0030.jpg`: the frame of each clip that shares the most agreeing points with the other, those points in green
- `cameras_IMG_0030_in_IMG_1783.json`: IMG_0030's cameras in IMG_1783's COLMAP frame (cwar camera format)
- `work/` (not committed): both clips' frames and the joint feature database
