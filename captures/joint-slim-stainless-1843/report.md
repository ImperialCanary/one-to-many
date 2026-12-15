# joint-slim-stainless-1843

Clips: IMG_1843 (the reference: it goes 3.03 times around the object) and IMG_1823. Each clip was reconstructed on its own (see its folder). Their frames were then matched against each other, and each clip's model was mapped into IMG_1843's through the 3D points those matches link (`cwar.capture.align`). A single joint COLMAP reconstruction is not used: on these captures it rebuilt the scan wrongly while its reprojection error stayed under 1 px.

## Placement

- **IMG_1823 placed in IMG_1843's frame.** 2200 frame pairs share matches, giving 881 3D links; 294 (33%) agree on one similarity within 1% of the scan's camera distance (median residual 0.68% of it).
  - Agreeing points: 233 on the machine, 55 on the table, 6 elsewhere (room, ruler, cables).
  - The placement rests on points on the machine, so these poses hold relative to the machine.
  - Another group of 95 links (41 on the machine, 52 on the table, 2 elsewhere) agrees on a placement 2.4 deg and 1.2% of the camera distance away from the one used: part of the scene moved relative to the rest between the clips.
  - IMG_1823 was filmed from 321.0 deg of azimuth around the machine (from 176.5 to 137.5 deg, 0 = where IMG_1843 starts), elevation 31.7 deg (-13.7 to 50.5), at 0.71x the scan's camera distance.
  - Its cameras in IMG_1843's frame: `cameras_IMG_1823_in_IMG_1843.json`.

## Files

- `links_IMG_1823.jpg`: the frame of each clip that shares the most agreeing points with the other, those points in green
- `cameras_IMG_1823_in_IMG_1843.json`: IMG_1823's cameras in IMG_1843's COLMAP frame (cwar camera format)
- `work/` (not committed): both clips' frames and the joint feature database
