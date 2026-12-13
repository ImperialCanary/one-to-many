# joint-delonghi

Clips: IMG_5258 (the reference: it goes 0.11 times around the object) and IMG_5256. Each clip was reconstructed on its own (see its folder). Their frames were then matched against each other, and each clip's model was mapped into IMG_5258's through the 3D points those matches link (`cwar.capture.align`). A single joint COLMAP reconstruction is not used: on these captures it rebuilt the scan wrongly while its reprojection error stayed under 1 px.

No clip goes around the object, so IMG_5258 only stands in for a scan: its object centre is rough, and so are the on-the-machine counts and viewpoint angles below. The link counts and the residual do not depend on it.

## Placement

- **IMG_5256 placed in IMG_5258's frame.** 4944 frame pairs share matches, giving 8072 3D links; 956 (12%) agree on one similarity within 1% of the scan's camera distance (median residual 0.32% of it).
  - Agreeing points: 489 on the machine, 375 on the table, 92 elsewhere (room, ruler, cables).
  - The placement rests on points on the machine, so these poses hold relative to the machine.
  - Another group of 2706 links (0 on the machine, 36 on the table, 2670 elsewhere) agrees on a placement 1.3 deg and 8.7% of the camera distance away from the one used: part of the scene moved relative to the rest between the clips. The placement above uses the group with more points on the machine.
  - IMG_5256 was filmed from 120.3 deg of azimuth around the machine (from 308.5 to 68.8 deg, 0 = where IMG_5258 starts), elevation 41.6 deg (37.0 to 51.7), at 1.24x the scan's camera distance.
  - Its cameras in IMG_5258's frame: `cameras_IMG_5256_in_IMG_5258.json`.

## Files

- `links_IMG_5256.jpg`: the frame of each clip that shares the most agreeing points with the other, those points in green
- `cameras_IMG_5256_in_IMG_5258.json`: IMG_5256's cameras in IMG_5258's COLMAP frame (cwar camera format)
- `work/` (not committed): both clips' frames and the joint feature database
