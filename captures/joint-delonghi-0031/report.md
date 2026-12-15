# joint-delonghi-0031

Clips: IMG_0031 (the reference: it goes 1.94 times around the object) and IMG_5256, IMG_5258. Each clip was reconstructed on its own (see its folder). Their frames were then matched against each other, and each clip's model was mapped into IMG_0031's through the 3D points those matches link (`cwar.capture.align`). A single joint COLMAP reconstruction is not used: on these captures it rebuilt the scan wrongly while its reprojection error stayed under 1 px.

## Placement

- **IMG_5256 placed in IMG_0031's frame.** 2076 frame pairs share matches, giving 2799 3D links; 111 (4%) agree on one similarity within 1% of the scan's camera distance (median residual 0.15% of it).
  - Agreeing points: 111 on the machine, 0 on the table, 0 elsewhere (room, ruler, cables).
  - The placement rests on points on the machine, so these poses hold relative to the machine.
  - Another group of 1361 links (0 on the machine, 0 on the table, 1361 elsewhere) agrees on a placement 90.5 deg and 32.1% of the camera distance away from the one used: part of the scene moved relative to the rest between the clips. The placement above uses the links on the machine, fitted on their own.
  - IMG_5256 was filmed from 142.1 deg of azimuth around the machine (from 263.2 to 45.3 deg, 0 = where IMG_0031 starts), elevation 42.5 deg (40.0 to 50.5), at 0.96x the scan's camera distance.
  - Its cameras in IMG_0031's frame: `cameras_IMG_5256_in_IMG_0031.json`.
- **IMG_5258 placed in IMG_0031's frame.** 1727 frame pairs share matches, giving 1238 3D links; 231 (19%) agree on one similarity within 1% of the scan's camera distance (median residual 0.18% of it).
  - Agreeing points: 228 on the machine, 0 on the table, 3 elsewhere (room, ruler, cables).
  - The placement rests on points on the machine, so these poses hold relative to the machine.
  - Another group of 159 links (0 on the machine, 0 on the table, 159 elsewhere) agrees on a placement 91.6 deg and 8.6% of the camera distance away. It has too little support on the machine or table to use: the room around the machine changed between the clips, or a repeating texture (a rug, sofa trim) matched in two ways.
  - IMG_5258 was filmed from 163.1 deg of azimuth around the machine (from 263.6 to 66.7 deg, 0 = where IMG_0031 starts), elevation 42.7 deg (35.4 to 46.7), at 0.81x the scan's camera distance.
  - Its cameras in IMG_0031's frame: `cameras_IMG_5258_in_IMG_0031.json`.

## Files

- `links_IMG_5256.jpg`: the frame of each clip that shares the most agreeing points with the other, those points in green
- `cameras_IMG_5256_in_IMG_0031.json`: IMG_5256's cameras in IMG_0031's COLMAP frame (cwar camera format)
- `links_IMG_5258.jpg`: the frame of each clip that shares the most agreeing points with the other, those points in green
- `cameras_IMG_5258_in_IMG_0031.json`: IMG_5258's cameras in IMG_0031's COLMAP frame (cwar camera format)
- `work/` (not committed): both clips' frames and the joint feature database
