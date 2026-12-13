# joint-slim-stainless

Clips: IMG_1823 (the reference: it goes 2.97 times around the object) and IMG_1826. Each clip was reconstructed on its own (see its folder). Their frames were then matched against each other, and each clip's model was mapped into IMG_1823's through the 3D points those matches link (`cwar.capture.align`). A single joint COLMAP reconstruction is not used: on these captures it rebuilt the scan wrongly while its reprojection error stayed under 1 px.

## Placement

- **IMG_1826 placed in IMG_1823's frame.** 291 frame pairs share matches, giving 342 3D links; 189 (55%) agree on one similarity within 1% of the scan's camera distance (median residual 0.34% of it).
  - Agreeing points: 57 on the machine, 67 on the table, 65 elsewhere (room, ruler, cables).
  - The placement rests on points on the machine, so these poses hold relative to the machine. No other part of the scene needed a different placement, so nothing visible moved between the clips.
  - IMG_1826 was filmed from 278.4 deg of azimuth around the machine (from 234.6 to 153.0 deg, 0 = where IMG_1823 starts), elevation 26.8 deg (-13.1 to 74.7), at 0.4x the scan's camera distance.
  - Its cameras in IMG_1823's frame: `cameras_IMG_1826_in_IMG_1823.json`.

## Files

- `links_IMG_1826.jpg`: the frame of each clip that shares the most agreeing points with the other, those points in green
- `cameras_IMG_1826_in_IMG_1823.json`: IMG_1826's cameras in IMG_1823's COLMAP frame (cwar camera format)
- `work/` (not committed): both clips' frames and the joint feature database
