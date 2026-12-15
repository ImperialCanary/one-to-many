# joint-hamilton-beach

Clips: IMG_1783 (the reference: it goes 2.99 times around the object) and IMG_5259. Each clip was reconstructed on its own (see its folder). Their frames were then matched against each other, and each clip's model was mapped into IMG_1783's through the 3D points those matches link (`cwar.capture.align`). A single joint COLMAP reconstruction is not used: on these captures it rebuilt the scan wrongly while its reprojection error stayed under 1 px.

## Placement

- **IMG_5259 placed in IMG_1783's frame.** 2771 frame pairs share matches, giving 1933 3D links; 603 (31%) agree on one similarity within 1% of the scan's camera distance (median residual 0.24% of it).
  - Agreeing points: 366 on the machine, 237 on the table, 0 elsewhere (room, ruler, cables).
  - The placement rests on points on the machine, so these poses hold relative to the machine.
  - Another group of 164 links (0 on the machine, 16 on the table, 148 elsewhere) agrees on a placement 87.9 deg and 148.8% of the camera distance away. It has too little support on the machine or table to use: the room around the machine changed between the clips, or a repeating texture (a rug, sofa trim) matched in two ways.
  - IMG_5259 was filmed from 122.3 deg of azimuth around the machine (from 298.0 to 60.3 deg, 0 = where IMG_1783 starts), elevation 40.0 deg (35.4 to 48.5), at 1.0x the scan's camera distance.
  - Its cameras in IMG_1783's frame: `cameras_IMG_5259_in_IMG_1783.json`.

## Files

- `links_IMG_5259.jpg`: the frame of each clip that shares the most agreeing points with the other, those points in green
- `cameras_IMG_5259_in_IMG_1783.json`: IMG_5259's cameras in IMG_1783's COLMAP frame (cwar camera format)
- `work/` (not committed): both clips' frames and the joint feature database
