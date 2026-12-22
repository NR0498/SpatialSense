# Printable calibration marker

**Optional earlier target, not currently selected.** The user now has an
AprilTag TAG36H11 ID3, configured in `calibration/handeye-marker.json`. This
generated ArUco ID7 packet is preserved as an alternative; do not use its nominal
60mm size for the physical AprilTag or mix the two targets in one dataset.

- [Print this A4 PDF](marker-a4.pdf) at **Actual Size / 100%**. Disable Fit,
  Shrink, borderless enlargement and other scaling.
- [Vector SVG alternative](marker-a4.svg), also A4 with physical millimeter units.
- [Marker card PNG](marker-card.png): 254 dpi, 80 mm overall with a nominal
  60 mm black square and 10 mm white margin on each side. Prefer the PDF for
  predictable printing. Preserve the full white border when cutting the card.

The dictionary is **`DICT_4X4_50`**, marker ID **`7`**. We chose these when
generating the pattern; they do not need to be measured or obtained from a vendor.

After printing, measure the **outside black-square width and height**, excluding
the white margin, with a ruler or caliper. Also check the printed 100 mm scale
bar. If the dimensions differ materially, fix print scaling/distortion and
reprint. Report both measurements. Do not assume the nominal 60 mm survived
printing. The physical size in meters is measured millimeters divided by 1000.
`marker.json` intentionally leaves the measured length null.

Glue flat onto lightweight rigid card. Attach it to the **gripper housing
downstream of the wrist-roll joint**, so it moves as one rigid piece with the
configured `gripper_frame_link`. Do not attach it to a moving jaw or an upstream
arm/wrist link that moves relative to that frame. Keep tape/glare away from the
pattern and white margin; avoid blocking the jaws or arm motion.

This target is only for camera-to-robot calibration. Pickup objects do not need
markers or manually entered dimensions. Keep camera/base and marker attachment
fixed throughout pose collection. Hardware FK/tool validation remains necessary
before collecting hand-eye samples; printing is not a passed calibration.

Generation: `python -m calibration.make_marker --output NEW_FOLDER`.
OpenCV decoded the generated card and the rendered PDF as ID 7. A4 geometry
and generated metadata were tested without installing new dependencies.
