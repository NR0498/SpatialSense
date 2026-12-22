"""Generate a printable ArUco target; nominal dimensions are not measurements.

Uses only existing OpenCV/Pillow and the standard library. PDF/SVG are A4;
print at Actual Size/100%, then measure the outside black-square edges.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def make_marker(output, *, marker_id=7, size_mm=60, dictionary_name="DICT_4X4_50"):
    if not np.isfinite(size_mm) or not 20 <= size_mm <= 100:
        raise ValueError("Use a nominal black-square edge between 20 and 100 mm")
    if not dictionary_name.startswith("DICT_") or not hasattr(cv2.aruco, dictionary_name):
        raise ValueError("Unknown OpenCV ArUco dictionary")
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    if not 0 <= marker_id < len(dictionary.bytesList):
        raise ValueError("Marker ID outside the selected dictionary")
    cells = dictionary.markerSize+2  # One black border cell on every side.
    bits = cv2.aruco.generateImageMarker(dictionary, marker_id, cells)
    # 10 pixels/mm ->254dpi, an exact integer-mm scale on an A4 raster.
    pixels_per_mm, dpi = 10, 254
    edge = round(size_mm*pixels_per_mm)
    margin_mm = 10
    margin = margin_mm*pixels_per_mm
    marker = Image.fromarray(bits).resize((edge, edge), Image.Resampling.NEAREST)
    card = Image.new("L", (edge+2*margin, edge+2*margin), 255)
    card.paste(marker, (margin, margin))
    page = Image.new("L", (2100, 2970), 255)
    x, y = (210-size_mm)/2, 60
    page.paste(card, (round((x-margin_mm)*10), round((y-margin_mm)*10)))
    draw = ImageDraw.Draw(page)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
    except OSError:
        font = ImageFont.load_default(size=30)
    lines = [
        (20, "SO-101 hand-eye calibration marker"),
        (29, f"ArUco {dictionary_name} | ID {marker_id}"),
        (38, "Print Actual Size / 100% - disable Fit to page."),
        (153, f"Nominal BLACK square edge: {size_mm:g} mm; white margin excluded."),
        (163, "Measure BOTH black edges after printing. Use the actual size."),
        (173, "Convert measured millimeters to meters: mm / 1000."),
        (183, "If horizontal/vertical sizes differ, reprint without distortion."),
        (196, "Glue flat to lightweight rigid card. Keep the white margin."),
        (206, "Fix rigidly to gripper/wrist; avoid jaws and collision paths."),
        (238, "Scale check above: 100 mm. Measure it with a ruler."),
        (250, "Measured black edge: ______ mm = ______ m"),
        (263, "Nominal file size is NOT a measured calibration input."),
        (275, "Keep the final camera mount and marker attachment fixed."),
    ]
    for line_y, value in lines:
        draw.text((150, line_y*10), value, fill=0, font=font)
    draw.line((550, 2250, 1550, 2250), fill=0, width=4)
    for px in (550, 1550):
        draw.line((px, 2220, px, 2280), fill=0, width=4)
    # Vector alternative with millimeter coordinates and exact cell edges.
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="210mm" height="297mm" viewBox="0 0 210 297">',
           '<rect width="210" height="297" fill="white"/>']
    cell = size_mm/cells
    for row, column in np.argwhere(bits == 0):
        svg.append(f'<rect x="{x+column*cell:.8f}" y="{y+row*cell:.8f}" '
                   f'width="{cell:.8f}" height="{cell:.8f}" fill="black"/>')
    for line_y, value in lines:
        svg.append(f'<text x="15" y="{line_y+3}" font-family="sans-serif" font-size="3">{value}</text>')
    svg.extend(['<path d="M55 225H155 M55 222V228 M155 222V228" stroke="black" stroke-width="0.4"/>', '</svg>'])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    card.save(output/"marker-card.png", dpi=(dpi, dpi))
    page.convert("1").save(output/"marker-a4.pdf", resolution=float(dpi))
    (output/"marker-a4.svg").write_text("\n".join(svg)+"\n")
    metadata = dict(dictionary=dictionary_name, marker_id=marker_id, border_bits=1,
                    nominal_black_square_edge_mm=float(size_mm), white_margin_mm=margin_mm,
                    measured_black_square_edge_m=None, printing="A4 Actual Size/100%; disable fit/shrink",
                    pixel_density_dpi=dpi,
                    note="Measure outside black edges excluding white margin; do not use nominal size as a physical measurement.")
    (output/"marker.json").write_text(json.dumps(metadata, indent=2)+"\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--marker-id", type=int, default=7)
    parser.add_argument("--size-mm", type=float, default=60)
    parser.add_argument("--dictionary", default="DICT_4X4_50")
    args = parser.parse_args()
    try:
        result = make_marker(args.output, marker_id=args.marker_id, size_mm=args.size_mm,
                             dictionary_name=args.dictionary)
        print(json.dumps(result, indent=2))
        print("Printable PDF:", args.output/"marker-a4.pdf")
    except (ValueError, OSError, cv2.error) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
