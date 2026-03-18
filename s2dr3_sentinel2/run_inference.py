#!/usr/bin/env python3
"""
S2DR3 - Sentinel-2 Super-Resolution Inference (local runner)

Adapted from the original Google Colab notebook for local execution.
Requires:
  - Python 3.11
  - pip install -r requirements.txt
  - Google Earth Engine authenticated: `earthengine authenticate`
"""

import os
import shutil
import argparse
import ee
import s2dr3.inferutils


def run(lon: float, lat: float, start_date: str, end_date: str,
        cloud_pct: int, gee_project: str, output_dir: str) -> None:

    # --- GEE authentication & initialization ---
    print("Initialising Google Earth Engine...")
    ee.Initialize(project=gee_project)

    point = ee.Geometry.Point([lon, lat])

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR")
        .filterBounds(point)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_pct))
        .sort("CLOUDY_PIXEL_PERCENTAGE")
    )

    n_images = collection.size().getInfo()
    if n_images == 0:
        raise ValueError(
            f"No images found with less than {cloud_pct}% cloud cover "
            f"between {start_date} and {end_date}."
        )

    image = ee.Image(collection.first())
    date = image.date().format("YYYY-MM-dd").getInfo()
    print(f"Best date found: {date}  ({n_images} candidate images)")

    # --- Clean output directory ---
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir)

    # --- Run S2DR3 inference ---
    print(f"Starting inference for ({lon}, {lat}) on {date} ...")
    os.chdir(os.path.dirname(output_dir) or ".")
    s2dr3.inferutils.test((lon, lat), date)

    # --- Report outputs ---
    tif_files = [f for f in os.listdir(output_dir) if f.endswith(".tif")]
    if tif_files:
        print("\nGenerated files:")
        for f in tif_files:
            path = os.path.join(output_dir, f)
            print(f"  {path}  ({os.path.getsize(path) // 1024} KB)")
    else:
        print("Warning: no .tif files found in output directory.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S2DR3 Sentinel-2 super-resolution inference"
    )
    parser.add_argument("--lon", type=float, default=-48.4443399,
                        help="Longitude (WGS84)")
    parser.add_argument("--lat", type=float, default=-1.4248187,
                        help="Latitude  (WGS84)")
    parser.add_argument("--start-date", default="2024-08-01",
                        help="Start date YYYY-MM-DD")
    parser.add_argument("--end-date", default="2025-04-24",
                        help="End date YYYY-MM-DD")
    parser.add_argument("--cloud-pct", type=int, default=10,
                        help="Maximum cloud cover percentage (default 10)")
    parser.add_argument("--gee-project", required=True,
                        help="Google Earth Engine project ID")
    parser.add_argument("--output-dir", default="output",
                        help="Directory for output GeoTIFF files")
    args = parser.parse_args()

    run(
        lon=args.lon,
        lat=args.lat,
        start_date=args.start_date,
        end_date=args.end_date,
        cloud_pct=args.cloud_pct,
        gee_project=args.gee_project,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
