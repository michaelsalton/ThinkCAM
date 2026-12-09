#!/bin/bash
# COLMAP for static-camera object takes (StaticCamSplat §3 step 4).
#
#   scripts/run_colmap_static.sh <scene> <intrinsics.json> [exhaustive|sequential|lk]
#
# lk: <scene> is a pipeline/track_frames.py --out dir (features/ + matches.txt)
#     with images/ linked to the frames it tracked.
#
# <scene> comes from pipeline/prep_static_scene.py (images/ + masks/).
# Intrinsics come from the calib take and are held FIXED: with a ~12 deg vertical
# FOV the projection is close to orthographic, so COLMAP cannot recover the focal
# length itself and refining it lets the reconstruction drift into a wrong scale/depth.
# Feature and mapper thresholds match work/phase1b/run_colmap.sh, except
# init_min_tri_angle, which stays low because object rotation, not translation,
# makes the baseline here.
set -euo pipefail
S="$1"
INTR="$2"
MATCHER="${3:-exhaustive}"
PY=${PY:-~/envs/phase1/bin/python}

# OPENCV camera model: fx,fy,cx,cy,k1,k2,p1,p2
PARAMS=$($PY -c "
import json; c = json.load(open('$INTR')); d = c['distortion']
print(','.join(repr(v) for v in [c['fx'], c['fy'], c['cx'], c['cy'], d[0], d[1], d[2], d[3]]))")
echo "intrinsics (fixed): $PARAMS"
echo "matcher: $MATCHER"

DB="$S/db_$MATCHER.db"
OUT="$S/sparse_$MATCHER"
rm -f "$DB"
rm -rf "$OUT"
mkdir -p "$OUT"

if [ "$MATCHER" = "lk" ]; then
  # LK tracks from pipeline/track_frames.py --out <scene>: <scene>/features/ + matches.txt
  time colmap feature_importer --database_path "$DB" --image_path "$S/images" \
    --import_path "$S/features" \
    --ImageReader.single_camera 1 --ImageReader.camera_model OPENCV \
    --ImageReader.camera_params "$PARAMS"
else
  time colmap feature_extractor --database_path "$DB" --image_path "$S/images" \
    --ImageReader.mask_path "$S/masks" \
    --ImageReader.single_camera 1 --ImageReader.camera_model OPENCV \
    --ImageReader.camera_params "$PARAMS" \
    --SiftExtraction.peak_threshold 0.002 --SiftExtraction.max_num_features 8192 \
    --SiftExtraction.use_gpu 0
fi
echo "=== EXTRACTION DONE ==="

if [ "$MATCHER" = "lk" ]; then
  time colmap matches_importer --database_path "$DB" \
    --match_list_path "$S/matches.txt" --match_type raw --SiftMatching.use_gpu 0
elif [ "$MATCHER" = "sequential" ]; then
  time colmap sequential_matcher --database_path "$DB" \
    --SequentialMatching.overlap 15 --SequentialMatching.quadratic_overlap 1 \
    --SiftMatching.use_gpu 0 --SiftMatching.guided_matching 1
else
  time colmap exhaustive_matcher --database_path "$DB" \
    --SiftMatching.use_gpu 0 --SiftMatching.guided_matching 1
fi
echo "=== MATCHING DONE ==="

time colmap mapper --database_path "$DB" --image_path "$S/images" --output_path "$OUT" \
  --Mapper.ba_refine_focal_length 0 --Mapper.ba_refine_principal_point 0 \
  --Mapper.ba_refine_extra_params 0 \
  --Mapper.init_min_tri_angle 2 --Mapper.init_min_num_inliers 30 \
  --Mapper.abs_pose_min_num_inliers 15 --Mapper.min_num_matches 12 \
  --Mapper.filter_min_tri_angle 0.5 --Mapper.init_max_error 6
echo "=== MAPPER DONE ==="

TOTAL=$(ls "$S/images" | wc -l)
for M in "$OUT"/*/; do
  echo "--- model $M"
  colmap model_analyzer --path "$M" 2>&1 | grep -E "Registered images|Points|Mean track length|Mean reprojection error"
done
echo "input frames: $TOTAL"
