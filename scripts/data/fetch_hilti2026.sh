#!/usr/bin/env bash
# Downloads Hilti-Trimble SLAM Challenge 2026 recordings (Insta360 One RS,
# two ~200 deg fisheyes at 30 Hz + 1 kHz IMU, ROS 2 bags) from Hugging Face,
# together with the Kalibr calibration, the ground truth (cam0 in the map
# frame), the OpenVINS image masks and COLMAP's SIFT vocabulary tree (for
# python/hilti2026_colmap.py's loop detection). The calibration bags are not
# fetched.
#
#   scripts/data/fetch_hilti2026.sh [-d DEST] [SEQUENCE...]
#
# SEQUENCE is a run name, e.g. floor_1_2025-05-05_run_1 (the default);
# "all" fetches all 30 runs (~132 GB).
# DEST defaults to $MSCKF_DATA_LARGE/hilti2026, with MSCKF_DATA_LARGE
# defaulting to /mnt/c/Users/user/data.
# Layout: DEST/{calibration/kalibr_*.yaml, masks/mask_cam*.png, colmap/VOCAB_TREE,
# groundtruth/SEQ.txt, data/floor_X/DATE/run_Z/rosbag/{rosbag.db3,metadata.yaml}}.
# Files already complete (size equal to the server's) are skipped.
set -euo pipefail

dest="${MSCKF_DATA_LARGE:-/mnt/c/Users/user/data}/hilti2026"
while getopts "d:h" opt; do
  case "$opt" in
    d) dest="$OPTARG" ;;
    h) sed -n '2,17p' "$0"; exit 0 ;;
    *) exit 2 ;;
  esac
done
shift $((OPTIND - 1))

repo=Hilti-Research/hilti-trimble-slam-challenge-2026
base="https://huggingface.co/datasets/$repo/resolve/main"
# The masks are only in the GitHub repository.
masks="https://raw.githubusercontent.com/$repo/main/config/hilti_openvins"

remote_size() {
  curl -fsSIL "$1" | tr -d '\r' | awk 'tolower($1)=="content-length:" {n=$2} END {print n}'
}

# Downloads $1 to $2 through $2.part (resumed), skipping a complete file and
# checking the size against the server's.
fetch() {
  local want
  want=$(remote_size "$1")
  if [ -f "$2" ] && [ "$(stat -c %s "$2")" = "$want" ]; then
    echo "${2#"$dest"/}: already present"
    return
  fi
  mkdir -p "$(dirname "$2")"
  echo "${2#"$dest"/}: downloading"
  curl -fSL --progress-bar -C - -o "$2.part" "$1"
  if [ -n "$want" ] && [ "$(stat -c %s "$2.part")" != "$want" ]; then
    echo "${2#"$dest"/}: size mismatch with the server ($want bytes)" >&2
    exit 1
  fi
  mv "$2.part" "$2"
}

# COLMAP's default SIFT vocabulary tree (src/colmap/retrieval/resources.h);
# builds without download support cannot fetch it themselves.
vocab_tree=vocab_tree_faiss_flickr100K_words256K.bin
vocab_url="https://github.com/colmap/colmap/releases/download/3.11.1/$vocab_tree"
vocab_sha256=96ca8ec8ea60b1f73465aaf2c401fd3b3ca75cdba2d3c50d6a2f6f760f275ddc

list_sequences() {
  curl -fsSL "https://huggingface.co/api/datasets/$repo/tree/main/groundtruth" \
    | grep -o '"path":"groundtruth/floor_[^"]*\.txt"' | sed 's|.*groundtruth/\(.*\)\.txt"|\1|'
}

# floor_1_2025-05-05_run_1 -> data/floor_1/2025-05-05/run_1
sequence_dir() {
  sed -E 's|^(floor_[^_]+)_([0-9]{4}-[0-9]{2}-[0-9]{2})_(run_[0-9]+)$|data/\1/\2/\3|' <<<"$1"
}

fetch_sequence() {
  local dir
  dir=$(sequence_dir "$1")
  [ "$dir" != "$1" ] || { echo "$1: not a run name (floor_X_YYYY-MM-DD_run_Z)" >&2; exit 1; }
  fetch "$base/groundtruth/$1.txt" "$dest/groundtruth/$1.txt"
  fetch "$base/$dir/rosbag/metadata.yaml" "$dest/$dir/rosbag/metadata.yaml"
  fetch "$base/$dir/rosbag/rosbag.db3" "$dest/$dir/rosbag/rosbag.db3"
}

for f in kalibr_imucam_chain.yaml kalibr_imu_chain.yaml; do
  fetch "$base/camera_calibration/$f" "$dest/calibration/$f"
done
for c in cam0 cam1; do
  fetch "$masks/mask_$c.png" "$dest/masks/mask_$c.png"
done

fetch "$vocab_url" "$dest/colmap/$vocab_tree"
echo "$vocab_sha256  $dest/colmap/$vocab_tree" | sha256sum -c --quiet \
  || { echo "$vocab_tree: checksum mismatch" >&2; exit 1; }

sequences=("$@")
[ ${#sequences[@]} -eq 0 ] && sequences=(floor_1_2025-05-05_run_1)
[ "${sequences[0]}" = all ] && mapfile -t sequences < <(list_sequences)
for s in "${sequences[@]}"; do
  fetch_sequence "$s"
done
