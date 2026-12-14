#!/bin/sh
# Re-encode a flythrough render into a small, web-friendly clip plus a poster image.
#   usage: docs/make_web_clip.sh input.mp4 name [width=960] [crf=26]
# writes docs/media/<name>.mp4 (H.264, faststart, no audio) and docs/media/<name>.jpg
# Keep site clips small (a few MB): GitHub Pages sites are limited to 1 GB in total.
set -e
in="$1"; name="$2"; w="${3:-960}"; crf="${4:-26}"
[ -n "$in" ] && [ -n "$name" ] || { echo "usage: $0 input.mp4 name [width] [crf]"; exit 1; }
out="$(dirname "$0")/media"
mkdir -p "$out"
ffmpeg -y -loglevel error -i "$in" -vf "scale=${w}:-2" -c:v libx264 -preset slow -crf "$crf" \
  -pix_fmt yuv420p -movflags +faststart -an "$out/$name.mp4"
# poster: a frame one third of the way in
dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$out/$name.mp4")
ffmpeg -y -loglevel error -ss "$(awk "BEGIN{print $dur/3}")" -i "$out/$name.mp4" -frames:v 1 -q:v 3 "$out/$name.jpg"
ls -lh "$out/$name.mp4" "$out/$name.jpg"
