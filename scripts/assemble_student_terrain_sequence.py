#!/usr/bin/env python3
"""Assemble verified segments after visual acceptance of the selected stairs candidate.

With --no-stairs (no candidate passed the stairs gate) only rough and waves are joined.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


SEGMENTS = (('stairs', 0, 500), ('rough', 10, 225), ('waves', 15, 225))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def frame_hashes(path):
    text = subprocess.check_output([
        'ffmpeg', '-v', 'error', '-xerror', '-threads', '1', '-i', str(path),
        '-map', '0:v:0', '-threads', '1', '-f', 'framehash', '-'
    ], text=True)
    return [line.rsplit(',', 1)[-1].strip() for line in text.splitlines() if not line.startswith('#')]


def assemble(bundle, candidate):
    source = bundle / 'student-motion.json'
    motion = json.loads(source.read_text())
    if motion['label_mode'] != 'none' or motion['sequence_order'] != ['stairs', 'rough', 'waves']:
        raise ValueError('unexpected student sequence source')
    segments = SEGMENTS if candidate else SEGMENTS[1:]
    stairs = candidate and next(r for r in motion['candidate_order'] if r['candidate']['index'] == candidate)
    rows, hashes, clips = [], [], []
    for family, column, count in segments:
        row = stairs if family == 'stairs' else motion['segments'][family]
        tile = row['candidate'] if family == 'stairs' else row
        # Review tiles are row 5; Chris's row-4 stairs run (2026-11-22) is the one stairs exception.
        expected_row = tile['row'] if family == 'stairs' and tile['row'] in (4, 5) else 5
        if (tile['row'], tile['column'], row['frames'], row['fps']) != (expected_row, column, count, 50) or (
            not row['eligible'] or row['terminated'] or row['truncated']
        ):
            raise ValueError(f'{family} source failed its gate')
        clip = bundle / row['clip']
        if sha(clip) != row['clip_sha256'] or sha(bundle / row['steps']) != row['steps_sha256']:
            raise ValueError(f'{family} source hash mismatch')
        decoded = frame_hashes(clip)
        if len(decoded) != count:
            raise ValueError(f'{family} decoded-frame count differs from receipt')
        rows.append({'family': family, 'row': expected_row, 'column': column,
                     'frame_start': len(hashes), 'frame_stop_exclusive': len(hashes) + count,
                     **{key: row[key] for key in ('clip', 'clip_sha256', 'steps', 'steps_sha256', 'reset')}})
        hashes.extend(decoded)
        clips.append(clip)

    stem = 'student-no-slopes' if candidate else 'student-rough-waves'
    out = bundle / f'{stem}.mp4'
    poster = bundle / f'{stem}-waves.jpg'
    receipt = bundle / f'{stem}.json'
    if any(p.exists() for p in (out, poster, receipt)):
        raise FileExistsError('student sequence output already exists')
    waves_frame = rows[-1]['frame_start'] + SEGMENTS[-1][2] // 2
    with tempfile.TemporaryDirectory(dir=bundle) as tmp:
        work = Path(tmp)
        # Relative aliases keep the ffconcat file safe independently of source path spelling.
        aliases = [work / f'{i}.mp4' for i in range(len(clips))]
        for alias, clip in zip(aliases, clips, strict=True):
            alias.symlink_to(clip.resolve())
        (work / 'inputs.txt').write_text(''.join(f'file {alias.name}\n' for alias in aliases))
        joined = work / out.name
        jpg = work / poster.name
        subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-f', 'concat', '-i', str(work / 'inputs.txt'),
                        '-map', '0:v:0', '-c:v', 'copy', str(joined)], check=True)
        stream = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
            'stream=width,height,avg_frame_rate,duration,nb_frames', '-of', 'json', str(joined)
        ], text=True))['streams']
        if stream != [{'width': 960, 'height': 540, 'avg_frame_rate': '50/1',
                       'duration': f'{len(hashes) / 50:.6f}', 'nb_frames': str(len(hashes))}] or (
                frame_hashes(joined) != hashes):
            raise ValueError('assembled sequence changed decoded frames or playback rate')
        subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-threads', '1', '-i', str(joined),
                        '-vf', f'select=eq(n\\,{waves_frame})', '-frames:v', '1', '-q:v', '2', str(jpg)], check=True)
        joined.rename(out)
        jpg.rename(poster)
    with receipt.open('x') as file:
        json.dump({'illustration_only': True, 'checkpoint': motion['checkpoint'],
                   'checkpoint_sha256': motion['sha256'], 'renderer_commit': motion['renderer_commit'],
                   'source_manifest_sha256': sha(source), 'selected_stairs_candidate': candidate,
                   'segments': rows, 'fps': 50, 'label_mode': 'none', 'sequence_sha256': sha(out),
                   'poster_frame': waves_frame, 'poster_time_s': waves_frame / 50,
                   'poster_sha256': sha(poster)}, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('verified_bundle', type=Path)
    stairs = parser.add_mutually_exclusive_group(required=True)
    stairs.add_argument('--visually-accepted-stairs-candidate', type=int, choices=(1, 2, 3))
    stairs.add_argument('--no-stairs', action='store_true')
    args = parser.parse_args()
    assemble(args.verified_bundle, args.visually_accepted_stairs_candidate)
