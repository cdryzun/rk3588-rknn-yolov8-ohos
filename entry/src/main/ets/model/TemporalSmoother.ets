import { Detection } from "../nativebridge/RknnNativeBridge";

interface TrackEntry {
  left: number;
  top: number;
  right: number;
  bottom: number;
  classId: number;
  score: number;
  hits: number;
  misses: number;
  classScores: Map<number, number>;
}

function computeIoU(aL: number, aT: number, aR: number, aB: number, b: Detection): number {
  const interL = Math.max(aL, b.left);
  const interT = Math.max(aT, b.top);
  const interR = Math.min(aR, b.right);
  const interB = Math.min(aB, b.bottom);
  const interW = Math.max(0, interR - interL);
  const interH = Math.max(0, interB - interT);
  const interArea = interW * interH;
  if (interArea <= 0) {
    return 0;
  }
  const areaA = Math.max(0, aR - aL) * Math.max(0, aB - aT);
  const areaB = Math.max(0, b.right - b.left) * Math.max(0, b.bottom - b.top);
  const denom = areaA + areaB - interArea;
  return denom > 0 ? interArea / denom : 0;
}

/**
 * Lightweight multi-frame tracker and class-vote stabilizer for live camera inference.
 * Merges cross-class flicker on the same bounding box (e.g. cell phone <-> remote),
 * suppresses single-frame low-confidence noise, and smooths box jitter via EMA.
 */
export class TemporalSmoother {
  private tracks: TrackEntry[] = [];
  private readonly boxAlpha: number = 0.60;
  private readonly scoreDecay: number = 0.55;
  private readonly sameClassIoU: number = 0.40;
  private readonly crossClassIoU: number = 0.50;
  private readonly classSwitchMargin: number = 0.08;
  private readonly instantConfirmScore: number = 0.65;
  private readonly minConfirmHits: number = 2;
  private readonly maxMisses: number = 2;

  reset(): void {
    this.tracks = [];
  }

  update(detections: Detection[]): Detection[] {
    const matchedTracks: boolean[] = [];
    for (let i = 0; i < this.tracks.length; i++) {
      matchedTracks.push(false);
    }

    for (let dIdx = 0; dIdx < detections.length; dIdx++) {
      const det = detections[dIdx];
      let bestTrackIdx = -1;
      let bestScore = -1;
      for (let tIdx = 0; tIdx < this.tracks.length; tIdx++) {
        if (matchedTracks[tIdx]) {
          continue;
        }
        const tr = this.tracks[tIdx];
        const iou = computeIoU(tr.left, tr.top, tr.right, tr.bottom, det);
        const minIoU = tr.classId === det.classId ? this.sameClassIoU : this.crossClassIoU;
        if (iou >= minIoU) {
          const bonus = tr.classId === det.classId ? 0.10 : 0.0;
          if (iou + bonus > bestScore) {
            bestScore = iou + bonus;
            bestTrackIdx = tIdx;
          }
        }
      }

      if (bestTrackIdx >= 0) {
        matchedTracks[bestTrackIdx] = true;
        const tr = this.tracks[bestTrackIdx];
        const a = this.boxAlpha;
        tr.left = a * det.left + (1 - a) * tr.left;
        tr.top = a * det.top + (1 - a) * tr.top;
        tr.right = a * det.right + (1 - a) * tr.right;
        tr.bottom = a * det.bottom + (1 - a) * tr.bottom;
        tr.hits += 1;
        tr.misses = 0;

        // Decay existing class votes and accumulate the newly observed class score
        const nextMap: Map<number, number> = new Map<number, number>();
        tr.classScores.forEach((val: number, key: number) => {
          const decayed = val * this.scoreDecay;
          if (decayed >= 0.02) {
            nextMap.set(key, decayed);
          }
        });
        const prev = nextMap.get(det.classId);
        nextMap.set(det.classId, (prev !== undefined ? prev : 0) + det.score);
        tr.classScores = nextMap;

        // Hysteresis prevents rapid class flipping on ambiguous objects
        const currentWeight = tr.classScores.get(tr.classId) ?? 0;
        let bestCls = tr.classId;
        let bestWeight = currentWeight;
        tr.classScores.forEach((val: number, key: number) => {
          if (key !== tr.classId && val > bestWeight + this.classSwitchMargin) {
            bestCls = key;
            bestWeight = val;
          }
        });
        tr.classId = bestCls;
        tr.score = det.classId === tr.classId
          ? Math.max(det.score, a * det.score + (1 - a) * tr.score)
          : tr.score * 0.90;
      } else {
        const scores: Map<number, number> = new Map<number, number>();
        scores.set(det.classId, det.score);
        this.tracks.push({
          left: det.left,
          top: det.top,
          right: det.right,
          bottom: det.bottom,
          classId: det.classId,
          score: det.score,
          hits: 1,
          misses: 0,
          classScores: scores
        });
        matchedTracks.push(true);
      }
    }

    const surviving: TrackEntry[] = [];
    const output: Detection[] = [];
    for (let i = 0; i < this.tracks.length; i++) {
      const tr = this.tracks[i];
      if (!matchedTracks[i]) {
        tr.misses += 1;
        tr.score *= 0.85;
      }
      if (tr.misses <= this.maxMisses) {
        surviving.push(tr);
        if (tr.hits >= this.minConfirmHits || tr.score >= this.instantConfirmScore) {
          output.push({
            classId: tr.classId,
            score: Math.max(0, Math.min(1, tr.score)),
            left: tr.left,
            top: tr.top,
            right: tr.right,
            bottom: tr.bottom
          });
        }
      }
    }
    this.tracks = surviving;
    return output;
  }
}
