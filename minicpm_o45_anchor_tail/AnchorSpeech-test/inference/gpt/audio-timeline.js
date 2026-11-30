const NS_PER_MS = 1_000_000n;

export async function sleepUntil(targetTime) {
  while (true) {
    const remainingNs = targetTime - process.hrtime.bigint();
    if (remainingNs <= 0n) return;
    const remainingMs = Number(remainingNs) / 1e6;
    await new Promise((resolve) => setTimeout(resolve, remainingMs));
  }
}

export function buildAlignedAudio(buffers, anchorTime, sampleRate, gapToleranceMs = 30) {
  if (buffers.length === 0) {
    return {
      samples: new Int16Array(),
      firstFrameDeltaMs: null,
      insertedSilenceSamples: 0,
      maxInsertedGapMs: 0,
    };
  }

  const gapToleranceSamples = Math.round((gapToleranceMs * sampleRate) / 1000);
  const placements = [];
  let nextOffset = 0;
  let insertedSilenceSamples = 0;
  let maxInsertedGapSamples = 0;
  let firstFrameDeltaMs = null;

  for (const { samples, time } of buffers) {
    const deltaNs = time - anchorTime;
    const wallClockOffset = Math.max(
      0,
      Math.round((Number(deltaNs) / 1e9) * sampleRate),
    );

    if (firstFrameDeltaMs === null) {
      firstFrameDeltaMs = Number(deltaNs) / 1e6;
    }

    let offset = nextOffset;
    if (placements.length === 0) {
      offset = wallClockOffset;
      insertedSilenceSamples += offset;
      maxInsertedGapSamples = Math.max(maxInsertedGapSamples, offset);
    } else {
      const forwardGap = wallClockOffset - nextOffset;
      if (forwardGap > gapToleranceSamples) {
        offset = wallClockOffset;
        insertedSilenceSamples += forwardGap;
        maxInsertedGapSamples = Math.max(maxInsertedGapSamples, forwardGap);
      }
    }

    placements.push({ offset, samples });
    nextOffset = offset + samples.length;
  }

  const aligned = new Int16Array(nextOffset);
  for (const { offset, samples } of placements) {
    aligned.set(samples, offset);
  }

  return {
    samples: aligned,
    firstFrameDeltaMs,
    insertedSilenceSamples,
    maxInsertedGapMs: (maxInsertedGapSamples / sampleRate) * 1000,
  };
}

export function findVoicedBounds(samples, sampleRate, thresholdDbfs = -50, frameMs = 10) {
  const frameSize = Math.max(1, Math.round((frameMs * sampleRate) / 1000));
  let firstSample = null;
  let lastSample = null;

  for (let offset = 0; offset < samples.length; offset += frameSize) {
    const end = Math.min(offset + frameSize, samples.length);
    let sumSquares = 0;
    for (let i = offset; i < end; i++) sumSquares += samples[i] * samples[i];
    const rms = Math.sqrt(sumSquares / (end - offset));
    const dbfs = rms === 0 ? -Infinity : 20 * Math.log10(rms / 32768);
    if (dbfs > thresholdDbfs) {
      if (firstSample === null) firstSample = offset;
      lastSample = end;
    }
  }

  return { firstSample, lastSample };
}

export function msToNs(milliseconds) {
  return BigInt(Math.round(milliseconds)) * NS_PER_MS;
}
