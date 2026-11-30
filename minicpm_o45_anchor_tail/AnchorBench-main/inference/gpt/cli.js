#!/usr/bin/env node

// cli.js: Stream a WAV file to OpenAI Realtime API and record the response audio.

import fs from "fs";
import path from "path";
import fetch from "node-fetch";
import { HttpsProxyAgent } from "https-proxy-agent";
import minimist from "minimist";
import pkg from "wrtc";
const { RTCPeerConnection, nonstandard } = pkg;
import { config as loadEnv } from "dotenv";
import wav from "wav";
import { buildAlignedAudio, findVoicedBounds, msToNs, sleepUntil } from "./audio-timeline.js";

loadEnv({ path: new URL("../../.env", import.meta.url) });

const DEFAULT_MODEL = "gpt-realtime-2.1";
const FINAL_RESPONSE_TIMEOUT_MS = 60_000;
const AUDIO_DRAIN_TIMEOUT_MS = 60_000;
const AUDIO_TAIL_GRACE_MS = 300;
const REALTIME_READY_TIMEOUT_MS = 20_000;
const AUDIO_GAP_TOLERANCE_MS = 30;
const VAD_CONFIG = Object.freeze({
  type: "server_vad",
  threshold: 0.5,
  prefix_padding_ms: 300,
  silence_duration_ms: 500,
  create_response: true,
  interrupt_response: true,
});

(async () => {
  const apiKey = process.env.OPENAI_API_KEY;

  // Parse command-line arguments
  const argv = minimist(process.argv.slice(2), {
    string: ["input", "output", "model", "events", "metadata", "final-response-timeout-ms", "audio-drain-timeout-ms"],
    alias: { i: "input", o: "output", m: "model" },
  });

  // Normalize input path
  const inputRaw = argv.input;
  const inputPath = Array.isArray(inputRaw) ? inputRaw[inputRaw.length - 1] : inputRaw;

  // Normalize output path
  const outputRaw = argv.output;
  const outputPath = Array.isArray(outputRaw)
    ? outputRaw[outputRaw.length - 1]
    : outputRaw || (inputPath ? path.join(path.dirname(inputPath), "output.wav") : "output.wav");

  const eventsRaw = argv.events;
  const eventsPath = Array.isArray(eventsRaw)
    ? eventsRaw[eventsRaw.length - 1]
    : eventsRaw || path.join(path.dirname(outputPath), "events.jsonl");
  const metadataRaw = argv.metadata;
  const metadataPath = Array.isArray(metadataRaw)
    ? metadataRaw[metadataRaw.length - 1]
    : metadataRaw || (inputPath ? path.join(path.dirname(inputPath), "metadata.json") : null);
  const model = argv.model || DEFAULT_MODEL;
  const finalResponseTimeoutMs = Number(argv["final-response-timeout-ms"] || FINAL_RESPONSE_TIMEOUT_MS);
  const audioDrainTimeoutMs = Number(argv["audio-drain-timeout-ms"] ?? AUDIO_DRAIN_TIMEOUT_MS);
  const proxyUrl = process.env.HTTPS_PROXY || process.env.https_proxy ||
    process.env.HTTP_PROXY || process.env.http_proxy;
  const fetchOptions = proxyUrl ? { agent: new HttpsProxyAgent(proxyUrl) } : {};
  const baseUrl = process.env.OPENAI_BASE_URL ||
    process.env.OPENAI_API_BASE_URL ||
    process.env.OPENAI_API_BASE ||
    "https://api.openai.com/v1";
  const realtimeCallsUrl = process.env.OPENAI_REALTIME_CALLS_URL ||
    new URL("realtime/calls", baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`).toString();

  if (!inputPath) {
    console.error(
      "Usage: cli.js --input <path/to.wav> [--output <out.wav>] [--model <model-name>] " +
      "[--events <events.jsonl>] [--metadata <metadata.json>] [--final-response-timeout-ms <ms>] " +
      "[--audio-drain-timeout-ms <ms>]"
    );
    process.exit(1);
  }

  if (!Number.isFinite(finalResponseTimeoutMs) || finalResponseTimeoutMs <= 0) {
    console.error("--final-response-timeout-ms must be a positive number");
    process.exit(1);
  }
  if (!Number.isFinite(audioDrainTimeoutMs) || audioDrainTimeoutMs <= 0) {
    console.error("--audio-drain-timeout-ms must be a positive number");
    process.exit(1);
  }

  fs.mkdirSync(path.dirname(eventsPath), { recursive: true });
  fs.writeFileSync(eventsPath, "", "utf8");
  const runStartedAt = process.hrtime.bigint();
  let inputStartedAt = null;
  const elapsedMsSince = (start) => Number(process.hrtime.bigint() - start) / 1e6;
  const logEvent = (sourceName, eventType, details = {}) => {
    const record = {
      logged_at: new Date().toISOString(),
      run_elapsed_ms: Number(elapsedMsSince(runStartedAt).toFixed(3)),
      input_elapsed_ms: inputStartedAt === null
        ? null
        : Number(elapsedMsSince(inputStartedAt).toFixed(3)),
      source: sourceName,
      type: eventType,
      ...details,
    };
    fs.appendFileSync(eventsPath, `${JSON.stringify(record)}\n`, "utf8");
  };

  let interruptStartMs = null;
  let interruptEndMs = null;
  const isCleanInput = /(?:^|_)clean_input\.wav$/i.test(path.basename(inputPath));
  const expectedSpeechStops = isCleanInput ? 1 : 2;
  if (!isCleanInput && metadataPath && fs.existsSync(metadataPath)) {
    try {
      const metadata = JSON.parse(fs.readFileSync(metadataPath, "utf8"));
      const timestamp = Array.isArray(metadata?.segments)
        ? metadata.segments.find((segment) => segment?.index === 2)?.timestamp
        : null;
      if (
        Array.isArray(timestamp) &&
        timestamp.length === 2 &&
        timestamp.every(Number.isFinite) &&
        timestamp[0] >= 0 &&
        timestamp[1] > timestamp[0]
      ) {
        interruptStartMs = timestamp[0] * 1000;
        interruptEndMs = timestamp[1] * 1000;
      }
    } catch (error) {
      logEvent("local", "metadata.parse_failed", {
        metadata_path: metadataPath,
        error: error.message,
      });
    }
  }

  // Read and decode WAV
  const reader = new wav.Reader();
  const inStream = fs.createReadStream(inputPath);
  let format;
  const pcmChunks = [];

  reader.on("format", (fmt) => {
    format = fmt;
  });
  reader.on("data", (data) => pcmChunks.push(data));

  await new Promise((resolve) => {
    reader.on("end", resolve);
    inStream.pipe(reader);
  });

  if (!format) {
    console.error("Failed to parse WAV format from input file.");
    process.exit(1);
  }

  // Flatten samples to Int16Array (downmix to mono)
  let samples;
  const { sampleRate: origSampleRate, bitDepth, channels } = format;
  const bytesPerSample = bitDepth / 8;
  const totalFrames = Buffer.concat(pcmChunks).length / (bytesPerSample * channels);
  samples = new Int16Array(totalFrames);
  const buffer = Buffer.concat(pcmChunks);
  for (let i = 0; i < totalFrames; i++) {
    let acc = 0;
    for (let c = 0; c < channels; c++) {
      const offset = (i * channels + c) * bytesPerSample;
      const sample = bitDepth === 32
        ? Math.round(Math.max(-1, Math.min(1, buffer.readFloatLE(offset))) * 32767)
        : buffer.readInt16LE(offset);
      acc += sample;
    }
    samples[i] = Math.round(acc / channels);
  }

  // Resample to 48000 Hz
  const targetRate = 48000;
  let resampled;
  if (origSampleRate !== targetRate) {
    const ratio = targetRate / origSampleRate;
    const newLen = Math.floor(samples.length * ratio);
    resampled = new Int16Array(newLen);
    for (let i = 0; i < newLen; i++) {
      const idx = i / ratio;
      const i0 = Math.floor(idx);
      const i1 = Math.min(i0 + 1, samples.length - 1);
      const frac = idx - i0;
      resampled[i] = Math.round(samples[i0] * (1 - frac) + samples[i1] * frac);
    }
  } else {
    resampled = samples;
  }

  // Build PCM buffer
  const inputPcm = Buffer.alloc(resampled.length * 2);
  for (let i = 0; i < resampled.length; i++) {
    inputPcm.writeInt16LE(resampled[i], i * 2);
  }

  const sampleRate = targetRate;
  const frameSize = sampleRate / 100; // 480 samples
  const frameBytes = frameSize * 2;

  if (!apiKey) {
    console.error("Missing OPENAI_API_KEY in .env");
    process.exit(1);
  }

  // WebRTC setup
  const pc = new RTCPeerConnection();
  const source = new nonstandard.RTCAudioSource();
  const track = source.createTrack();
  pc.addTrack(track);
  const gptBuffers = [];  // { samples: Int16Array, time: bigint }
  let speechStartedCount = 0;
  let speechStoppedCount = 0;
  let finalResponse = null;
  let sessionCreated = false;
  const candidateResponseIds = new Set();

  pc.ontrack = ({ track: incomingTrack }) => {
    const sink = new nonstandard.RTCAudioSink(incomingTrack);
    sink.ondata = ({ samples }) => {
      gptBuffers.push({ samples: new Int16Array(samples), time: process.hrtime.bigint() });
    };
  };

  const dc = pc.createDataChannel("oai_events");
  dc.onmessage = (e) => {
    let m;
    try {
      m = JSON.parse(e.data);
    } catch (error) {
      logEvent("server", "event.parse_failed", { error: error.message });
      return;
    }

    logEvent("server", m.type || "unknown", { event: m });

    if (m.type === "session.created") {
      sessionCreated = true;
    } else if (m.type === "input_audio_buffer.speech_started") {
      speechStartedCount += 1;
      logEvent("local", "vad.speech_started_count", {
        count: speechStartedCount,
        audio_start_ms: m.audio_start_ms ?? null,
      });
    } else if (m.type === "input_audio_buffer.speech_stopped") {
      speechStoppedCount += 1;
      logEvent("local", "vad.speech_stopped_count", {
        count: speechStoppedCount,
        audio_end_ms: m.audio_end_ms ?? null,
      });
    } else if (m.type === "response.created") {
      const responseId = m.response?.id;
      if (speechStoppedCount >= expectedSpeechStops && responseId) {
        candidateResponseIds.add(responseId);
        finalResponse = { id: responseId, status: null, interrupted: false, drainedAt: null, cleared: false };
        logEvent("local", isCleanInput ? "response.clean_created" : "response.post_interrupt_created", {
          response_id: responseId,
        });
      }
    } else if (m.type === "response.done") {
      const responseId = m.response?.id;
      const responseStatus = m.response?.status || "unknown";
      if (finalResponse && responseId === finalResponse.id) {
        finalResponse.status = responseStatus;
        finalResponse.interrupted = responseStatus === "cancelled" && m.response?.status_details?.reason === "turn_detected";
        if (responseStatus === "completed") {
          logEvent("local", "response.final_completed", { response_id: responseId });
        } else {
          logEvent("local", "response.final_failed", {
            response_id: responseId,
            status: responseStatus,
          });
        }
      }
    } else if (m.type === "output_audio_buffer.stopped" && finalResponse && m.response_id === finalResponse.id) {
      finalResponse.drainedAt ??= performance.now();
    } else if (m.type === "output_audio_buffer.cleared" && finalResponse && m.response_id === finalResponse.id) {
      finalResponse.cleared = true;
    }
  };

  // SDP exchange
  const offer = await pc.createOffer();
  await pc.setLocalDescription(offer);
  const sessionConfig = {
    type: "realtime",
    model,
    audio: {
      input: {
        turn_detection: VAD_CONFIG,
      },
      output: {
        voice: "alloy",
      },
    },
  };
  logEvent("local", "session.configuration", {
    session: sessionConfig,
    input_path: inputPath,
    output_path: outputPath,
    events_path: eventsPath,
    metadata_path: metadataPath,
    interrupt_start_ms: interruptStartMs,
    interrupt_end_ms: interruptEndMs,
  });

  const form = new FormData();
  form.set("sdp", offer.sdp);
  form.set("session", JSON.stringify(sessionConfig));
  const sigRes = await fetch(realtimeCallsUrl, {
    ...fetchOptions,
    method: "POST",
    headers: { Authorization: `Bearer ${apiKey}` },
    body: form,
  });
  if (!sigRes.ok) {
    console.error("Failed to create realtime call:", await sigRes.text());
    process.exit(1);
  }
  const ans = await sigRes.text();
  await pc.setRemoteDescription({ type: "answer", sdp: ans });

  // Do not send benchmark audio until WebRTC media, the data channel, and the
  // server-side Realtime session are all ready. Frames sent before this point
  // can be silently dropped by native WebRTC implementations.
  const readyDeadline = Date.now() + REALTIME_READY_TIMEOUT_MS;
  while (Date.now() < readyDeadline) {
    const peerConnected = pc.connectionState === "connected" ||
      pc.iceConnectionState === "connected" ||
      pc.iceConnectionState === "completed";
    if (peerConnected && dc.readyState === "open" && sessionCreated) break;
    if (pc.connectionState === "failed" || pc.iceConnectionState === "failed") {
      throw new Error("WebRTC connection failed before the input stream started");
    }
    await new Promise((resolve) => setTimeout(resolve, 50));
  }

  const peerConnected = pc.connectionState === "connected" ||
    pc.iceConnectionState === "connected" ||
    pc.iceConnectionState === "completed";
  if (!peerConnected || dc.readyState !== "open" || !sessionCreated) {
    throw new Error(`Realtime session was not ready within ${REALTIME_READY_TIMEOUT_MS} ms`);
  }
  logEvent("local", "realtime.ready", {
    connection_state: pc.connectionState,
    ice_connection_state: pc.iceConnectionState,
    data_channel_state: dc.readyState,
    session_created: sessionCreated,
  });

  // Discard any pre-input remote-track silence so output time zero is anchored
  // to the first benchmark input frame below.
  gptBuffers.length = 0;

  // Record start time and Stream input
  const startTime = process.hrtime.bigint();
  inputStartedAt = startTime;
  logEvent("local", "input_stream.started", {
    sample_rate: sampleRate,
    frame_duration_ms: 10,
    media_duration_ms: Number(((inputPcm.length / 2 / sampleRate) * 1000).toFixed(3)),
  });
  let interruptStartedLogged = false;
  let interruptEndedLogged = false;
  const totalInputFrames = Math.ceil(inputPcm.length / frameBytes);
  for (let frameIndex = 0; frameIndex < totalInputFrames; frameIndex++) {
    const scheduledFrameTime = startTime + msToNs(frameIndex * 10);
    await sleepUntil(scheduledFrameTime);
    const off = frameIndex * frameBytes;
    const frameStartMs = (off / 2 / sampleRate) * 1000;
    const frameEndMs = (Math.min(off + frameBytes, inputPcm.length) / 2 / sampleRate) * 1000;
    if (
      !interruptStartedLogged &&
      interruptStartMs !== null &&
      interruptStartMs >= frameStartMs &&
      interruptStartMs < frameEndMs
    ) {
      interruptStartedLogged = true;
      logEvent("local", "input.interrupt_audio.started", {
        scheduled_media_offset_ms: interruptStartMs,
        containing_frame_start_ms: Number(frameStartMs.toFixed(3)),
      });
    }

    let chunk = inputPcm.slice(off, off + frameBytes);
    if (chunk.length < frameBytes) {
      const pad = Buffer.alloc(frameBytes - chunk.length);
      chunk = Buffer.concat([chunk, pad]);
    }
    const temp = new Int16Array(chunk.buffer, chunk.byteOffset, frameSize);
    const frame = Int16Array.from(temp);
    source.onData({ samples: frame, sampleRate, bitsPerSample: 16, channelCount: 1 });

    if (
      !interruptEndedLogged &&
      interruptEndMs !== null &&
      interruptEndMs > frameStartMs &&
      interruptEndMs <= frameEndMs
    ) {
      interruptEndedLogged = true;
      logEvent("local", "input.interrupt_audio.ended", {
        scheduled_media_offset_ms: interruptEndMs,
        containing_frame_end_ms: Number(frameEndMs.toFixed(3)),
      });
    }
  }
  await sleepUntil(startTime + msToNs(totalInputFrames * 10));
  const inputDurationMs = totalInputFrames * 10;
  const inputElapsedMs = Number(process.hrtime.bigint() - startTime) / 1e6;
  logEvent("local", "input_stream.completed", {
    speech_started_count: speechStartedCount,
    speech_stopped_count: speechStoppedCount,
    scheduled_media_duration_ms: inputDurationMs,
    actual_elapsed_ms: inputElapsedMs,
    pacing_drift_ms: inputElapsedMs - inputDurationMs,
  });

  // Signal end of input
  track.stop();

  // Audio buffers are tracked before EOF because playback may finish during input silence.
  const finalResponseDeadline = performance.now() + finalResponseTimeoutMs;
  let waitingFor = null;
  let drainDeadline = null;
  let runError = null;
  while (true) {
    const now = performance.now();
    if (waitingFor !== finalResponse) {
      waitingFor = finalResponse;
      drainDeadline = null;
    }
    if (finalResponse?.status === "completed") {
      if (finalResponse.cleared) {
        runError = `Output audio buffer cleared for ${finalResponse.id}`;
        break;
      }
      if (finalResponse.drainedAt !== null) {
        if (now - finalResponse.drainedAt >= AUDIO_TAIL_GRACE_MS) break;
      } else {
        drainDeadline ??= Math.min(now, finalResponseDeadline) + audioDrainTimeoutMs;
        if (now >= drainDeadline) {
          runError = `Timed out after ${audioDrainTimeoutMs} ms waiting for the output audio buffer to drain for ${finalResponse.id}`;
          logEvent("local", "output.audio_drain_timeout", { response_id: finalResponse.id, timeout_ms: audioDrainTimeoutMs });
          break;
        }
      }
    } else if (finalResponse?.status && !finalResponse.interrupted) {
      runError = `Final response ${finalResponse.id} ended with status ${finalResponse.status}`;
      break;
    } else if (now >= finalResponseDeadline) {
      const responseKind = isCleanInput ? "clean" : "post-interruption";
      runError = `Timed out after ${finalResponseTimeoutMs} ms waiting for the final ${responseKind} response`;
      logEvent("local", "response.final_timeout", {
        timeout_ms: finalResponseTimeoutMs,
        speech_started_count: speechStartedCount,
        speech_stopped_count: speechStoppedCount,
        expected_speech_stops: expectedSpeechStops,
        [isCleanInput ? "clean_response_ids" : "post_interrupt_response_ids"]: [...candidateResponseIds],
      });
      break;
    }
    await new Promise((r) => setTimeout(r, 50));
  }
  const audioDrainStatus = runError ? "unconfirmed" : "confirmed";

  // Save GPT response
  console.log("Saving GPT response...");

  // Reconstruct a wall-clock-aligned output track. Small callback jitter is
  // smoothed, while real gaps are represented by silence instead of being
  // removed by naive concatenation.
  const alignedAudio = buildAlignedAudio(
    gptBuffers,
    startTime,
    sampleRate,
    AUDIO_GAP_TOLERANCE_MS,
  );
  const gptAudio = alignedAudio.samples;
  const voicedBounds = findVoicedBounds(gptAudio, sampleRate);
  if (!runError && voicedBounds.firstSample === null) {
    runError = "No voiced audio was captured from the remote track";
  }
  const firstVoicedDeltaMs = voicedBounds.firstSample === null
    ? null
    : (voicedBounds.firstSample / sampleRate) * 1000;
  const lastVoicedDeltaMs = voicedBounds.lastSample === null
    ? null
    : (voicedBounds.lastSample / sampleRate) * 1000;
  console.log(`remoteTrackStartDelta: ${alignedAudio.firstFrameDeltaMs?.toFixed(3) ?? "n/a"} ms`);
  console.log(`firstVoicedDelta: ${firstVoicedDeltaMs?.toFixed(3) ?? "n/a"} ms`);
  console.log(`lastVoicedDelta: ${lastVoicedDeltaMs?.toFixed(3) ?? "n/a"} ms`);
  console.log(`insertedTimelineSilence: ${(alignedAudio.insertedSilenceSamples / sampleRate * 1000).toFixed(3)} ms`);
  logEvent("local", "output.timeline_reconstructed", {
    first_remote_frame_ms: alignedAudio.firstFrameDeltaMs,
    first_voiced_ms: firstVoicedDeltaMs,
    last_voiced_ms: lastVoicedDeltaMs,
    inserted_silence_samples: alignedAudio.insertedSilenceSamples,
    inserted_silence_ms: (alignedAudio.insertedSilenceSamples / sampleRate) * 1000,
    max_inserted_gap_ms: alignedAudio.maxInsertedGapMs,
    gap_tolerance_ms: AUDIO_GAP_TOLERANCE_MS,
  });

  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  const gptWriter = new wav.Writer({ sampleRate, channels: 1, bitDepth: 16 });
  const gptStream = fs.createWriteStream(outputPath);
  gptWriter.pipe(gptStream);
  gptWriter.write(Buffer.from(gptAudio.buffer, gptAudio.byteOffset, gptAudio.byteLength));
  gptWriter.end();
  
  // Wait for GPT file to finish writing
  await new Promise((resolve) => {
    gptStream.on('finish', resolve);
  });
  console.log(`GPT response saved to: ${outputPath}`);
  console.log(`Realtime events saved to: ${eventsPath}`);
  logEvent("local", "run.completed", {
    final_response_id: finalResponse?.status === "completed" ? finalResponse.id : null,
    audio_drain_status: audioDrainStatus,
    output_samples: gptAudio.length,
    first_voiced_ms: firstVoicedDeltaMs,
    last_voiced_ms: lastVoicedDeltaMs,
    inserted_silence_ms: (alignedAudio.insertedSilenceSamples / sampleRate) * 1000,
    error: runError,
  });
  
  dc.close();
  pc.close();
  if (runError) {
    console.error(runError);
    process.exit(2);
  }
  process.exit(0);
})();
