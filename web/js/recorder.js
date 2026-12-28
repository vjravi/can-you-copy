// Microphone capture to 16-bit mono WAV, with browser processing switched off.

export class MicError extends Error {}

export function micProblem() {
  if (!window.isSecureContext) {
    return 'Recording works only on localhost or https. Open the app as http://localhost:8000, or upload files instead.';
  }
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioWorkletNode) {
    return 'This browser cannot record. Upload audio files instead.';
  }
  return null;
}

function explain(error) {
  if (error.name === 'NotAllowedError' || error.name === 'SecurityError') {
    return 'The microphone is blocked. Allow it in your browser settings for this page, then try again.';
  }
  if (error.name === 'NotFoundError' || error.name === 'OverconstrainedError') {
    return 'No microphone was found. Connect one and try again, or upload files instead.';
  }
  return 'The microphone could not be started. Close other apps that use it and try again.';
}

function wav(chunks, sampleRate) {
  const length = chunks.reduce((n, c) => n + c.length, 0);
  const view = new DataView(new ArrayBuffer(44 + length * 2));
  const text = (at, value) => [...value].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, 'RIFF');
  view.setUint32(4, 36 + length * 2, true);
  text(8, 'WAVE');
  text(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, 'data');
  view.setUint32(40, length * 2, true);
  let at = 44;
  for (const chunk of chunks) {
    for (const sample of chunk) {
      view.setInt16(at, Math.round(Math.max(-1, Math.min(1, sample)) * 32767), true);
      at += 2;
    }
  }
  return new Blob([view], { type: 'audio/wav' });
}

/** Start recording. onLevel gets a 0..1 loudness about 12 times a second. */
export async function startRecording(onLevel) {
  const problem = micProblem();
  if (problem) throw new MicError(problem);
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    });
  } catch (error) {
    throw new MicError(explain(error));
  }
  const context = new AudioContext();
  const release = () => {
    stream.getTracks().forEach((t) => t.stop());
    context.close();
  };
  try {
    await context.audioWorklet.addModule(new URL('./recorder-worklet.js', import.meta.url));
    await context.resume();
    const source = context.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(context, 'cyc-capture');
    const chunks = [];
    let peak = 0;
    let since = 0;
    node.port.onmessage = ({ data }) => {
      chunks.push(data);
      for (const v of data) peak = Math.max(peak, Math.abs(v));
      since += data.length;
      if (since >= context.sampleRate / 12) {
        onLevel(peak);
        peak = 0;
        since = 0;
      }
    };
    const silent = context.createGain();
    silent.gain.value = 0;
    source.connect(node).connect(silent).connect(context.destination);
    return {
      stop() {
        node.port.onmessage = null;
        source.disconnect();
        release();
        const seconds = chunks.reduce((n, c) => n + c.length, 0) / context.sampleRate;
        return { blob: wav(chunks, context.sampleRate), seconds };
      },
      cancel: release,
    };
  } catch (error) {
    release();
    throw new MicError(explain(error));
  }
}
