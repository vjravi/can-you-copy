// Passes raw microphone samples to the page, untouched.
class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    // Echo the stop request, so the page knows it has received every sample.
    this.port.onmessage = () => this.port.postMessage(null);
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (channel) this.port.postMessage(channel.slice(0));
    return true;
  }
}
registerProcessor('cyc-capture', Capture);
