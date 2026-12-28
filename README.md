<p align="center"><img src="mock/logo.svg" width="72" alt=""></p>
<h1 align="center">Can You Copy</h1>
<p align="center">Test speech models with your own voice, on your own computer.<br><a href="https://vjravi.github.io/can-you-copy/">See how it works</a></p>

Record or upload a few sentences, pick models from Hugging Face, and see what each one heard, how confident it was about every word, and how well it can clone your voice.

## Quick start

You need [Docker](https://docs.docker.com/get-docker/).

```bash
git clone https://github.com/vjravi/can-you-copy.git
cd can-you-copy
./start.sh
```

Open <http://localhost:8000>.

Always start the app with `./start.sh`, also after an update. It looks for an NVIDIA GPU and uses it; without one, the app runs on the CPU. On Windows, run it in WSL or Git Bash.

| Command | What it does |
|---|---|
| `./start.sh` | Start, on the GPU if there is one |
| `./start.sh --cpu` | Start without the GPU |
| `./start.sh -d` | Start in the background |
| `docker compose down` | Stop |

The first test takes longer because the models and their software have to be downloaded. The default selection is about 8 GB of models, plus about 2 GB of software. After that, everything works offline.

## What you get

- **Speech recognition:** word and character error rates, confidence and timing for every word under the waveform, speed and memory use.
- **Voice cloning:** blind ratings against your real recording, then speaker similarity and misheard words.
- **Characters:** keep several voices apart and compare models across them. Results are saved.
- **Exports:** PDF and JSON.
- **Current models:** refresh the list from Hugging Face, or add a model by name.
- **Languages:** English, German, French, Spanish, Italian and Portuguese.

## Requirements

- 8 GB of memory available to Docker. More lets you run larger models.
- About 20 GB of free disk space for the default selection. Docker Desktop has its own disk limit, so check that your computer has the space too.
- No GPU needed. `./start.sh` uses an NVIDIA GPU if the [container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) is installed. The bottom of every page says what the app is running on.

## Good to know

- Recordings and results stay in a Docker volume on your computer. Only model and software downloads use the network.
- Clone only your own voice, or one you have permission to use.
- A handful of sentences is a small sample. Treat close scores as a tie.
- Confidence means something different for each model, so compare it within one model only. If a model gives no scores, the app says so.
- To use gated models, copy `.env.example` to `.env` and add a read-only Hugging Face token.
- `docker compose down -v` deletes all recordings, results and models.

## Change the sentences

The sentences you read aloud are in plain text files, one for each language: [sentences/en.txt](sentences/en.txt), [sentences/de.txt](sentences/de.txt) and so on. Each new recording shows five at random, starting with ones you have not read yet.

Open a file in any text editor, put one sentence on each line, save it and reload the page. You do not have to restart the app. Write numbers as words, because "9" for "nine" counts as an error.

The sentences that cloned voices say are in [sentences/clones/](sentences/clones/). Keep them different from the ones you read.

## Contributing

Start with [CLAUDE.md](CLAUDE.md) for commands and rules, and [docs/TECHNICAL.md](docs/TECHNICAL.md) for the design and how to add a model.

## License

[Apache 2.0](LICENSE). Models have their own licenses, shown in the app. Bundled fonts use the SIL Open Font License. Speaker similarity uses [WeSpeaker ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM) (CC-BY-4.0).
