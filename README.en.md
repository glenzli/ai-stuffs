# Model Engineering Wiki

[简体中文](README.md)

An interactive guide to how models learn, generalize, run, and fail. Follow one prediction through a parameter update, or look up a problem in your own training or inference pipeline.

## Run the Wiki locally

```sh
git clone https://github.com/glenzli/ai-stuffs.git
cd ai-stuffs
npm ci
npm run build
npm run serve
```

Open the [English guide](http://127.0.0.1:4173/en/training-engineer-guide.html) or the [Chinese guide](http://127.0.0.1:4173/training-engineer-guide.html). The language switch opens the same topic in the other edition.

The site uses static files. Search and interactive examples run in the browser. Node.js builds the site, and Python serves it locally.

## Where to start

- Follow the [six-step learning path](http://127.0.0.1:4173/en/deep-dive.html) for a tour of a training run.
- Use the [troubleshooting guide](http://127.0.0.1:4173/en/training-engineer-guide.html#radar-title) to investigate loss, memory, throughput, or restart problems.
- Open the [experiment index](http://127.0.0.1:4173/en/deep-dive.html#verified-experiments) to inspect reports, source archives, inputs, and checksums.

The Wiki covers tokenization and data preparation, model architecture, training objectives, optimization, distributed systems, post-training, inference, retrieval, evaluation, and reproducibility.

## Check the evidence

```sh
npm run check
npm run test:provenance
```

Pages identify toy calculations, measured results, and claims from published papers. Most local training and performance measurements are CPU experiments. Each experiment links to its archived inputs, report, and verification instructions.

## Update the two editions

The topic pages live in `src/content/`. English reading copy is in `src/locales/en/readings.json`, and interactive labels and messages are in `src/locales/en/interface.json`. Keep chapter paths, section IDs, and numbered markup placeholders when you edit either edition. Quoted inputs and saved experiment files retain the text used in the original run.
