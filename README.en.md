# Model Engineering Wiki

[简体中文](README.md)

Can a model trained to reverse short strings get a longer one right? This bilingual, interactive book starts with that experiment and follows a prediction through training to see what changes. Later chapters cover saving, scaling, adapting, and serving models.

## Run the Wiki locally

```sh
git clone https://github.com/glenzli/ai-stuffs.git
cd ai-stuffs
npm ci
npm run build
npm run serve
```

Open the [English introduction](http://127.0.0.1:4173/en/training-engineer-guide.html) or the [Chinese introduction](http://127.0.0.1:4173/training-engineer-guide.html). The language switch opens the same topic in the other edition.

The site uses static files. Search and interactive examples run in the browser. Node.js builds the site, and Python serves it locally.

## Where to start

- Read [the first chapter](http://127.0.0.1:4173/en/index.html) or pick a chapter from the [contents](http://127.0.0.1:4173/en/deep-dive.html#deep-routes-title). The links at the end of each chapter take you forward or back.
- Use the [troubleshooting guide](http://127.0.0.1:4173/en/training-engineer-guide.html#radar-title) to investigate loss, memory, throughput, or restart problems.
- Open the [experiment index](http://127.0.0.1:4173/en/deep-dive.html#verified-experiments) to inspect reports, source archives, inputs, and checksums.

The Wiki covers tokenization and data preparation, model architecture, training objectives, optimization, distributed systems, post-training, inference, retrieval, evaluation, and reproducibility.

For a companion account of model generation, probability, and tool permissions, see [Anatomy of the Stochastic Parrot](https://glenzli.com/dr-stochastic-parrot/stochastic-parrot-anatomy/) (in Chinese).

## Check the evidence

```sh
npm run check:offline
```

Once the build dependencies are installed, this command recomputes the saved examples and checks both editions, downloads, and archived experiments. If you have the local PyTorch environment, add `-- --with-pytorch` to rerun first-token replay, weight deletion, and cross-rank checkpoint recovery on CPU.

Pages identify toy calculations, measured results, and claims from published papers. Most local training and performance measurements are CPU experiments. Each experiment links to its archived inputs, report, and verification instructions.

## Update the two editions

The topic pages live in `src/content/`. English reading copy is in `src/locales/en/readings.json`, and interactive labels and messages are in `src/locales/en/interface.json`. Keep chapter paths, section IDs, and numbered markup placeholders when you edit either edition. Quoted inputs and saved experiment files retain the text used in the original run.
