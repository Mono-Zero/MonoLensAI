# MonoLens AI

A tiny AI that looks at a domain name and guesses whether it's a tracker.

Paste `doubleclick.net` and it says **tracker**. Paste `wikipedia.org` and it says **clean**. It is a small neural network written from scratch in NumPy. There is no pretrained model, no fine-tuning, and no borrowed weights. Every weight was learned from the data listed below.

Live demo: https://monotrackerdetector.vercel.app/

## What it does

Give it a domain or a full URL and it returns a verdict and a probability.

```
GET /api/check?d=doubleclick.net
{"domain": "doubleclick.net", "verdict": "tracker", "tracker_probability": 0.9363}
```

You can check up to 50 at once: `/api/check?d=a.com&d=b.com`.

## How it works

1. A domain like `ads.example.com` is wrapped as `^ads.example.com$`.
2. Every run of 1 to 5 characters is hashed into one of 262,144 buckets (hashed character n-grams).
3. Each bucket has a learned 32-number vector. The vectors for a domain are averaged.
4. One hidden layer (32 units, ReLU) and a sigmoid give the tracker probability.

The network, the training loop, and the backpropagation are all hand-written in `train.py` with plain NumPy. No PyTorch, no TensorFlow.

## How it was trained

- **Tracker side:** about 143,900 domains from the Block List Project's tracking list.
- **Clean side:** a random sample of the Majestic Million, the same size as the tracker side so the classes are balanced. Any domain that appears on both sides is removed.
- **Prefixes:** about 40% of domains on both sides get a prefix like `www.`, `cdn.` or `static.` so the model can't learn "has a prefix means clean".
- **Training:** 12 epochs of mini-batch gradient descent, batch size 256, with the learning rate lowered over time.
- **Evaluation:** 10% of the data is held out and never trained on.

Result on the held-out set: about **95% accuracy, 97% precision, 92% recall.**

No labels were made by hand and no other AI was used to label anything. The labels come from which list a domain was on.

## Limits (please read)

- **It only reads the name.** It cannot see what a site actually does. A normal-looking domain that tracks you (for example `facebook.com`) can score as clean.
- **Random-looking names are suspicious to it.** Hash-style subdomains often score as trackers, even though some legitimate sites use them.
- **The test is optimistic.** The held-out set is a random slice of the same lists, so near-duplicates can sit on both sides. Real-world accuracy is probably lower than 95%.
- **It inherits its data's biases.** It learned what one tracking list and one popularity list look like.

Treat a result as "looks like a tracker", not proof.

## Run it yourself

The trained weights and the data files are not in this repo. You can rebuild all of it.

1. Download the tracker list and save it as `DTD`:
   https://raw.githubusercontent.com/blocklistproject/Lists/master/tracking.txt
2. Download the clean list:
   https://downloads.majestic.com/majestic_million.csv
3. Run the pipeline (needs Python 3 and NumPy):

```
python3 clean_trackers.py DTD     # makes trackers.txt
python3 build_dataset.py          # makes dataset.csv
python3 train.py                  # trains, prints accuracy, saves model.npz
python3 export_model.py           # shrinks weights into tracker-api/model/
```

Try it from the command line:

```
python3 train.py predict doubleclick.net wikipedia.org some-small-blog.com
```

The `tracker-api` folder is a Vercel project: a Python serverless function in `api/check.py` plus a one-page website in `public/index.html`. Deploy it with `npx vercel --prod` from inside that folder.

## Privacy

The function doesn't log or store what you check. The web host may still keep ordinary request logs. The API is rate limited.

## Credits

- **Tracker data:** [The Block List Project](https://github.com/blocklistproject/Lists), tracking list (Unlicense / public domain).
- **Clean-domain data:** [Majestic Million](https://majestic.com/reports/majestic-million), licensed [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).

## License

MIT. See `LICENSE`.

Made by MonoZero.
