# Indel Transformer

Find the write up on my [website](https://zeitwebsite.louis97r.now.sh/index.html).

All the code is a little bit messy because it's a WIP... but here is how to prepare the data:
```bash
python prepare_data.py
python fixup_data.py
```
And then you should have files `cleaned_data.json` and `tokens.npz`, these are the only
pre-processed files needed for training. Use the `TrainModels.ipynb` notebook to run training/inference.

![Indel](textplot.png)
![Indel](token_frequencies.png)