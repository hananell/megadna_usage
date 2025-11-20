# megaDNA_mutagenesis

This repository contains a converted version of the Jupyter notebook `megaDNA_mutagenesis.ipynb` into a standalone Python script.

Usage
-----

1. Install dependencies (recommended: virtual env). Required packages: `torch`, `biopython`, and `bcbio-gff`.

```fish
python -m pip install torch biopython bcbio-gff
```

2. Run the script:

```fish
python megaDNA_mutagenesis.py --fasta NC_001416.1.fasta --gff NC_001416.1.gff3 --model megaDNA_phage_145M.pt
```

Options
-------

- `--fasta`: FASTA file path (default `NC_001416.1.fasta`)
- `--gff`: GFF file path (default `NC_001416.1.gff3`)
- `--model`: PyTorch model file (default `megaDNA_phage_145M.pt`)
- `--device`: 'cpu' or 'cuda' to force device, otherwise inferred
- `--seed`: Random seed (default 42)

Notes
-----
- The script assumes the model has an interface compatible with the original notebook. If your model returns logits rather than loss and you need a different scoring function, modify `get_loss_for_sequence` accordingly.
- Start codon mutation range is used as in the notebook. Verify 0- vs 1-based coordinates with your GFF to ensure correct indexing.
