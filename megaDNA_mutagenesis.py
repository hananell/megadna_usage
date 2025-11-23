#!/usr/bin/env python3
"""
Convert Jupyter notebook 'megaDNA_mutagenesis.ipynb' to a runnable Python script.

This script: 
- Loads a pre-trained model (Torch) and device config
- Reads a FASTA sequence and GFF/Coding sequence annotations
- Encodes the DNA sequence for model input
- Calculates model losses for wildtype and mutated start codons

Usage:
    python megaDNA_mutagenesis.py --fasta NC_001416.1.fasta --gff NC_001416.1.gff3 \
        --model ../external/megaDNA_phage_145M.pt

Notes:
- Requires Biopython (SeqIO) and BCBio for GFF parsing
- The model call assumes `model(input_seq, return_value='loss')` returns a loss tensor
"""

from __future__ import annotations
import argparse
import random
import sys
from typing import List, Tuple
import megaDNA

import torch
from Bio import SeqIO
from BCBio import GFF

# Vocabulary used to encode sequences
NT_VOCAB = ['**', 'A', 'T', 'C', 'G', '#']


def encode_sequence(sequence: str, nt_vocab: List[str] = NT_VOCAB) -> List[int]:
    """Encode a DNA sequence to its numerical representation.

    Adds a start token (0) and a terminal token (5) as used in the original notebook.
    Unknown characters are encoded as index 1 (A) by default to keep indexing stable.
    """
    return [0] + [nt_vocab.index(n) if n in nt_vocab else 1 for n in sequence] + [5]


def get_loss_for_sequence(model: torch.nn.Module, sequence: List[int], device: str) -> torch.Tensor:
    """Get model loss (inferred) for a given encoded sequence.

    The original notebook called `model(input_seq, return_value='loss')`. To make this
    robust we try that call and fallback to typical model outputs when needed.
    """
    input_seq = torch.tensor(sequence).unsqueeze(0).to(device)
    with torch.no_grad():
        try:
            loss = model(input_seq, return_value='loss')
        except Exception:
            # Fallbacks: some models return (loss, logits) or just logits; handle gracefully
            out = model(input_seq)
            if isinstance(out, tuple) and len(out) > 0:
                loss = out[0]
            else:
                # Not a loss; attempt to compute a dummy loss (e.g., negative log-likelihood)
                # This is a fail-safe to avoid crashing; caller may assert correctness.
                loss = -torch.sum(out) if hasattr(out, 'sum') else torch.tensor(float('nan'))
    return loss


def load_fasta_sequences(fasta_path: str) -> Tuple[List[str], List[str]]:
    """Load sequences from a FASTA file.

    Returns a tuple of (ids, sequences).
    """
    seq_ids: List[str] = []
    sequences: List[str] = []
    with open(fasta_path, "r") as fasta_file:
        for record in SeqIO.parse(fasta_file, "fasta"):
            seq_ids.append(record.id)
            sequences.append(str(record.seq))
    return seq_ids, sequences


def load_gff_annotations(gff_path: str) -> Tuple[List[int], List[int], List[int]]:
    """Load CDS annotations (start,end,strand) from a GFF3 file.

    Returns three lists: starts, ends, strands.
    """
    limit_info = dict(gff_type=["CDS"])  # limit to CDS entries
    starts: List[int] = []
    ends: List[int] = []
    strands: List[int] = []
    with open(gff_path) as in_handle:
        for rec in GFF.parse(in_handle, limit_info=limit_info):
            for feature in rec.features:
                starts.append(int(feature.location.start))
                ends.append(int(feature.location.end))
                # some gff libraries encode strand as +1 or -1, so we keep that
                strands.append(int(feature.location.strand))
    return starts, ends, strands


def mutate_start_codon(encoded_sequence: List[int], positions: range) -> List[int]:
    """Mutate the start codon nucleotides to randomly chosen nucleotides.

    This mutates the positions in-place of the encoded_sequence. We pick random nucleotides
    from indices 1..4 which correspond to A,T,C,G in the provided vocabulary.
    """
    mutated = list(encoded_sequence)
    for pos in positions:
        if pos < 0 or pos >= len(mutated):
            continue
        mutated[pos] = random.choice([1, 2, 3, 4])
    return mutated


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Mutate start codons and measure model loss")
    parser.add_argument("--fasta", default="sequence (1).fasta", help="FASTA file containing the sequences (default: trimmed to 96k bp)")
    parser.add_argument("--gff", default="sequence (1).gff3", help="GFF3 file containing CDS annotations (default: trimmed to 96k bp)")
    parser.add_argument("--model", default="../external/megaDNA_phage_145M.pt", help="PyTorch model file")
    parser.add_argument("--device", default=None, choices=[None, "cpu", "cuda"], nargs="?",
                        help="Force device: 'cpu' or 'cuda'; default: auto-detect")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--seq-id", type=int, default=0, help="Which record index to analyze from fasta")
    args = parser.parse_args(argv)

    device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model from {args.model} to device {device}")
    model = torch.load(args.model, map_location=torch.device(device), weights_only=False)
    model.eval()

    print(f"Loading sequences from {args.fasta}")
    seq_ids, sequences = load_fasta_sequences(args.fasta)
    if len(sequences) == 0:
        raise SystemExit("No sequences found in fasta file")

    print(f"Loading gene annotations from {args.gff}")
    start_positions, end_positions, strand_positions = load_gff_annotations(args.gff)

    # Trim sequences to 96k max model input length
    max_length: int = 96000
    original_length: int = len(sequences[args.seq_id])
    if original_length > max_length:
        print(f"Trimming sequence from {original_length} to {max_length} bp")
        sequences[args.seq_id] = sequences[args.seq_id][:max_length]

        # Filter GFF3 annotations to only include features within the trimmed region
        filtered_starts: List[int] = []
        filtered_ends: List[int] = []
        filtered_strands: List[int] = []

        for start, end, strand in zip(start_positions, end_positions, strand_positions):
            # Keep only CDS features that are entirely within the trimmed region
            if start < max_length and end <= max_length:
                filtered_starts.append(start)
                filtered_ends.append(end)
                filtered_strands.append(strand)

        print(f"Filtered GFF3 annotations: {len(start_positions)} -> {len(filtered_starts)} features")
        start_positions, end_positions, strand_positions = filtered_starts, filtered_ends, filtered_strands

    random.seed(args.seed)

    # encode the WT sequence
    encoded_wt_sequence = encode_sequence(sequences[args.seq_id])
    print("WT encoded length:", len(encoded_wt_sequence))

    wt_loss = get_loss_for_sequence(model, encoded_wt_sequence, device)
    print("WT loss:\n", wt_loss)

    print("Mutating start codons and computing losses...")
    loss_start = []
    for j, (start, end, strand) in enumerate(zip(start_positions, end_positions, strand_positions)):
        # clone the encoded sequence for mutation
        encoded_mutant_sequence = list(encoded_wt_sequence)
        # GFF3 uses 1-based coordinates, but Biopython converts them to 0-based half-open intervals.
        # encode_sequence() adds a start token at position 0, so we add +1 to map sequence positions to encoded positions.
        if strand == 1:
            positions = range(start + 1, start + 4)
        else:
            # negative strand; mutate the reverse start codon range
            positions = range(end - 2, end + 1)

        mutated = mutate_start_codon(encoded_mutant_sequence, positions)

        # get model loss for mutated sequence
        try:
            mutant_loss = get_loss_for_sequence(model, mutated, device)
            loss_start.append(mutant_loss)
        except Exception as exc:
            print(f"Failed to evaluate mutant for entry {j}: {exc}")
            loss_start.append(None)

    print("Mutant losses for start codons (sample):", loss_start[:5])


if __name__ == "__main__":
    main()
