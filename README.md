# python-code-summarizer

## Overview
This project implements a Sequence-to-Sequence (Seq2Seq) model using a Bidirectional GRU and Dot-Product Attention to generate natural language summaries of Python functions. Trained on 50,000 samples from the CodeXGLUE dataset, the model maps complex code logic to human-readable descriptions.

## Performance
The model achieves strong performance on unseen Python code:
BLEU-4: 23.41
ROUGE-1: 44.70
ROUGE-L: 44.58

## Model Weights
The pre-trained model weights (`baseline.pt`) are too large for GitHub. You can download them here:
[Download baseline.pt from Google Drive](https://drive.google.com/file/d/1J4gqx0sdL3jhb6xB0eS0JrtlTpTymvCi/view?usp=drive_link)

## How to Run
Open main.ipynb in Google Colab.
[![Using this link]](https://drive.google.com/drive/folders/1DpOudF3Z8GvG5qgSv8YZwfsalN9QW0i6?usp=drive_link)
Mount Google Drive to access the provided datasets and checkpoints.
Run the Inference cells at the bottom of the notebook to test the model with your own Python code strings.
