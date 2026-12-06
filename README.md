# Classifying PPGDPR

## Setup
1. Creating a virtual environment using Conda:
```bash
module load python3
conda create --name nenv python=3.12 pip numpy
conda activate nenv
```
Next, install the required packages:
```bash
check requirements.text 

```
2. Ollama for Embedding Step + LLM as Judge Inference:
```bash
Terminal 1: ollama serve
Terminal 2: ollama pull _____
Terminal 2: python sample_script.py --sample_args sample_arg
```

## Directory Structure
```
PPGDPR_Classifier/
├── core #Data Preprocessing and training 
    ├── embed.py #Read json input data and convert text embeddings to npz file
    ├── ollama_inference.py
    ├── preprocess_pipeline.py #Converts raw tsv to json and plots dataset distribution, conversion is optional for subsets
    ├── [training_scripts].py #creates a smaller subset with proportional distribution
    └── dataset_utils.py #parsing think traces from OSS models
├── data/ #converted PPGDOR json data, embeddings, training performance metrics
    ├── json_data/ #either full or different size subsets of ppgdpr after converting to json from preprocess_pipeline
    ├── vector_data/ #npz storage of text embeddings, json storage is too large
    └── training_metrics #includes confusion matrices for svm and logreg models, per class accuracy etc.
        └── subset_sizes/
├── figures/ # charts for performance metrics and preprocess data distributions
    └── subset_sizes/
├── .gitignore #contains embeddings for entire dataset (too large to push)
├── Original PPGDPR pulled from repo
    ├── data/ #raw tsv data and a readme
    └── .gitattributes
└── sample_run.txt # sample run commands for all steps in pipeline and pipeline description

```
# Reference
- https://huggingface.co/docs/transformers/en/model_doc/embedding_gemma2 
- https://github.com/ppcompliance/PPGDPR 
- I personally use this template for my repo organizations so you know it's not ai: https://github.com/h04032013/llm-guardrails/blob/haylin-data/README.md 
