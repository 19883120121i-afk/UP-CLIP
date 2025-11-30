UP-CLIP: A Domain-Specialized Multimodal Framework for Fine-Grained Urban Perception Extraction from Street-View Imagery

Note: This is the official PyTorch implementation of the paper "UP-CLIP: A Domain-Specialized Multimodal Framework for Fine-Grained Urban Perception Extraction from Street-View Imagery".

📖 Abstract

Street-view imagery (SVI) has emerged as a critical ground-level data source for urban Earth observation. However, current automated analysis largely focuses on detecting physical objects (e.g., buildings, greenery), leaving a significant "semantic gap" in interpreting the high-level, subjective human perceptions (e.g., livability, safety) embedded within these complex scenes.

To bridge this gap, we introduce Urban Perception CLIP (UP-CLIP), a specialized multimodal framework designed to extract fine-grained perceptual semantics from SVI. We first address the scarcity of high-quality subjective training data by proposing a novel "lexicon-guided human-AI collaborative" annotation paradigm, constructing a domain-specific dataset of 15,000 image-text pairs. Leveraging this dataset, we perform targeted fine-tuning on the CLIP model to align street-view visual embeddings with multidimensional perception texts.

Quantitative evaluations demonstrate that UP-CLIP significantly outperforms pre-trained baselines, achieving a Recall@5 of over 70% in bi-directional retrieval tasks. We demonstrated the framework's applicability by processing 40,000 images in Wuhan, China, successfully generating city-wide "Affective Aura" maps.

✨ Key Features

Fine-Grained Perception: Moves beyond simple object detection to capture complex urban sentiments like "Vibrant yet Worn-out" or "Safe and Livable".

Domain-Specific Dataset: Trained on a curated dataset of 15,000 street-view image-text pairs using a "lexicon-guided human-AI collaborative" paradigm.

Bi-Directional Retrieval: - Text-to-Image: Find locations matching specific perception descriptions.

Image-to-Text: Generate "Affective Aura" descriptions for any given street view.

High Performance: Achieves >70% Recall@5, significantly outperforming vanilla CLIP in the urban domain.

🛠️ Environment Setup

We recommend using Anaconda to manage the environment.

conda create -n up-clip python=3.9
conda activate up-clip


Install the required dependencies:

pip install torch torchvision
pip install transformers datasets pandas pillow scikit-learn


📂 Data Preparation

We provide a **subset dataset (1k samples)** in the `data/` directory to help you quickly verify the training pipeline.

Demo Data (Included): 1,000 image-text pairs from Wuhan.
Full Data (15k pairs): Due to size limits and copyright restrictions, the complete dataset is available upon request. Please contact “2023282090097@whu.edu.cn” to obtain access.

Directory Structure:

UP-CLIP/
├── data/
│   ├── images/          # Contains 1,000 sample images
│   └── dataset_1k.csv   # Annotations for the sample images
├── train.py
└── requirements.txt




🚀 Training

To run the training on the provided 1k sample dataset:

python train.py \
  --model_name_or_path "openai/clip-vit-large-patch14" \
  --csv_file "./data/dataset_1k.csv" \
  --image_dir "./data/images" \
  --output_dir "./checkpoints/demo_run" \
  --batch_size 32 \
  --epochs 50


Key Arguments:

--model_name_or_path: Base model (e.g., openai/clip-vit-large-patch14).

--image_dir: Root folder where your images are stored.

--patience: Early stopping patience (training stops if validation loss doesn't improve for N epochs).

📊 Application Examples

1. Urban Perception Mapping (Image-to-Text)

UP-CLIP can be used to generate an "Affective Aura" map for a city. By feeding street-view images into the model, you can retrieve the most relevant perception tags.

Example Output: "The model identified the Hankou district as 'High Safety' and 'High Wealth', while the older districts were tagged as 'Vibrant' but 'Disordered'."

2. Semantic Search (Text-to-Image)

Researchers can query the city database with complex descriptions to find specific urban typologies.

Query: "Show me streets that are green, quiet, and suitable for walking."

📜 Citation

If you use UP-CLIP or our dataset in your research, please cite our paper:

@article{YourName2025UPCLIP,
  title={UP-CLIP: A Domain-Specialized Multimodal Framework for Fine-Grained Urban Perception Extraction from Street-View Imagery},
  author={Your Name and Co-authors},
  journal={Journal Name (e.g., IEEE TGRS / RSE)},
  year={2025}
}


📄 License

This project is licensed under the MIT License.