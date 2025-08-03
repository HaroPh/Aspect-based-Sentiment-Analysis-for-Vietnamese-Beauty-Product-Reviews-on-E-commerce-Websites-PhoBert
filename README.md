Aspect-based Sentiment Analysis for Vietnamese Beauty Product Reviews

Overview

This project implements an Aspect-based Sentiment Analysis (ABSA) system for Vietnamese beauty product reviews collected from e-commerce websites. It uses a Multi-Task Learning (MTL) model combining BiLSTM, BiGRU, and Conv1D layers to simultaneously detect aspects (e.g., staying power, texture, smell, price, color, shipping, packing, others) and predict their sentiments (positive, neutral, negative, or none). The project leverages Keras, TensorFlow, Pyvi, and Underthesea for text preprocessing and model building.

Project Structure





multi_asp_multi_sent_multi_task.ipynb: Jupyter Notebook containing the full implementation, including data preprocessing, model building, training, and evaluation.



data/: Directory containing the dataset (full_data.csv, not included in the repository due to size and privacy concerns).

Features





Text Preprocessing: Cleans Vietnamese text by removing noise, handling emojis, slang, and special characters using Pyvi and Underthesea.



Multi-Task Learning Model: Simultaneously performs aspect detection and sentiment classification using a shared feature extraction architecture.



Model Architecture: Combines BiLSTM, BiGRU, and Conv1D layers with global pooling for robust feature extraction, followed by task-specific dense layers.



Dataset: Processes a dataset of Vietnamese beauty product reviews with columns for review text (data) and aspect sentiments (stayingpower, texture, smell, price, colour, shipping, packing, others).

Requirements

To run the project, you need the following dependencies:

pip install viet_text_tools underthesea gensim emoji pyvi tensorflow pandas numpy scikit-learn imblearn keras

Installation





Clone the repository:

git clone https://github.com/HaroPh/Aspect-based-Sentiment-Analysis-for-Vietnamese-Beauty-Product-Reviews-on-E-commerce-Websites-PhoBert.git
cd "Aspect-based Sentiment Analysis for Vietnamese Reviews about Beauty Product on E-commerce Websites"



Install dependencies:

pip install -r requirements.txt

(Note: You may need to create a requirements.txt file or install the packages listed above manually.)



Prepare the dataset:





Place the full_data.csv file in the data/ directory or update the file path in the notebook to point to your dataset location.



The dataset should contain review text in the data column and aspect columns (stayingpower, texture, smell, price, colour, shipping, packing, others) with sentiment labels (positive, neutral, negative, or NaN).

Usage





Open the Jupyter Notebook:

jupyter notebook multi_asp_multi_sent_multi_task.ipynb



Run the notebook cells to:





Preprocess the data (cleaning, tokenization, and padding).



Build and train the MTL model.



Save the trained model and tokenizer to the specified directory.



To use the trained model:





The model (mtl_bilstm_bigru_conv.h5) and tokenizer (tokenizer_mtl.pkl) are saved in the /models directory (create this directory if it does not exist).



Load the model and tokenizer for inference or further evaluation.

Model Architecture

The MTL model consists of:





Embedding Layer: Converts tokenized text into 300-dimensional vectors initialized with random embeddings.



SpatialDropout1D: Applies dropout to reduce overfitting in the embedding layer.



BiLSTM and BiGRU Layers: Capture bidirectional contextual information from the text.



Conv1D Layer: Extracts local features using a convolutional layer with a kernel size of 2.



Global Pooling: Combines Global Average Pooling and Global Max Pooling for robust feature representation.



Dense Layers: Shared dense layers for feature extraction, followed by task-specific layers:





Aspect Detection: Outputs a sigmoid-activated vector for binary classification of aspects.



Sentiment Classification: Outputs softmax-activated probabilities for each aspect (4 classes: negative, neutral, positive, none).

Training and Evaluation





The model is trained with the Adam optimizer (learning rate 0.001).



Losses: Binary cross-entropy for aspect detection and sparse categorical cross-entropy for sentiment classification.



Metrics: Accuracy for both tasks.



The notebook includes data splitting (train/validation/test), preprocessing, and model evaluation steps.

Notes





Dataset: The full_data.csv file is not included in the repository. Users must provide their own dataset with the required structure.



Model Files: Trained model and tokenizer files are saved to /models. Ensure this directory exists or update the save path in the notebook.



PhoBERT: The repository name references PhoBERT, but this implementation uses a BiLSTM-BiGRU-Conv1D model. Future updates may incorporate PhoBERT for enhanced performance.

License

This project is licensed under the MIT License.