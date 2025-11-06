
##Model is pre-trained. No need to run train.py again unless retraining on a new dataset.


step 1;
#Installation & Setup
#Clone the repository


git clone https://github.com/yourusername/image-classification-api.git
cd image-classification-api


step 2;
python -m venv .venv
#On Windows:
.venv\Scripts\activate
#On Linux/Mac:
source .venv/bin/activate

step 3;
pip install -r requirements.txt


step 4;
python -m uvicorn src.app:app --reload --host 0.0.0.0 --port 8000


##Image Classification API using FastAPI & TensorFlow

A lightweight Image Analyzer Web API built with FastAPI and a trained Convolutional Neural Network (CNN) model.  
This API allows users to upload an image, processes it, predicts its class, and stores both the image and its metadata.


##Features

#Upload an image and get top-k predictions
#Uses a trained CNN model built with TensorFlow/Keras
#Automatically saves uploaded images and their prediction data
#Thread-safe lazy model loading (loads only once)
#Organized data pipeline for training, evaluation, and deployment
#Evaluation plots (accuracy, loss, confusion matrix)
#Detailed logs in saved_data/uploads_log.json



