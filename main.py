import os

import whisper
import torch
import time
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app)
UPLOAD_FOLDER = 'audio_temp'
ALLOWED_EXTENSIONS ={'webm', 'wav'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Version built with PyTorch: {torch.version.cuda}")

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"GPU is available: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Apple Silicon GPU (MPS) is available")
else:
    device = torch.device("cpu")
    print("GPU not detected. Using CPU.")


model = whisper.load_model("turbo")

@app.route("/transcribe", methods=['POST'])
def transcribe():
    data = request
    print(len(data.files))
    if len(data.files) == 0:
        return jsonify({"error: no audio was uploaded"}), 400
    file = data.files['file']

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        start_time = time.perf_counter()

        result = model.transcribe(file_path)
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        print(f"Took {elapsed_time} to run.")
        res = result["text"]
        return jsonify({"result": res}), 200



if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(host='127.0.0.1', port=5000, debug=True)



