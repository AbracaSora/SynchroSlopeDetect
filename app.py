import os
import shutil

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from Detector import Detector
import SegVeg

app = Flask(__name__)
CORS(app)


@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({"status": "ok"}), 200


@app.route('/ImageUpload/<filename>', methods=['POST'])
def image_upload(filename):
    if not os.path.exists('temp'):
        os.makedirs('temp')
    ext = os.path.splitext(request.files['file'].filename)[1]
    print(ext)
    filename = filename + ext
    filepath = os.path.join('temp', filename)
    if os.path.exists(filepath):
        os.remove(filepath)
    request.files['file'].save(filepath)
    return 'Success', 200


@app.route('/StartProcess', methods=['GET'])
def detect_changes():
    file_list = os.listdir('temp')
    # 找到包含 'Origin' 和 'After' 的文件
    img1_path = next((os.path.join('temp', f) for f in file_list if 'Origin' in f), '')
    img2_path = next((os.path.join('temp', f) for f in file_list if 'After' in f), '')
    mask_path = next((os.path.join('temp', f) for f in file_list if 'Mask' in f), '')

    detector = Detector(img1_path, img2_path, mask_path)
    _, highlighted, _ = detector.preprocess()
    result_path = os.path.join('temp', 'result.png')
    cv2.imwrite(result_path, highlighted)

    return jsonify({
        'image_urls': [
            'Origin.jpg', 'After.jpg', 'result.png'
        ]
    }), 200


@app.route('/Image/<filename>', methods=['GET'])
def get_image(filename):
    filepath = os.path.join('temp', filename)
    if os.path.exists(filepath):
        return send_file(filepath), 200
    else:
        return "File not found", 404


@app.route('/StartSegmentation', methods=['POST'])
def start_segmentation():
    file_list = os.listdir('temp')
    # 找到包含 'Origin' 和 'After' 的文件
    img_path = next((os.path.join('temp', f) for f in file_list if 'Origin' in f), '')
    mask_path = next((os.path.join('temp', f) for f in file_list if 'Mask' in f), '')
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path)
    _, result, veg_ratio = SegVeg.process(img, mask)
    result_path = os.path.join('temp', 'result.png')
    cv2.imwrite(result_path, result)

    return jsonify({
        'image_urls': [
            'Origin.jpg', 'result.png'
        ],
        'veg_ratio': veg_ratio
    }), 200


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)
    if os.path.exists('temp'):
        shutil.rmtree('temp')
