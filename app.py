from flask import Flask, render_template, request
import os
import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T

# ============================================================
# CONFIG
# ============================================================

UPLOAD_FOLDER = "static/uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

INPUT_SIZE = (128, 128)

COSINE_THRESHOLD = 0.80

RATIO_TEST = 0.75

MIN_ORB_MATCHES = 15

MIN_INLIERS = 10

# ============================================================
# FLASK
# ============================================================

app = Flask(__name__)

# ============================================================
# MODEL
# ============================================================

mobilenet = models.mobilenet_v2(pretrained=True)

model = torch.nn.Sequential(
    mobilenet.features,
    torch.nn.AdaptiveAvgPool2d((1, 1))
)

model.eval().to(DEVICE)

transform = T.Compose([
    T.ToPILImage(),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ============================================================
# ORB
# ============================================================

orb = cv2.ORB_create(nfeatures=1000)

bf = cv2.BFMatcher(cv2.NORM_HAMMING)

# ============================================================
# HELPERS
# ============================================================

def preprocess(image):

    img = cv2.resize(image, INPUT_SIZE)

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img

def get_embedding(img):

    x = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        emb = model(x)

    emb = emb.squeeze().flatten()

    emb = emb / torch.norm(emb)

    return emb.cpu().numpy()

# ============================================================
# MATCHER
# ============================================================

def match_images(seed_img, query_img):

    # ========================================================
    # CNN
    # ========================================================

    seed_emb = get_embedding(preprocess(seed_img))

    query_emb = get_embedding(preprocess(query_img))

    cosine_score = float(np.dot(seed_emb, query_emb))

    # ========================================================
    # ORB
    # ========================================================

    gray1 = cv2.cvtColor(seed_img, cv2.COLOR_BGR2GRAY)

    gray2 = cv2.cvtColor(query_img, cv2.COLOR_BGR2GRAY)

    kp1, des1 = orb.detectAndCompute(gray1, None)

    kp2, des2 = orb.detectAndCompute(gray2, None)

    if des1 is None or des2 is None:

        return {
            "cosine": cosine_score,
            "orb_matches": 0,
            "inliers": 0,
            "match": False
        }

    matches = bf.knnMatch(des1, des2, k=2)

    good = []

    for pair in matches:

        if len(pair) < 2:
            continue

        m, n = pair

        if m.distance < RATIO_TEST * n.distance:
            good.append(m)

    orb_matches = len(good)

    # ========================================================
    # HOMOGRAPHY
    # ========================================================

    inliers = 0

    if orb_matches >= MIN_ORB_MATCHES:

        src_pts = np.float32([
            kp1[m.queryIdx].pt
            for m in good
        ]).reshape(-1, 1, 2)

        dst_pts = np.float32([
            kp2[m.trainIdx].pt
            for m in good
        ]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(
            src_pts,
            dst_pts,
            cv2.RANSAC,
            5.0
        )

        if mask is not None:
            inliers = int(mask.sum())

    # ========================================================
    # FINAL
    # ========================================================

    final_match = (
        cosine_score > COSINE_THRESHOLD
        and orb_matches > MIN_ORB_MATCHES
        and inliers > MIN_INLIERS
    )

    return {
        "cosine": round(cosine_score, 3),
        "orb_matches": orb_matches,
        "inliers": inliers,
        "match": final_match
    }

# ============================================================
# ROUTES
# ============================================================

@app.route("/", methods=["GET", "POST"])

def index():

    result = None

    seed_path = None

    query_path = None

    if request.method == "POST":

        seed_file = request.files["seed"]

        query_file = request.files["query"]

        seed_path = os.path.join(
            UPLOAD_FOLDER,
            "seed.jpg"
        )

        query_path = os.path.join(
            UPLOAD_FOLDER,
            "query.jpg"
        )

        seed_file.save(seed_path)

        query_file.save(query_path)

        seed_img = cv2.imread(seed_path)

        query_img = cv2.imread(query_path)

        result = match_images(
            seed_img,
            query_img
        )

    return render_template(
        "index.html",
        result=result,
        seed_path=seed_path,
        query_path=query_path
    )

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )